# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fine-tune HWM with torchrun and DeepSpeed."""

import argparse
import json
import math
import os
import random
from importlib import import_module
from itertools import islice
from pathlib import Path

if __name__ == "__main__":
    # Configure deterministic kernels before importing the training stack.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TRITON_CACHE_AUTOTUNING"] = "1"

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader

from hwm.models.flow_matching import sample_training_noise, velocity_loss
from hwm.models.hwm0 import HWM0
from hwm.utils.model_io import COMPONENTS, MIDTRAIN, load_config, resolve_model, save_pretrained
from hwm.utils.training import EMA, load_checkpoint, save_checkpoint


BENCHMARKS = Path(__file__).resolve().parents[1] / "examples" / "benchmarks"


def load_processor(benchmark):
    """Load the target layout and derive robot-specific channels when needed."""
    processor = yaml.safe_load((BENCHMARKS / benchmark / "assets/processor.yaml").read_text())
    if (BENCHMARKS / benchmark / "robots.py").is_file():
        robots = import_module(f"examples.benchmarks.{benchmark}.robots")
        robots.configure_processor(processor)
    return processor


def resolve_training_config(config, pretrained_cfg, benchmark, *, stage="joint"):
    """Resolve the task recipe against the pretrained model settings."""
    config = {**config, "stage": stage}
    settings = config["planner_training"] if stage == "planner" else config["training"]
    config["training"] = {
        "seed": 42, "min_lr": 5e-7, "betas": [0.9, 0.95], "epsilon": 1e-8,
        "max_grad_norm": 1.0, "ema_decay": 0.999, "ema_power": 2 / 3,
        **settings,
    }
    config["policy"] = HWM0.resolve_config(
        pretrained_cfg, processor=load_processor(benchmark), overrides=config["policy"],
    )
    if stage == "planner":
        config["policy"]["model"]["planner"]["encode_chunk_size"] = settings["encode_chunk_size"]
        return config
    names = config["training"].get("action_loss_names")
    action = config["policy"]["model"]["action"]
    heads = 2 if action.get("specified_action_dim") else 1
    if (not isinstance(names, list) or len(names) != heads
            or not all(isinstance(name, str) and name.strip() for name in names)
            or len(set(names)) != heads or set(names) & {"step", "loss", "video", "subtask_ce"}):
        raise ValueError(f"Expected {heads} unique action_loss_names distinct from other metrics")
    return config


@torch.no_grad()
def encode_batch(vae, text_encoder, samples, device, *, packing=None):
    video = np.stack([s["video"] for s in samples])
    pixels = [s.get("observation", s["video"][0]) for s in samples]
    planner = "planner" in text_encoder.cfg
    if planner:
        labels = [s["subtask"] for s in samples]
        context, context_mask = text_encoder(samples, pixels, device, subtasks=labels, packing=packing)
    else:
        context, context_mask = text_encoder(samples, pixels, device)
    raw = torch.from_numpy(video.astype(np.float32) / 127.5 - 1).permute(0, 4, 1, 2, 3)
    z = vae.encode(raw.to(device, torch.bfloat16))
    def stack(k, dtype):
        return torch.as_tensor(np.stack([s[k] for s in samples]), device=device, dtype=dtype)
    history = vae.encode_history(samples, pixels)
    inputs = dict(
        latent=z, context=context, context_mask=context_mask, history=history,
        video_pad=stack("video_pad", torch.bool),
        action=stack("action", z.dtype), action_mask=stack("action_mask", torch.bool),
        state=stack("state", z.dtype), state_mask=stack("state_mask", torch.bool),
    )
    if planner:
        inputs.update(planner_samples=samples, pixels=pixels, packing=packing)
    return inputs


def planner_weights(samples, train_cfg):
    transition = train_cfg.get("transition_weight", 1.0)
    return [transition if s.get("subtask_changed") else 1.0 for s in samples]


def planner_batches(loader, tokenizer, train_cfg, accum, device):
    """Normalize weighted answer CE over the full optimizer step, including EOS."""
    iterator = iter(loader)
    while batches := list(islice(iterator, accum)):
        counts = []
        for batch in batches:
            weights = planner_weights(batch, train_cfg)
            answers = [" " + sample["subtask"].strip() for sample in batch]
            ids = tokenizer(answers, add_special_tokens=False)["input_ids"]
            counts.append(sum((len(tokens) + 1) * weight for tokens, weight in zip(ids, weights, strict=True)))
        total = torch.tensor(sum(counts), device=device)
        dist.all_reduce(total)
        # DeepSpeed averages across both accumulation steps and ranks.
        scale = accum * dist.get_world_size() / total
        for batch, count in zip(batches, counts, strict=True):
            yield batch, count * scale


def compute_loss(engine, train_cfg, *, latent, context, context_mask, history, video_pad,
                 action, action_mask, state, state_mask, planner_samples=None, pixels=None, packing=None):
    """Train the joint flow on future frames and valid actions, plus optional planner supervision."""
    model = engine.module
    model_cfg = model.config["model"]
    video, video_target, video_t = sample_training_noise(latent, model_cfg["video_shift"])
    video[:, :, :1] = latent[:, :, :1]
    noisy_action, action_target, action_t = sample_training_noise(
        torch.where(action_mask, action, 0), model_cfg["action_shift"]
    )
    # Wan encodes the first frame separately, then four frames per latent.
    frame_pad = torch.cat([video_pad[:, :1], video_pad[:, 1:].reshape(len(video), -1, 4).all(2)], 1)
    planner_tokens = None
    if hasattr(model, "planner"):
        weights = planner_weights(planner_samples, train_cfg)
        planner_tokens, ce = model.planner(planner_samples, pixels, sample_weights=weights, packing=packing)

    action_inputs = dict(state=state, state_mask=state_mask, action_mask=action_mask)
    conditioning = model.prepare_conditioning(
        video, noisy_action, context, context_mask, history, action_inputs, frame_pad, planner_tokens=planner_tokens,
    )
    video_pred, action_pred = engine(video, noisy_action, video_t, action_t, conditioning)
    loss, terms = velocity_loss(
        video_pred, video_target, frame_pad,
        action_pred, action_target, action_mask, model_cfg["action"]["action_dim"],
    )
    if planner_tokens is not None:
        loss = loss + train_cfg["subtask_weight"] * ce
        terms = torch.cat([terms, ce.detach().reshape(1)])
    return loss, terms


def collate_samples(samples):
    """Keep variable-length histories intact until encoding."""
    return samples


def joint_parameters(model, train_cfg):
    params = [
        {"params": model.video_dit.parameters(), "lr": train_cfg.get("video_learning_rate", train_cfg["learning_rate"])},
        {"params": model.action_dit.parameters()},
    ]
    if hasattr(model, "planner"):
        params.extend({"params": module.parameters(), "lr": train_cfg["planner_learning_rate"]}
                      for module in (model.planner, model.planner_cross_attn))
    return params


def build_optimizer(params, train_cfg):
    return torch.optim.AdamW(
        params, lr=train_cfg["learning_rate"], betas=train_cfg["betas"], eps=train_cfg["epsilon"],
        weight_decay=train_cfg["weight_decay"], fused=True,
    )


def build_scheduler(optimizer, train_cfg):
    total = train_cfg["steps"]
    warm = math.ceil(total * train_cfg["warmup_ratio"])
    floor = train_cfg["min_lr"] / train_cfg["learning_rate"]

    def lr(step):
        if step < warm:
            return step / max(1, warm)
        return floor + (1 - floor) * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr)


def build_engine(model, params, train_cfg, accum):
    import deepspeed

    from hwm.models.vlm.qwen35 import reset_rope

    model.train()
    optimizer = build_optimizer(params, train_cfg)
    scheduler = build_scheduler(optimizer, train_cfg)
    ds = dict(
        train_micro_batch_size_per_gpu=train_cfg["micro_batch"], gradient_accumulation_steps=accum,
        train_batch_size=train_cfg["global_batch"], bf16={"enabled": True},
        zero_optimization=dict(
            stage=2, allgather_bucket_size=100000000, reduce_bucket_size=100000000,
            overlap_comm=True, contiguous_gradients=True, reduce_scatter=True,
        ),
        gradient_clipping=train_cfg["max_grad_norm"], zero_allow_untested_optimizer=True,
    )
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, lr_scheduler=scheduler, config=ds)
    reset_rope(engine.module)
    return engine


def build_stage(args, config, pretrained_cfg, device, accum):
    """Bind stage-specific models, loss and export once before the training loop."""
    train_cfg, policy = config["training"], config["policy"]
    packing = train_cfg.get("sequence_packing")
    if args.stage == "planner":
        from hwm.models.vlm.planner import Planner

        model = Planner(policy["model"], args.pretrained / "text_encoder", pretrained=True, vlm_only=True)
        model.to(device, torch.bfloat16)
        params = [
            {"params": [p for p in model.parameters() if p.ndim > 1]},
            {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0},
        ]
        engine = build_engine(model, params, train_cfg, accum)

        def planner_step(batch):
            examples, scale = batch
            pixels = [s["video"][0] for s in examples]
            _, loss = engine(examples, pixels, sample_weights=planner_weights(examples, train_cfg), packing=packing)
            loss = loss * scale
            return loss, loss.detach().reshape(1)

        def export_planner(folder, ema):
            # ZeRO-2 replicates parameters. Export the trained VLM directly, without EMA.
            if dist.get_rank() == 0:
                model.qwen.save_pretrained(folder)
                model.processor.save_pretrained(folder)

        return engine, planner_step, ("subtask_ce",), export_planner

    from hwm.models.vae import WanEncoder
    from hwm.models.vlm.qwen35 import QwenEncoder, reset_rope

    vae = WanEncoder(args.pretrained / "vae", policy["interface"])
    text_encoder = QwenEncoder(args.pretrained / "text_encoder", policy["model"], training_kernels=True)
    for encoder in (vae, text_encoder):
        encoder.requires_grad_(False).to(device, torch.bfloat16).eval()
    reset_rope(text_encoder)
    model = HWM0.from_pretrained(
        args.pretrained, pretrained_config=pretrained_cfg, finetune_config=policy, planner_init=args.planner_init,
        checkpoint_layers=train_cfg["checkpoint_layers"],
    )
    names = ("loss", "video", *train_cfg["action_loss_names"])
    if hasattr(model, "planner"):
        model.planner.prepare_for_training()
        names += ("subtask_ce",)
    model.to(device, torch.bfloat16)
    engine = build_engine(model, joint_parameters(model, train_cfg), train_cfg, accum)

    def joint_step(examples):
        inputs = encode_batch(vae, text_encoder, examples, device, packing=packing)
        loss, terms = compute_loss(engine, train_cfg, **inputs)
        return loss, torch.cat([loss.detach().reshape(1), terms])

    def export_policy(folder, ema):
        weights = ema.gather_weights()
        if weights is not None:
            save_pretrained(folder, model.config, weights, components=args.pretrained, planner=getattr(model, "planner", None))

    return engine, joint_step, names, export_policy


def train(args, config, dataset, pretrained_cfg):
    import deepspeed

    train_cfg = config["training"]
    policy_cfg = config["policy"]
    deepspeed.init_distributed(dist_backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    micro, batch = train_cfg["micro_batch"], train_cfg["global_batch"]
    accum, rem = divmod(batch, micro * world)
    if rem or accum < 1:
        raise ValueError("global_batch must be divisible by micro_batch × world size")
    out = args.output.resolve()
    checkpoint_dir = out / "checkpoints"
    if not args.resume and (checkpoint_dir.exists() or (out / "export").exists()):
        raise FileExistsError(f"Existing training output: {out}; choose --resume or a new --output")
    out.mkdir(parents=True, exist_ok=True)
    # Runtime robot selection does not change the training state.
    training_policy = {**policy_cfg, "model": policy_cfg["model"].copy()}
    training_policy["model"].pop("robot_profiles", None)
    signature = dict(
        stage=args.stage, planner_init=str(args.planner_init) if args.planner_init else None,
        training=train_cfg, policy=training_policy, world=world, data=str(dataset.path.resolve()),
        components={name: str((args.pretrained / name).resolve(strict=True)) for name in COMPONENTS},
    )
    seed = train_cfg["seed"]
    torch.manual_seed(seed)
    engine, train_step, names, export = build_stage(args, config, pretrained_cfg, device, accum)
    ema = None
    if args.stage == "joint":
        ema = EMA(engine.module, decay=train_cfg["ema_decay"], power=train_cfg["ema_power"])

    step = 0
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)
    if args.resume:
        step = load_checkpoint(checkpoint_dir, engine, ema, signature)
    end = min(train_cfg["steps"], args.stop_after or train_cfg["steps"])
    if end < step:
        raise ValueError(f"Requested stopping point {end} precedes checkpoint step {step}")
    batches = dataset.batch_sampler(step, end, rank, world)
    loader = DataLoader(
        dataset, batch_sampler=batches, num_workers=train_cfg["workers"], collate_fn=collate_samples,
        generator=torch.Generator().manual_seed(seed + rank),
    )
    if args.stage == "planner":
        loader = planner_batches(loader, engine.module.processor.tokenizer, train_cfg, accum, device)
    metrics = torch.zeros(len(names), device=device)
    for i, examples in enumerate(loader, 1):
        loss, values = train_step(examples)
        metrics += values
        engine.backward(loss)
        engine.step()
        if i % accum:
            continue
        step += 1
        if ema is not None:
            ema.update(step)
        dist.all_reduce(metrics)
        if rank == 0:
            values = (metrics / (accum * world)).tolist()
            print(json.dumps(dict(step=step, **dict(zip(names, values, strict=True)))), flush=True)
        metrics.zero_()
        if step % train_cfg["save_interval"] == 0 or step == end:
            save_checkpoint(checkpoint_dir, engine, ema, step, signature)
    # A completed run can resume with an empty loader to retry the export.
    export(out / "export", ema)


def parse_args():
    recipes = {
        path.parent.name.replace("_", "-"): path
        for path in sorted(BENCHMARKS.glob("*/train.yaml"))
        if (path.parent / "dataset.py").is_file()
    }
    parser = argparse.ArgumentParser(description="Run fine-tuning with torchrun")
    parser.add_argument("--benchmark", required=True, choices=recipes)
    parser.add_argument("--stage", choices=("planner", "joint"), default="joint",
                        help="Joint policy training (default) or optional standalone planner adaptation")
    parser.add_argument("--config", type=Path, help="Override the benchmark's train.yaml")
    parser.add_argument("--dataset-root", type=Path, help="Dataset root (default: assets/datasets/BENCHMARK)")
    parser.add_argument("--pretrained", default=MIDTRAIN,
                        help="Mid-training Hugging Face repo ID or local directory (default: %(default)s)")
    parser.add_argument("--planner-init", help="Pretrained standalone planner VLM: local directory or Hugging Face repo ID")
    parser.add_argument("--output", type=Path, help="Default: outputs/BENCHMARK (planner stage: append /planner)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--global-batch", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--stop-after", type=int, help="Stop and checkpoint at this step without changing the schedule")
    args = parser.parse_args()
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after must be positive")
    recipe = recipes[args.benchmark]
    args.config = args.config or recipe
    if not args.config.is_file():
        parser.error(f"Missing training config: {args.config}")
    config = yaml.safe_load(args.config.read_text())
    has_planner = "planner" in config["policy"].get("model", {})
    default_output = Path("outputs") / args.benchmark
    args.output = args.output or (default_output / "planner" if args.stage == "planner" else default_output)
    args.overrides = {}
    for key in ("micro_batch", "global_batch", "workers"):
        value = getattr(args, key)
        if value is not None:
            if value < (0 if key == "workers" else 1):
                parser.error(f"Invalid {key}")
            args.overrides[key] = value
    root = args.dataset_root or Path("assets/datasets") / args.benchmark
    args.dataset_root = root.expanduser().resolve()
    if not args.dataset_root.is_dir():
        parser.error(f"Missing dataset root: {args.dataset_root}")
    args.planner_revision = None
    if has_planner and args.stage == "joint":
        if args.planner_init is None:
            source = config.get("planner_init")
            if not isinstance(source, dict) or not source.get("repo_id") or not source.get("revision"):
                parser.error("Set planner_init.repo_id and planner_init.revision or pass --planner-init")
            args.planner_init = source["repo_id"]
            args.planner_revision = source["revision"]
    elif args.planner_init is not None:
        parser.error("--planner-init requires joint training with a planner recipe")
    if args.stage == "planner" and (not has_planner or "planner_training" not in config):
        parser.error("--stage planner requires a recipe with planner_training settings")
    return args, recipe.parent.name, config


def main():
    args, benchmark, recipe = parse_args()
    args.pretrained = resolve_model(args.pretrained)
    pretrained_cfg = load_config(args.pretrained)
    if "planner" in pretrained_cfg["model"]:
        raise ValueError("Expected mid-training weights without a planner; pass --pretrained DIR")
    if args.planner_init:
        args.planner_init = resolve_model(args.planner_init, standalone_vlm=True, revision=args.planner_revision)
        if not (args.planner_init / "config.json").is_file() or (args.planner_init / "planner_config.json").exists():
            raise ValueError("--planner-init must be a standalone Transformers VLM, not a joint policy component")
    config = resolve_training_config(recipe, pretrained_cfg, benchmark, stage=args.stage)
    config["training"].update(args.overrides)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dataset = import_module(f"examples.benchmarks.{benchmark}.dataset").Dataset(args.dataset_root, config)
    try:
        train(args, config, dataset, pretrained_cfg)
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
