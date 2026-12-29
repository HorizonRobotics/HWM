# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""History-conditioned Qwen planner used by the RoboDojo checkpoint."""

from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoProcessor, GenerationConfig, Qwen3_5ForConditionalGeneration

from .sequence_packing import PackedSequence
from .qwen35 import task_prompt


@lru_cache(maxsize=16)
def _pool_weights(height, width, device):
    # Adaptive bins span floor(i*n/4)..ceil((i+1)*n/4), with overlapping edges.
    bins = torch.zeros(4, 4, height, width, dtype=torch.float32)
    for i in range(4):
        top, bottom = i * height // 4, ((i + 1) * height + 3) // 4
        for j in range(4):
            left, right = j * width // 4, ((j + 1) * width + 3) // 4
            bins[i, j, top:bottom, left:right] = 1 / ((bottom - top) * (right - left))
    return bins.view(16, -1).to(device)


class _HistoryPool(torch.autograd.Function):
    """Use the release's BF16 forward and a deterministic adjoint for overlapping bins."""

    @staticmethod
    def forward(ctx, image):
        ctx.grid = image.shape[-2:]
        return F.adaptive_avg_pool2d(image, (4, 4))

    @staticmethod
    def backward(ctx, gradient):
        # The transpose reduction avoids CUDA adaptive pooling's atomic adds.
        height, width = ctx.grid
        values = gradient.float().flatten(-2) @ _pool_weights(height, width, gradient.device)
        return values.unflatten(-1, (height, width)).to(gradient.dtype)


def history_prompt(times):
    if not times:
        past = "No past frames available."
    elif all(abs(t - i) < 1e-5 for t, i in zip(times, range(-len(times), 0))):
        past = (f"Past {len(times)} frames, 1 s apart, oldest first. "
                "The most recent frame is 1 s before the current observation." + "\n<image>" * len(times))
    else:
        past = "\n".join(f"Head camera, {-t:g} s before current:\n<image>" for t in times)
    return f"Visual history (head camera):\n{past}\nCurrent observation:\n<image>"


class Planner(nn.Module):
    """Read one pre-answer feature from each tapped layer, with independent linear maps."""

    def __init__(self, cfg, path, *, pretrained, vlm_only=False):
        super().__init__()
        self.cfg = cfg
        self.layers = [] if vlm_only else cfg["planner"]["layers"]
        self.processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        self.encoder = nn.Module()
        cls = Qwen3_5ForConditionalGeneration
        options = dict(attn_implementation="flash_attention_2", dtype=torch.bfloat16)
        if pretrained:
            if (Path(path) / "planner_config.json").exists():
                raise ValueError("Expected a standalone Hugging Face VLM, not a joint planner component")
            model = cls.from_pretrained(str(path), local_files_only=True, **options)
        else:
            config = cls.config_class.from_pretrained(str(path), local_files_only=True)
            model = cls._from_config(config, **options)
            model.tie_weights()
        if (Path(path) / "generation_config.json").exists():
            model.generation_config = GenerationConfig.from_pretrained(str(path), local_files_only=True)
        self.encoder.model = model
        width = model.config.text_config.hidden_size
        self.projections = nn.ModuleList(nn.Linear(width, cfg["video"]["dim"]) for _ in self.layers)

    @property
    def qwen(self):
        """Expose Qwen without registering a second path to encoder.model weights."""
        return self.encoder.model

    def prepare_for_training(self):
        # Loading with assign=True can break shared embedding and LM head weights.
        self.qwen.tie_weights()
        self.qwen.model.visual.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    def save_metadata(self, folder):
        self.processor.save_pretrained(folder)
        self.qwen.config.save_pretrained(folder)
        self.qwen.generation_config.save_pretrained(folder)

    def _prompt(self, sample, answer):
        text = self.cfg["text"]
        user = task_prompt(text, self.cfg["sample_defaults"], sample)
        times = sample["memory_times"]
        if len(times) != len(sample["memory_images"]) or len(times) > 20:
            raise ValueError("Expected at most 20 aligned history frames")
        parts = history_prompt(times).split("<image>")
        content = []
        for part in parts[:-1]:
            content.extend([{"type": "text", "text": part}, {"type": "image"}])
        content.extend([{"type": "text", "text": parts[-1]}, {"type": "text", "text": user}])
        marker = "__HWM_CONTINUATION__"
        assistant = text["assistant_prompt_template"].rstrip() + "\nSubtask:" + (answer if answer is not None else marker)
        roles = [{"role": "system", "content": self.cfg["planner"]["system_prompt"]},
                 {"role": "user", "content": content},
                 {"role": "assistant", "content": [{"type": "text", "text": assistant}]}]
        chat = self.processor.apply_chat_template(roles, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        if answer is None:
            if chat.count(marker) != 1:
                raise ValueError("Ambiguous planner continuation")
            return chat.partition(marker)[0]
        return chat

    def _images(self, batch, counts):
        """Pool only historical frames, keeping logical image grids in sync with MRoPE."""
        model = self.qwen
        device = next(model.parameters()).device
        backbone = model.model
        merge = backbone.visual.spatial_merge_size
        pixels = batch.pop("pixel_values")
        grids = batch["image_grid_thw"]
        features = []
        chunk = self.cfg["planner"]["encode_chunk_size"]
        start = 0
        for grid in grids.split(chunk):
            sizes = grid.prod(-1)
            end = start + int(sizes.sum())
            out = backbone.get_image_features(pixel_values=pixels[start:end].to(device),
                                              image_grid_thw=grid.to(device), return_dict=True).pooler_output
            features.extend(out.split((sizes // merge**2).tolist()) if torch.is_tensor(out) else out)
            start = end
        image_id = model.config.image_token_id
        keep = batch["attention_mask"].bool()
        cursor = 0
        for row, count in enumerate(counts):
            positions = batch["input_ids"][row].eq(image_id).nonzero().flatten()
            offset = 0
            for j in range(cursor, cursor + count):
                _, h, w = grids[j].tolist()
                image = features[j].reshape(h // merge, w // merge, -1)
                pooled = _HistoryPool.apply(image.permute(2, 0, 1).contiguous())
                size = len(features[j])
                features[j] = pooled.flatten(1).T
                grids[j, 1:] = 4 * merge
                keep[row, positions[offset + 16:offset + size]] = False
                offset += size
            cursor += count + 1
        # Left padding keeps the final prefill token aligned during greedy generation.
        for key in ("input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"):
            if key in batch:
                rows = [x[valid] for x, valid in zip(batch[key], keep)]
                pad = self.processor.tokenizer.pad_token_id if key == "input_ids" else 0
                batch[key] = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=pad, padding_side="left")
        if batch["input_ids"].shape[1] > self.cfg["text"]["tokenizer_max_len"]:
            raise ValueError("Planner context too long")
        return torch.cat(features)

    def _prepare_inputs(self, examples, pixels, answers=None):
        chats = [self._prompt(sample, None if answers is None else answers[i]) for i, sample in enumerate(examples)]
        images = [im for s, current in zip(examples, pixels, strict=True) for im in [*s["memory_images"], current]]
        batch = self.processor(text=chats, images=images, padding=True, return_tensors="pt",
                               images_kwargs={"max_pixels": self.cfg["text"]["max_pixels"], "do_resize": True})
        features = self._images(batch, [len(s["memory_images"]) for s in examples])
        model = self.qwen
        ids = batch["input_ids"]
        indices = (ids.flatten() == model.config.image_token_id).nonzero().flatten()
        if len(indices) != len(features):
            raise ValueError("Planner image tokens and features do not align")
        inputs = {k: v.to(features.device) for k, v in batch.items()}
        embeddings = model.get_input_embeddings()(inputs["input_ids"])
        inputs["inputs_embeds"] = embeddings.flatten(0, 1).index_copy(
            0, indices.to(features.device), features.to(embeddings),
        ).view_as(embeddings)
        return batch, inputs

    @contextmanager
    def _capture(self, *, prefill_only=False):
        """Capture decoder outputs before final RMSNorm, including the last tapped layer."""
        layers = self.qwen.model.language_model.layers
        selected = {}

        def capture(layer):
            def hook(module, args, output):
                if layer not in selected:
                    hidden = output[0] if isinstance(output, tuple) else output
                    # Generation uses the last left-padded prompt position, never decoded tokens.
                    selected[layer] = hidden[:, -1].clone() if prefill_only else hidden
            return hook

        with ExitStack() as stack:
            for layer in self.layers:
                block = layers[layer - 1]
                stack.enter_context(block.register_forward_hook(capture(layer)))
            yield selected

    def _project(self, selected):
        tokens = [proj(selected[i].to(proj.weight.dtype)) for i, proj in zip(self.layers, self.projections)]
        return torch.stack(tokens, dim=1)

    def _answer_targets(self, ids, answers):
        """Supervise answer tokens and EOS, taking the planner feature just before the answer."""
        tokenizer = self.processor.tokenizer
        targets = torch.full_like(ids, -100)
        positions = []
        for i, text in enumerate(answers):
            answer = tokenizer.encode(text, add_special_tokens=False)
            end = int((ids[i] == tokenizer.eos_token_id).nonzero()[-1])
            start = end - len(answer)
            if not answer or start < 1 or ids[i, start:end].tolist() != answer:
                raise ValueError("Invalid planner answer boundary")
            positions.append(start - 1)
            targets[i, start:end + 1] = ids[i, start:end + 1]
        return targets, positions

    def _answer_loss(self, hidden, targets, sample_weights):
        rows, cols = (targets[:, 1:] != -100).nonzero(as_tuple=True)
        indices = (rows * targets.size(1) + cols).to(hidden.device)
        logits = self.qwen.lm_head(hidden.flatten(0, 1).index_select(0, indices))
        errors = F.cross_entropy(logits.float(), targets[rows, cols + 1].to(hidden.device), reduction="none")
        if sample_weights is None:
            return errors.mean()
        weights = errors.new_tensor(sample_weights)[rows.to(hidden.device)]
        return (errors * weights).sum() / weights.sum()

    def forward(self, examples, pixels, *, sample_weights=None, packing=None) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Return projected features (None for VLM-only training) and answer token loss."""
        answers = [" " + sample["subtask"].strip() for sample in examples]
        batch, inputs = self._prepare_inputs(examples, pixels, answers)
        targets, positions = self._answer_targets(batch["input_ids"], answers)
        backbone = self.qwen.model
        # With precomputed embeddings Qwen needs explicit multimodal positions.
        inputs["position_ids"] = backbone.compute_3d_position_ids(
            input_ids=inputs.pop("input_ids"), inputs_embeds=inputs["inputs_embeds"],
            image_grid_thw=inputs["image_grid_thw"], mm_token_type_ids=inputs["mm_token_type_ids"],
            attention_mask=inputs["attention_mask"],
        )
        device = inputs["inputs_embeds"].device
        columns = torch.tensor(positions, device=device)
        with self._capture() as selected:
            if packing is None:
                rows = torch.arange(len(examples), device=device)
                hidden = backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
            else:
                layout = PackedSequence(batch["attention_mask"], device, packing["planner_length"], packing["overflow_multiple"])
                rows, columns = 0, layout.columns(columns)
                hidden = layout.encode(backbone, inputs)
        loss = self._answer_loss(hidden, targets, sample_weights)
        if not self.layers:
            return None, loss
        # Gather after decoding to preserve gradient accumulation order.
        selected = {i: state[rows, columns] for i, state in selected.items()}
        return self._project(selected), loss

    @torch.no_grad()
    def generate(self, examples, pixels) -> tuple[torch.Tensor | None, list[str]]:
        """Return prefill features and greedily decoded subtask descriptions."""
        # Generation keeps input_ids for position tracking and consumes embeddings only at prefill.
        batch, inputs = self._prepare_inputs(examples, pixels)
        with self._capture(prefill_only=True) as selected:
            sequence = self.qwen.generate(
                **inputs, max_new_tokens=128, do_sample=False, use_cache=True, num_beams=1, return_dict_in_generate=False,
            )
        generated = sequence[:, batch["input_ids"].size(1):]
        texts = self.processor.tokenizer.batch_decode(generated, skip_special_tokens=True)
        return self._project(selected) if self.layers else None, [text.strip() for text in texts]
