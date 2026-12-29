# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read and export HWM model components, configurations and weights."""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from hwm.utils.policy_interface import PolicyInterface


MIDTRAIN = "HorizonRobotics/HWM-0"
TRANSFORMER_WEIGHTS = "transformer/diffusion_pytorch_model.safetensors"
PLANNER_WEIGHTS = "planner/model.safetensors"
SCHEDULER = ("denoising_steps", "video_shift", "action_shift", "noise_seed")
COMPONENTS = ("text_encoder", "vae")
PREPROCESSING = ("text", "sample_defaults", "state_indices", "action_indices",
                 "active_state_indices", "active_action_indices", "robot_profiles")


def resolve_model(source, *, standalone_vlm=False, revision=None):
    """Prefer local directories. Only namespace/repo strings can trigger a Hub download."""
    folder = Path(source).expanduser()
    if revision is None and folder.is_dir():
        return folder.resolve()
    if (not isinstance(source, str) or source.startswith((".", "/", "~"))
            or source.count("/") != 1 or (revision is None and folder.exists())):
        raise FileNotFoundError(f"Model directory not found: {folder}")

    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import RemoteEntryNotFoundError

    if standalone_vlm:
        return Path(snapshot_download(source, revision=revision))

    # Check the layout before downloading weights, then fetch the same revision.
    try:
        manifest = Path(hf_hub_download(source, "model_index.json", revision=revision))
    except RemoteEntryNotFoundError as exc:
        raise FileNotFoundError(f"{source} has no model_index.json; use a complete HWM-0 export") from exc
    _read_index(manifest)
    return Path(snapshot_download(source, revision=manifest.parent.name))


def validate_config(config):
    PolicyInterface.validate(config["interface"])
    model = config["model"]
    for kind in ("state", "action"):
        PolicyInterface.model_channels(config["interface"], model, kind)
    if model.get("inference_numerics", "native") not in ("native", "explicit"):
        raise ValueError("inference_numerics must be native or explicit")


def model_index(has_planner):
    index = {
        "_class_name": "HWM0Pipeline",
        "transformer": "transformer/config.json",
        "scheduler": "scheduler/scheduler_config.json",
        "processor": "processor/preprocessor_config.json",
        "text_encoder": "text_encoder/config.json",
        "vae": "vae/config.json",
    }
    if has_planner:
        index["planner"] = "planner/planner_config.json"
    return index


def _read_index(path):
    index = json.loads(path.read_text())
    if not isinstance(index, dict) or index != model_index("planner" in index):
        raise ValueError(f"Invalid HWM0Pipeline component index in {path}")
    return index


def _apply_profile(config, key, name):
    if key not in config["interface"]:
        raise ValueError(f"Model does not support --{key}")
    model = config["model"]
    profiles = model.get("robot_profiles")
    if not profiles:
        raise ValueError("Model has no robot_profiles in its processor config; re-export it before switching robots")
    if name not in profiles:
        raise ValueError(f"Unknown --{key} {name!r}; choose from {', '.join(profiles)}")
    profile = profiles[name]
    config["interface"][key] = name
    if "robot_embodiment" in profile:
        model["sample_defaults"]["robot_embodiment"] = profile["robot_embodiment"]
        model["text"].pop("sample_robot_embodiment", None)
    active = [i for start, stop in profile["channels"] for i in range(start, stop)]
    model["active_state_indices"] = model["active_action_indices"] = active


def load_config(folder, *, robot=None, arms=None):
    """Read a model directory and optionally select one exported robot profile."""
    if robot is not None and arms is not None:
        raise ValueError("Choose either robot or arms, not both")
    folder = Path(folder).expanduser()
    index = _read_index(folder / "model_index.json")
    has_planner = "planner" in index
    required = [TRANSFORMER_WEIGHTS, *(index[name] for name in COMPONENTS)]
    if has_planner:
        required.extend((PLANNER_WEIGHTS, "planner/config.json"))
    for name in required:
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)

    def read(name):
        return json.loads((folder / index[name]).read_text())

    model = read("transformer")
    schedule = read("scheduler")
    processor = read("processor")
    interface = processor.pop("interface")
    if (model.keys() & {*PREPROCESSING, *SCHEDULER, "planner", "interface"}
            or processor.keys() - set(PREPROCESSING) or schedule.keys() - set(SCHEDULER)):
        raise ValueError("Misplaced HWM-0 component settings")
    if has_planner:
        model["planner"] = read("planner")
    config = {"model": {**model, **schedule, **processor}, "interface": interface}
    if robot is not None:
        _apply_profile(config, "robot", robot)
    elif arms is not None:
        _apply_profile(config, "arms", arms)
    validate_config(config)
    return config


def load_weights(folder, model):
    """Reassemble the joint training state from component-local parameter names."""
    from safetensors.torch import load_file

    folder = Path(folder)
    state = load_file(folder / TRANSFORMER_WEIGHTS, device="cpu")
    if any(key.startswith("planner.") for key in state):
        raise ValueError("Planner weights must be stored in the planner component")
    if "planner" in model:
        planner = load_file(folder / PLANNER_WEIGHTS, device="cpu")
        state.update(("planner." + key, value) for key, value in planner.items())
    return state


def save_pretrained(folder, config, state, *, components, planner=None):
    """Export a standalone model, including the frozen encoder and VAE."""
    from safetensors.torch import save_file

    validate_config(config)
    folder = Path(folder).expanduser().resolve()
    model = config["model"].copy()
    planner_state = {k.removeprefix("planner."): v for k, v in state.items() if k.startswith("planner.")}
    transformer = {k: v for k, v in state.items() if not k.startswith("planner.")}
    has_planner = planner is not None
    if (("planner" in model) != has_planner or bool(planner_state) != has_planner
            or any(k.startswith("planner_cross_attn.") for k in transformer) != has_planner):
        raise ValueError("Planner configuration, weights and cross-attention must agree")
    if not has_planner and (folder / "planner").exists():
        raise FileExistsError(f"Unexpected planner in {folder}")
    index = model_index(has_planner)
    interface = config["interface"].copy()
    processor = {key: model.pop(key) for key in PREPROCESSING if key in model}
    processor["interface"] = interface
    schedule = {key: model.pop(key) for key in SCHEDULER if key in model}
    configs = {"transformer": model, "processor": processor, "scheduler": schedule}
    if has_planner:
        configs["planner"] = model.pop("planner")

    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        root = Path(tmp)
        for name in COMPONENTS:
            source = (Path(components) / name).resolve(strict=True)
            if not (source / "config.json").is_file():
                raise FileNotFoundError(source / "config.json")
            if folder.is_relative_to(source):
                raise ValueError(f"Cannot export inside source component {source}")
            # Hub snapshots may link individual files into the shared blob cache.
            shutil.copytree(source, root / name)
        for name in configs:
            (root / name).mkdir()
        save_file(transformer, root / TRANSFORMER_WEIGHTS, metadata={"format": "pt"})
        if has_planner:
            planner.save_metadata(root / "planner")
            # Keep all strict-load keys even when Qwen ties embeddings to the LM head.
            seen = set()
            for key, tensor in planner_state.items():
                if tensor.data_ptr() in seen:
                    planner_state[key] = tensor.clone()
                seen.add(tensor.data_ptr())
            save_file(planner_state, root / PLANNER_WEIGHTS, metadata={"format": "pt"})
        if "checkpoint_sha256" in interface:
            with (root / TRANSFORMER_WEIGHTS).open("rb") as stream:
                interface["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        for name, data in configs.items():
            (root / index[name]).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        # Publish new directories whole. On resume replace only exported files,
        # never writing through an old link into the source model or Hub cache.
        for name in (*COMPONENTS, *configs):
            dest = folder / name
            if dest.is_symlink():
                dest.unlink()
            if not dest.exists():
                (root / name).rename(dest)
                continue
            for path in (root / name).rglob("*"):
                target = dest / path.relative_to(root / name)
                if path.is_dir():
                    if target.is_symlink():
                        raise FileExistsError(f"Unexpected linked subdirectory: {target}")
                    target.mkdir(exist_ok=True)
                else:
                    path.replace(target)
        # The Hub tracks downloads via config.json; HWM loads the component index.
        metadata = {"model_type": "hwm0", "architectures": ["HWM0"], "pipeline_class": index["_class_name"]}
        for filename, data in (("config.json", metadata), ("model_index.json", index)):
            path = root / filename
            path.write_text(json.dumps(data, indent=2) + "\n")
            path.replace(folder / filename)
