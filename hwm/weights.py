# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].


from collections.abc import Mapping, Sequence

import torch


def build_model_for_loading(
    factory, *, device="cpu", torch_dtype=torch.float32, on_meta=False
):
    """Construct parameters once, keeping runtime buffers real for checkpoint assignment."""
    if on_meta:
        from accelerate import init_empty_weights

        with init_empty_weights(include_buffers=False):
            model = factory()
        return model.to(dtype=torch_dtype)
    return factory().to(device=device, dtype=torch_dtype)


def filter_checkpoint_state_dict(
    state_dict: dict[str, torch.Tensor], include_prefixes: Sequence[str] | None = None
) -> dict[str, torch.Tensor]:
    """Select explicit prefixes for a portable weight export."""
    if include_prefixes is None:
        return state_dict
    if isinstance(include_prefixes, str):
        raise ValueError(
            "checkpoint_include_prefixes must be a sequence of non-empty strings"
        )
    prefixes = tuple(include_prefixes)
    if not prefixes or any(
        not isinstance(prefix, str) or not prefix for prefix in prefixes
    ):
        raise ValueError("checkpoint_include_prefixes must contain non-empty prefixes")
    filtered = {
        key: value for key, value in state_dict.items() if key.startswith(prefixes)
    }
    missing = [
        prefix
        for prefix in prefixes
        if not any(key.startswith(prefix) for key in filtered)
    ]
    if missing:
        raise ValueError(
            f"checkpoint_include_prefixes matched no state_dict keys for: {missing}"
        )
    return filtered


def model_weight_aliases(model: torch.nn.Module) -> dict[str, str]:
    """Describe names bound to the same parameter or persistent buffer object."""
    state_keys = model.state_dict().keys()
    canonical = {}
    aliases = {}
    for name, value in (
        *model.named_parameters(remove_duplicate=False),
        *model.named_buffers(remove_duplicate=False),
    ):
        if name not in state_keys:
            continue
        if id(value) in canonical:
            aliases[name] = canonical[id(value)]
        else:
            canonical[id(value)] = name
    return aliases


def load_model_weights(
    model: torch.nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    *,
    aliases: Mapping[str, str] | None = None,
    include_prefixes: Sequence[str] | None = None,
) -> bool:
    """Strictly load weights and preserve object ties when materializing meta tensors.

    Missing names are filled only for aliases proved by the constructed model.
    Saved aliases additionally verify that the sharing contract has not changed.
    With explicit prefixes, require every selected key and retain constructed
    weights elsewhere. Callers must check for remaining meta tensors once all
    initialization sources and runtime buffers have been loaded.
    """
    target_aliases = model_weight_aliases(model)
    if aliases is not None and dict(aliases) != target_aliases:
        raise ValueError(
            "Saved model weight aliases disagree with the constructed model"
        )
    target_state = model.state_dict()
    if include_prefixes is not None:
        expected = set(filter_checkpoint_state_dict(target_state, include_prefixes))
        missing = expected - state_dict.keys()
        unexpected = state_dict.keys() - expected
        if missing or unexpected:
            raise RuntimeError(
                f"Invalid filtered checkpoint; missing required keys: {sorted(missing)}; "
                f"unexpected keys: {sorted(unexpected)}"
            )
    expanded = dict(state_dict)
    groups: dict[str, list[str]] = {}
    for name, canonical in target_aliases.items():
        groups.setdefault(canonical, [canonical]).append(name)
    for names in groups.values():
        present = [name for name in names if name in expanded]
        if not present:
            continue
        value = expanded[present[0]]
        for name in present[1:]:
            other = expanded[name]
            if (
                value.shape != other.shape
                or value.dtype != other.dtype
                or not torch.equal(value, other)
            ):
                raise ValueError(
                    f"Conflicting checkpoint values for shared weights: {names}"
                )
        for name in names:
            expanded[name] = value
    if include_prefixes is not None:
        expanded = {**target_state, **expanded}
    used_assign = any(value.is_meta for value in target_state.values())
    if used_assign:
        unexpected = expanded.keys() - target_state.keys()
        if unexpected:
            raise RuntimeError(
                f"Unexpected keys in model checkpoint: {sorted(unexpected)}"
            )
        # Match copy-based loading and retain destination precision, including FP32 query banks.
        expanded = {
            name: value.to(dtype=target_state[name].dtype)
            for name, value in expanded.items()
        }
    model.load_state_dict(expanded, strict=True, assign=used_assign)
    if used_assign:
        # assign=True creates separate Parameter objects even for tied names.
        for name, canonical in target_aliases.items():
            parent_name, _, attribute = name.rpartition(".")
            source_parent, _, source_attribute = canonical.rpartition(".")
            setattr(
                model.get_submodule(parent_name),
                attribute,
                getattr(model.get_submodule(source_parent), source_attribute),
            )
    return used_assign
