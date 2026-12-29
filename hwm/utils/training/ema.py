# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exponential moving average of model parameters, sharded across ranks."""

import torch
import torch.distributed as dist


class EMA:
    def __init__(self, model, *, decay, power):
        self.decay = decay
        self.power = power
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.params = list(model.named_parameters())
        # Track tied parameters once, but restore every name for strict loading.
        names = {id(p): name for name, p in self.params}
        self.aliases = {
            name: names[id(p)] for name, p in model.named_parameters(remove_duplicate=False)
            if name != names[id(p)]
        }
        self.local_params = self.params[self.rank::self.world]
        self.shadow = {name: p.detach().float().clone() for name, p in self.local_params}

    @torch.no_grad()
    def update(self, step):
        decay = min(self.decay, 1 - step ** -self.power)
        for name, p in self.local_params:
            self.shadow[name].lerp_(p.detach().float(), 1 - decay)

    def state_dict(self):
        """Return this rank's FP32 shard for training recovery."""
        return self.shadow

    def load_state_dict(self, state):
        if state.keys() != self.shadow.keys():
            raise ValueError("EMA checkpoint does not match this rank's parameters")
        for name, value in self.shadow.items():
            value.copy_(state[name])

    @torch.no_grad()
    def gather_weights(self):
        """All ranks participate; only rank zero returns full CPU weights in model dtype."""
        weights = {}
        for i, (name, p) in enumerate(self.params):
            owner = i % self.world
            value = self.shadow[name].to(p.dtype) if owner == self.rank else torch.empty_like(p)
            if self.world > 1:
                dist.broadcast(value, owner)
            if self.rank == 0:
                weights[name] = value.cpu()
        if self.rank == 0:
            weights.update({alias: weights[name].clone() for alias, name in self.aliases.items()})
            return weights
