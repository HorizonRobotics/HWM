# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Flow matching targets, velocity loss and Euler sampling."""

import torch
import torch.nn.functional as F


def shifted_sigma(u, shift):
    return shift * u / (1 + (shift - 1) * u)


def sample_training_noise(x, shift):
    """Return noisy inputs, target velocity and timesteps for flow matching."""
    noise = torch.randn_like(x)
    u = torch.rand(len(x), device=x.device)
    t = (1000 * shifted_sigma(u, shift)).to(x.dtype)
    sigma = (t / 1000).view(-1, *([1] * (x.ndim - 1)))
    return (1 - sigma) * x + sigma * noise, noise - x, t


def velocity_loss(video, video_target, frame_pad, action, action_target, mask, main_dim):
    """Exclude the observed latent and average over labeled action heads only."""
    future = F.mse_loss(video[:, :, 1:].float(), video_target[:, :, 1:].float(), reduction="none")
    err = future.mean((1, 3, 4))
    valid = ~frame_pad[:, 1:]
    video_loss = ((err * valid).sum(1) / valid.sum(1).clamp_min(1)).mean()
    heads, active = [], []
    groups = [slice(0, main_dim)]
    if action.shape[-1] > main_dim:
        groups.append(slice(main_dim, None))
    for cols in groups:
        keep = mask[..., cols]
        err = (action[..., cols].float() - action_target[..., cols].float()).square()
        token = torch.where(keep, err, 0).sum(-1) / keep.sum(-1).clamp_min(1)
        steps = keep.any(-1)
        sample = torch.where(steps, token, 0).sum(1) / steps.sum(1).clamp_min(1)
        labeled = steps.any(1)
        heads.append(sample.sum() / labeled.sum().clamp_min(1))
        active.append(labeled.any())
    total = video_loss + sum(heads) / torch.stack(active).sum().clamp_min(1)
    return total, torch.stack([video_loss, *heads]).detach()


def get_sampling_schedule(shift, steps, device):
    u = torch.linspace(1, 0, steps + 1, device=device, dtype=torch.float32)
    sigma = shifted_sigma(u, shift)
    return (1000 * sigma[:-1]).bfloat16(), sigma.diff().bfloat16()
