# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load HWM-0 and predict physical action chunks from camera observations."""

from pathlib import Path

import numpy as np
import torch

from .models.flow_matching import get_sampling_schedule
from .models.hwm0 import HWM0
from .models.vae import WanEncoder
from .models.vlm.qwen35 import QwenEncoder, reset_rope
from .utils.policy_interface import PolicyInterface
from .utils.model_io import load_config, resolve_model, save_pretrained
from .utils.processing.image import check_history_images, mosaic
from .utils.processing.normalizer import vector


class HWM0Pipeline(torch.nn.Module):
    @classmethod
    def from_pretrained(cls, folder, device="cuda", *, robot=None, arms=None):
        """Load a local or Hub model, optionally selecting a robot or arm layout."""
        folder = resolve_model(folder)
        config = load_config(folder, robot=robot, arms=arms)
        return cls(folder, config, device)

    @property
    def config(self):
        return self.model.config

    def save_pretrained(self, folder):
        save_pretrained(folder, self.config, self.model.state_dict(), components=self.folder,
                        planner=getattr(self.model, "planner", None))

    def __init__(self, folder, config, device):
        super().__init__()
        self.device = torch.device(device)
        self.folder = Path(folder)
        self.model = HWM0.from_pretrained(folder, pretrained_config=config)
        cfg, io = self.config["model"], self.config["interface"]
        self.interface = PolicyInterface(io)
        self.chunk_size = io["chunk_size"]
        self.steps = int(cfg["denoising_steps"])
        self.video_shift, self.action_shift = cfg["video_shift"], cfg["action_shift"]
        self.times = cfg["latent_timestamps"]
        self.state_dim, self.state_indices, self.active_state_indices = PolicyInterface.model_channels(io, cfg, "state")
        self.action_dim, self.action_indices, self.active_action_indices = PolicyInterface.model_channels(io, cfg, "action")
        self.noise_seed = cfg.get("noise_seed")
        if self.steps <= 0 or not self.times or self.times[0] != 0 or self.video_shift <= 0 or self.action_shift <= 0:
            raise ValueError("Invalid denoising schedule")
        self.vae = WanEncoder(self.folder / "vae", io)
        self.text_encoder = QwenEncoder(self.folder / "text_encoder", cfg, training_kernels=False)
        self.requires_grad_(False).to(torch.bfloat16).to(self.device).eval()
        reset_rope(self)

    def prepare(self, obs):
        """Validate one observation before it can enter a shared inference batch."""
        io = self.interface.config
        cameras = obs["image"]
        if (len(cameras) != io["cameras"]
                or any(not isinstance(x, np.ndarray) or x.ndim != 3 or x.shape[-1] != 3
                       or x.dtype != np.uint8 or not x.size for x in cameras)
                or not isinstance(obs["lang"], str) or not obs["lang"].strip()):
            raise ValueError("Expected a nonempty instruction and the declared RGB camera views")
        check_history_images(obs["memory_images"])
        state = self.interface.state_normalizer.normalize(vector(obs["state"], io["state"]["size"]))
        return {**obs, "state": state, "memory_times": self.interface.history_times(obs)}

    def predict(self, observations):
        """Predict physical actions from a batch of unnormalized observations."""
        return self.predict_prepared([self.prepare(obs) for obs in observations])

    @torch.inference_mode()
    def predict_prepared(self, examples):
        device, dtype = self.device, torch.bfloat16
        n = len(examples)
        pixels = [mosaic(x["image"]) for x in examples]
        planner_tokens = subtasks = None
        if hasattr(self.model, "planner"):
            planner_tokens, subtasks = self.model.planner.generate(examples, pixels)
        context, context_mask = self.text_encoder(examples, pixels, device, subtasks=subtasks)
        rgb = torch.from_numpy(np.stack(pixels).astype(np.float32) / 127.5 - 1.0)
        first = self.vae.encode(rgb.permute(0, 3, 1, 2)[:, :, None].to(device, dtype))
        history = self.vae.encode_history(examples, pixels)
        action_inputs = self._prepare_action_inputs(examples)
        seeds = [ex.get("noise_seed", self.noise_seed) for ex in examples]
        actions = self._sample_actions(first, context, context_mask, history, action_inputs, planner_tokens, seeds)
        return self._decode_actions(actions, n)

    def _prepare_action_inputs(self, examples):
        """Scatter observations and mark active model channels for denoising."""
        n = len(examples)
        device, dtype = self.device, torch.bfloat16
        state = torch.zeros(n, 1, self.state_dim, device=device, dtype=dtype)
        observed = np.stack([x["state"] for x in examples])
        state[..., self.state_indices] = torch.as_tensor(observed, device=device, dtype=dtype)[:, None]
        state_mask = torch.zeros(n, 1, self.state_dim, device=device, dtype=torch.bool)
        state_mask[..., self.active_state_indices] = True
        act_mask = torch.zeros(n, self.chunk_size, self.action_dim, device=device, dtype=torch.bool)
        act_mask[..., self.active_action_indices] = True
        return dict(state=state, state_mask=state_mask, action_mask=act_mask)

    def _decode_actions(self, actions, batch_size):
        """Gather the physical action channels and undo training normalization."""
        prediction = actions[..., self.action_indices].float().cpu().numpy()
        self.interface.check_actions(prediction, batch_size)
        output = self.interface.action_normalizer.denormalize(prediction)
        if not np.isfinite(output).all():
            raise ValueError("Policy action overflow after affine decoding")
        return output

    def _sample_actions(self, first, context, context_mask, history, action_inputs, planner_tokens, seeds):
        """Denoise video [B,C,T,H,W] and actions [B,L,D] while keeping the observed frame fixed."""
        device, dtype = first.device, first.dtype
        n = len(first)
        act_mask = action_inputs["action_mask"]
        generators = [torch.Generator(device=device).manual_seed(s) if s is not None else None for s in seeds]

        def noise_chunk(*shape):
            if all(g is None for g in generators):
                return torch.randn(n, *shape, device=device, dtype=dtype)
            return torch.cat([torch.randn(1, *shape, device=device, dtype=dtype, generator=g) for g in generators])

        video_latents = noise_chunk(first.shape[1], len(self.times), *first.shape[-2:])
        video_latents[:, :, :1] = first
        action_noise = noise_chunk(*act_mask.shape[1:])
        action_latents = action_noise
        video_timesteps, video_deltas = get_sampling_schedule(self.video_shift, self.steps, device)
        action_timesteps, action_deltas = get_sampling_schedule(self.action_shift, self.steps, device)
        conditioning = self.model.prepare_conditioning(
            video_latents, action_latents, context, context_mask, history, action_inputs, planner_tokens=planner_tokens,
        )
        for i in range(self.steps):
            video_velocity, action_velocity = self.model(
                video_latents, action_latents, video_timesteps[i].expand(n), action_timesteps[i].expand(n), conditioning,
            )
            video_latents = video_latents + video_velocity * video_deltas[i]
            action_latents = action_latents + action_velocity * action_deltas[i]
            # Inactive channels follow their original noise down to zero.
            next_sigma = action_timesteps[i + 1] / 1000 if i + 1 < self.steps else 0.
            action_latents = torch.where(act_mask, action_latents, action_noise * next_sigma)
            video_latents[:, :, :1] = first
        return action_latents
