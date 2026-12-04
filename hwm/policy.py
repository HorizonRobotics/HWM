"""HWM inference for one Mind2Act rollout."""

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from torch import nn

from .backbone import HWMBackbone
from .codec import CAMERAS, Mind2ActPolicyCodec
from .denoise import Denoiser
from .encode_history import encode_history_context
from .images import compose_video, current_images_to_pil
from .layers import HWMLayerAttention, build_action_dit, build_video_dit
from .memory import VisualMemoryConfig, validate_memory
from .mot import MoT
from .prompts import format_chat_condition
from .scheduler import FlowScheduler
from .text_encoder import _QWen3_5_VL_Interface
from .vae import DiffusersWanVAE
from .weights import load_model_weights


class HWM(nn.Module, Denoiser):
    def __init__(self, config):
        super().__init__()
        self.cfg = config
        dtype = torch.bfloat16
        video = build_video_dit(
            video_dit_config=config.video_layers,
            torch_dtype=dtype,
            init_from_config_only=True,
        )
        video.action_clock_hz = config.fps
        vae = DiffusersWanVAE(config.vae, torch_dtype=dtype)
        text = config.text
        encoder = _QWen3_5_VL_Interface(
            pretrained_model_name_or_path=config.text_encoder,
            torch_dtype=dtype,
            padding_side="right",
            tokenizer_max_length=text.tokenizer_max_len,
            system_prompt=text.system_prompt,
            chat_template=text.chat_template,
            add_generation_prompt=text.add_generation_prompt,
            feature_selection=text.feature_selection,
            enable_thinking=text.enable_thinking,
        )
        self.backbone = HWMBackbone(video, vae, encoder)
        self.action_model = build_action_dit(
            video_dit=video,
            action_config=config.action_layers,
            action_dim=20,
            state_dim=20,
            torch_dtype=dtype,
            init_from_config_only=True,
        )
        self.mot = MoT(
            layer_attention=HWMLayerAttention(config.video_layers.attn_method)
        )
        self.action_horizon = config.action_horizon
        self.num_video_frames = config.video_frames
        self.video_num_infer_steps = config.denoising_steps
        self.video_scheduler = FlowScheduler(config.time_scale, config.video_shift)
        self.action_scheduler = FlowScheduler(config.time_scale, config.action_shift)
        self.history_config = VisualMemoryConfig.from_mapping(config.history)

    @torch.inference_mode()
    def predict(self, example):
        device, dtype = next(self.parameters()).device, torch.bfloat16
        video, _ = compose_video(
            example["image"],
            self.cfg.layout,
            preprocessing=self.cfg.image_preprocessing,
            quantize=True,
        )
        current = torch.from_numpy(video[:, 0])
        rgb = (
            ((current.float() + 1) * 127.5)
            .round()
            .clamp(0, 255)
            .byte()
            .permute(1, 2, 0)
            .contiguous()
            .numpy()
        )
        text = self.cfg.text
        encoder = self.backbone.text_encoder
        inputs, selected = encoder.make_prompt_preparer().prepare_condition_inputs(
            [format_chat_condition(example, text)],
            [[rgb]],
            observation_prompt=text.observation_prompt,
            max_pixels=text.max_pixels,
        )
        context, mask = encoder.encode_prompt_inputs(inputs, selected, device=device)
        frames = torch.from_numpy(np.ascontiguousarray(video[None])).to(
            device=device, dtype=dtype
        )
        latents = self.backbone.encode_video_latents(frames[:, :, :1], device=device)
        history = encode_history_context(
            self.backbone,
            [{**example, "image": [rgb]}],
            self.history_config,
            self.cfg.fps,
            current_images_to_pil,
            device,
            dtype,
        )
        indices = torch.as_tensor(
            example["frame_indices"], dtype=torch.float64, device=device
        )
        times = (indices - indices[0]) / self.cfg.fps
        actions = self._predict_action_joint(
            latents,
            context.to(dtype),
            mask,
            self.video_num_infer_steps,
            action_condition=self._action_condition(
                [example], device, dtype, inference=True
            ),
            history_context=history,
            latent_timestamps=times[:: self.backbone.vae_scale_factor_temporal][None],
        )
        return actions[0].detach().float().cpu().numpy()


class Policy:
    def __init__(self, model_root):
        self.config = OmegaConf.load(model_root / "inference.yaml")
        self.checkpoint = model_root / "checkpoints/steps_50000_ema.pt"
        self.model = HWM(self.config)
        weights = torch.load(
            self.checkpoint, map_location="cpu", weights_only=True, mmap=True
        )
        load_model_weights(
            self.model,
            weights,
            include_prefixes=["backbone.video_dit.", "action_model."],
        )
        self.model.to(torch.bfloat16).cuda().eval().requires_grad_(False)
        self.codec = Mind2ActPolicyCodec(
            OmegaConf.load(model_root / "normalization.yaml")
        )

    def action(self, example):
        images, offsets = validate_memory(example, self.model.history_config)
        views = [
            Image.fromarray(example["camera_observations"][role]["image"])
            for role in CAMERAS
        ]
        observed = self.codec.prepare_observation(
            {
                **self.config.prompt_defaults,
                **example,
                "image": views,
                "memory_images": images,
                "memory_frame_offsets": offsets,
            }
        )
        return self.codec.unpack_prediction(observed, self.model.predict(observed))
