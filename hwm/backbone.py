import torch
from torch import nn


class HWMBackbone(nn.Module):
    def __init__(self, video_dit, vae, text_encoder):
        super().__init__()
        self.video_dit, self.vae, self.text_encoder = video_dit, vae, text_encoder
        self.vae_scale_factor_temporal = vae.temporal_downsample_factor
        self.vae_z_dim = vae.z_dim
        patch_volume = int(video_dit.patch_embedding.weight[0, 0].numel())
        if (
            video_dit.patch_embedding.in_channels != self.vae_z_dim
            or video_dit.head.head.out_features != self.vae_z_dim * patch_volume
        ):
            raise ValueError(
                f"HWM video input/output channels must match VAE z_dim={self.vae_z_dim}"
            )

    @torch.no_grad()
    def encode_video_latents(self, video_tensor, device, **kwargs):
        return self.vae.encode(video_tensor, device=device).to(video_tensor.dtype)
