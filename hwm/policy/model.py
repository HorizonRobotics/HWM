from accelerate import init_empty_weights
import numpy as np
from safetensors.torch import load_file
import torch

from ..config import load_config, model_files
from ..shared.rgb import mosaic
from .branches import MoTBranchBinding
from .frontend import Frontend
from .hwm0 import HWM0ActionDiT, HWM0VideoDiT, HWM0LayerAttention


def schedule(shift, device):
    u = torch.linspace(1, 0, 21, device=device, dtype=torch.float32)
    sigma = shift * u / (1 + (shift - 1) * u)
    return (1000 * sigma[:-1]).bfloat16(), sigma.diff().bfloat16()


class Policy(torch.nn.Module):
    def __init__(self, checkpoint, device="cuda"):
        super().__init__()
        checkpoint, vlm, vae = model_files(checkpoint)
        self.device = torch.device(device)
        cfg = load_config("policy.json")
        common = dict(text_dim=2048, freq_dim=256, eps=1e-6, patch_size=(1, 2, 2), num_heads=20, num_layers=32,
                      dilated_lengths=[4], window_size=3, gated_delta_chunk_size=10240)
        with init_empty_weights(include_buffers=False):
            self.video = HWM0VideoDiT(in_dim=48, out_dim=48, dim=2560, ffn_dim=10240,
                                        layers_settings=["SWA", "SWA", "DSWA", "GATED"] * 8,
                                        enable_history_packing=True, **common)
            self.action = HWM0ActionDiT(action_dim=20, state_dim=20, specified_action_dim=11, specified_state_dim=3,
                                          dim=1024, ffn_dim=4096, layers_settings=["FA"] * 32, attn_hidden_dim=2560,
                                          state_as_action_token=True, seperated_timestep=False, **common)
        self.video.action_clock_hz = 30.
        weights = load_file(checkpoint, device="cpu")
        prefixes = ("video_dit.", "action_dit.")
        for prefix, module in zip(prefixes, (self.video, self.action), strict=True):
            subset = {k[len(prefix):]: weights.pop(k) for k in list(weights) if k.startswith(prefix)}
            module.load_state_dict(subset, strict=True, assign=True)
        if weights:
            raise ValueError("Unexpected checkpoint keys: " + str(list(weights)[:5]))
        self.front = Frontend(vlm, vae, cfg)
        self.attention = HWM0LayerAttention("flash")
        self.requires_grad_(False).to(torch.bfloat16).to(self.device).eval()

    @torch.inference_mode()
    def predict(self, examples):
        device, dtype = self.device, torch.bfloat16
        n = len(examples)
        pixels = [mosaic(x["image"]) for x in examples]
        ctx, mask = self.front.text(examples, pixels, device)
        rgb = torch.from_numpy(np.stack(pixels).astype(np.float32) / 127.5 - 1.0)
        first = self.front.encode(rgb.permute(0, 3, 1, 2)[:, :, None].to(device, dtype))
        history = self.front.history(examples, pixels, device)
        def stack(key):
            return torch.as_tensor(np.stack([x[key] for x in examples]), device=device, dtype=dtype)
        state = torch.cat((stack("state"), stack("specified_state")), dim=-1)
        if state.shape != (n, 1, 23) or not state.isfinite().all():
            raise ValueError("Expected normalized EEF20 and base pose")
        state_mask = (torch.arange(23, device=device) >= 10).expand(n, 1, -1)
        act_mask = (torch.arange(31, device=device) >= 10).expand(n, 48, -1)
        cond = dict(state=state.masked_fill(~state_mask, 0), state_mask=state_mask, action_mask=act_mask)
        seeds = [ex.get("noise_seed") for ex in examples]
        generators = [torch.Generator(device=device).manual_seed(s) for s in seeds] if all(s is not None for s in seeds) else None
        def noise_chunk(*shape):
            if generators is None:
                return torch.randn(n, *shape, device=device, dtype=dtype)
            return torch.cat([torch.randn(1, *shape, device=device, dtype=dtype, generator=g) for g in generators])
        v = noise_chunk(48, 3, *first.shape[-2:])
        v[:, :, :1] = first
        a = noise_chunk(48, 31)
        noise = a.clone()
        vt, vd = schedule(2.8, device)
        at, ad = schedule(5., device)
        valid, frames = self.video.build_token_layout(v)
        ts = torch.tensor([0., .8, 1.6], device=device, dtype=torch.float64).expand(n, -1)
        vc = self.video.prepare_conditioning(v, ctx, mask, valid, frames, history_context=history, latent_timestamps=ts)
        ac = self.action.prepare_conditioning(a, ctx, mask, condition=cond)
        experts, names = [self.video, self.action], ["video", "action"]
        for i in range(20):
            states = [self.video.prepare_step(v, vt[i].expand(n), vc), self.action.prepare_step(a, at[i].expand(n), ac)]
            branches = [MoTBranchBinding(name, e, s) for name, e, s in zip(names, experts, states)]
            attend = self.attention.prepare(branches)
            for layer in range(32):
                io = [e.mot_layer_qkv(layer, s) for e, s in zip(experts, states)]
                outputs = attend(layer, names, experts, states, io)
                states = [e.mot_layer_post_attention(layer, o, x, s) for e, o, x, s in zip(experts, outputs, io, states)]
            v = v + self.video.mot_finalize(states[0]) * vd[i]
            a = a + self.action.mot_finalize(states[1]) * ad[i]
            a = torch.where(act_mask, a, noise * (at[i+1] / 1000 if i < 19 else 0.))
            v[:, :, :1] = first
        return a[..., 20:].float().cpu().numpy()
