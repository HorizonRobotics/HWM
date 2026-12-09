from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLWan
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from .qwen_norm import GatedRMSNorm, qwen_chunk_attention
from .history import HistoryLatents
from .rotary import protect_qwen35_rope


class Frontend(torch.nn.Module):
    def __init__(self, assets, config):
        super().__init__()
        vlm, vae = Path(assets) / "frozen_vlm", Path(assets) / "vae"
        if not all((p / "config.json").is_file() for p in (vlm, vae)):
            raise FileNotFoundError("Expected frozen_vlm/ and vae/ in --assets")
        self.cfg = config
        self.vae = AutoencoderKLWan.from_pretrained(str(vae), torch_dtype=torch.bfloat16, local_files_only=True)
        self.register_buffer("mean", torch.tensor(self.vae.config.latents_mean).reshape(1, -1, 1, 1, 1))
        self.register_buffer("inv_std", 1 / torch.tensor(self.vae.config.latents_std).reshape(1, -1, 1, 1, 1))
        self.qwen = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(vlm), attn_implementation="sdpa", dtype=torch.bfloat16, local_files_only=True)
        protect_qwen35_rope(self.qwen)
        for layer in self.qwen.model.language_model.layers:
            attention = getattr(layer, "linear_attn", None)
            if attention is not None:
                attention.norm = GatedRMSNorm(attention.norm.weight, attention.layer_norm_epsilon)
                attention.chunk_gated_delta_rule = qwen_chunk_attention
        self.processor = AutoProcessor.from_pretrained(str(vlm), local_files_only=True)
        self.processor.tokenizer.padding_side = "right"

    def text(self, examples, pixels, device):
        t = self.cfg["text"]
        chats, prefix_lengths = [], []
        render = self.processor.apply_chat_template
        options = dict(add_generation_prompt=False, enable_thinking=False, tokenize=False)
        for ex in examples:
            task = ex["lang"].strip().rstrip(". ")
            if not task:
                raise ValueError("Missing task instruction")
            user = t["user_prompt_template"].format(**self.cfg["sample_defaults"]) + t["optional_separator"] + "Task instruction: " + task + "."
            system = {"role": "system", "content": t["system_prompt"]}
            msgs = [system, {"role": "user", "content": [
                {"type": "text", "text": t["observation_prompt"]}, {"type": "image"}, {"type": "text", "text": user}]},
                {"role": "assistant", "content": [{"type": "text", "text": t["assistant_prompt_template"]}]}]
            chat = render(msgs, **options)
            marker = "__CHAT_CONTENT_BOUNDARY__"
            marked = render([system, {"role": "user", "content": [{"type": "text", "text": marker}]}], **options)
            prefix, found, _ = marked.partition(marker)
            if not found or not chat.startswith(prefix):
                raise ValueError("Incompatible frozen tokenizer chat template")
            chats.append(chat)
            prefix_lengths.append(len(prefix))
        inputs = self.processor(text=chats, images=pixels, padding=True, truncation=False, return_tensors="pt",
                                return_offsets_mapping=True, images_kwargs={"max_pixels": t["max_pixels"], "do_resize": True})
        if inputs["input_ids"].shape[1] > t["tokenizer_max_len"]:
            raise ValueError("Instruction exceeds the checkpoint context window")
        valid = inputs["attention_mask"].bool()
        content = valid & (inputs.pop("offset_mapping")[..., 1] > torch.tensor(prefix_lengths)[:, None])
        if not content.any(1).all():
            raise ValueError("No instruction tokens")
        keep = (valid & (torch.arange(valid.shape[1])[None] >= content.long().argmax(1)[:, None])).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.qwen(**{k: v.to(device) for k, v in inputs.items()}, output_hidden_states=True,
                               use_cache=False, logits_to_keep=1).hidden_states[-1]
        lengths = keep.sum(1)
        valid = torch.arange(int(lengths.max()), device=device)[None] < lengths[:, None]
        result = hidden.new_zeros((*valid.shape, hidden.shape[-1]))
        result[valid] = hidden[keep]
        return result.to(torch.bfloat16), valid

    def encode(self, x):
        latent = self.vae.encode(x).latent_dist.mode()
        return ((latent.float() - self.mean.float()) * self.inv_std.float()).to(latent.dtype)

    def history(self, examples, mosaics, device):
        latents, times = [None] * len(examples), [None] * len(examples)
        buckets = {}
        for i, (x, current) in enumerate(zip(examples, mosaics, strict=True)):
            past = list(x["memory_images"])
            offsets = list(x["memory_frame_offsets"])
            step = int(x["memory_control_step"])
            expected = [v for v in range(-240, 0, 30) if step + v >= 0]
            if step < 0 or offsets != expected or len(past) != len(offsets):
                raise ValueError("Incomplete left-camera history on the 30 Hz model clock")
            if not past:
                continue
            if any(im.shape != (256, 320, 3) or im.dtype != np.uint8 for im in past):
                raise ValueError("Invalid historical RGB frame")
            pad = -len(past) % 4
            frames = [past[0]] * pad + past + [current[:256]]
            ticks = [offsets[0]] * pad + offsets + [0]
            buckets.setdefault(len(frames), []).append((i, frames, [ticks[0], *ticks[4::4]]))
        for rows in buckets.values():
            indices, frames, ticks = zip(*rows)
            batch = torch.from_numpy(np.stack(frames)).to(device=device, dtype=torch.bfloat16)
            enc = self.encode(batch.permute(0, 4, 1, 2, 3).div(127.5).sub(1))
            ts = torch.tensor(ticks, device=device, dtype=torch.float32) / 30
            for i, z, t in zip(indices, enc, ts, strict=True):
                latents[i], times[i] = z, t
        return HistoryLatents(latents, times)
