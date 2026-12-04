from __future__ import annotations
from typing import Optional
from dataclasses import replace
import torch
from .mot import MoTBranchBinding


def _sample_inference_noise(*shape, device, dtype, generator):
    if isinstance(generator, list):
        # Retain each request's original draw shape and advance its own stream
        # across the video and action draws.
        return torch.cat(
            [
                torch.randn(size, *shape[1:], device=device, dtype=dtype, generator=rng)
                for size, rng in generator
            ],
            dim=0,
        )
    return torch.randn(*shape, device=device, dtype=dtype, generator=generator)


class Denoiser:
    """HWM framework: backend components + shared MoT and flow-matching loops."""

    @staticmethod
    def _combine_cfg(prediction, scale):
        if scale == 1:
            return prediction.chunk(2)[1]
        negative, positive = prediction.float().chunk(2)
        return (negative + scale * (positive - negative)).to(prediction.dtype)

    def _predict_action_joint(
        self,
        first_frame_latents: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        num_inference_steps: Optional[int] = None,
        generator: torch.Generator | list[tuple[int, torch.Generator]] | None = None,
        action_context=None,
        action_context_mask=None,
        action_condition=None,
        return_video_latents=False,
        history_context=None,
        latent_timestamps=None,
        video_guidance_scale=1.0,
        action_guidance_scale=1.0,
    ) -> torch.Tensor:
        device = first_frame_latents.device
        dtype = first_frame_latents.dtype
        B = first_frame_latents.shape[0]

        latent_t = (
            self.num_video_frames - 1
        ) // self.backbone.vae_scale_factor_temporal + 1
        z_dim = self.backbone.vae_z_dim
        latent_h = first_frame_latents.shape[3]
        latent_w = first_frame_latents.shape[4]
        latents_video = _sample_inference_noise(
            B,
            z_dim,
            latent_t,
            latent_h,
            latent_w,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        latents_video[:, :, 0:1] = first_frame_latents
        latents_action = _sample_inference_noise(
            B,
            self.action_horizon,
            self.action_model.action_dim,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        initial_action_noise = latents_action.clone()
        steps = num_inference_steps or self.video_num_infer_steps
        v_ts, v_ds = self.video_scheduler.build_inference_schedule(steps, device, dtype)
        a_ts, a_ds = self.action_scheduler.build_inference_schedule(
            steps, device, dtype
        )
        if len(v_ts) != len(a_ts):
            raise ValueError(
                "Joint inference requires equal video/action step counts (enforced at build)."
            )

        # Prepare fixed conditioning, layouts and the mask once for this request.
        guided = video_guidance_scale != 1 or action_guidance_scale != 1
        model_batch = 2 * B if guided else B

        def model_input(latent):
            return torch.cat((latent, latent)) if guided else latent

        if guided and latent_timestamps is not None:
            latent_timestamps = model_input(latent_timestamps)
        if guided and history_context is not None:
            history_context = replace(
                history_context,
                latents=history_context.latents * 2,
                times=history_context.times * 2,
            )
        model_video, model_action = (
            model_input(latents_video),
            model_input(latents_action),
        )
        valid, frame_ids = self.backbone.video_dit.build_token_layout(model_video)
        v_conditioning = self.backbone.video_dit.prepare_conditioning(
            model_video,
            context,
            context_mask,
            valid,
            frame_ids,
            **(
                {"history_context": history_context}
                if history_context is not None
                else {}
            ),
            **(
                {"latent_timestamps": latent_timestamps}
                if latent_timestamps is not None
                else {}
            ),
        )
        branch_condition = action_condition
        if guided and action_condition is not None:
            branch_condition = {
                key: model_input(value) for key, value in action_condition.items()
            }
        a_conditioning = self.action_model.prepare_conditioning(
            model_action,
            context if action_context is None else action_context,
            context_mask if action_context_mask is None else action_context_mask,
            **({"condition": branch_condition} if branch_condition is not None else {}),
        )
        for step, (vt, vd, at, ad) in enumerate(
            zip(v_ts, v_ds, a_ts, a_ds, strict=True)
        ):
            if step:
                model_video, model_action = (
                    model_input(latents_video),
                    model_input(latents_action),
                )
            t_v = vt.reshape(1).to(device=device, dtype=dtype).expand(model_batch)
            t_a = at.reshape(1).to(device=device, dtype=dtype).expand(model_batch)
            v_state = self.backbone.video_dit.prepare_step(
                model_video, t_v, v_conditioning
            )
            a_state = self.action_model.prepare_step(model_action, t_a, a_conditioning)
            vb = MoTBranchBinding("video", self.backbone.video_dit, v_state)
            ab = MoTBranchBinding("action", self.action_model, a_state)
            out = self.mot([vb, ab])
            pred_v = self.backbone.video_dit.mot_finalize(out["video"])
            pred_a = self.action_model.mot_finalize(out["action"])
            del out
            if guided:
                pred_v = self._combine_cfg(pred_v, video_guidance_scale)
                pred_a = self._combine_cfg(pred_a, action_guidance_scale)
            latents_video = self.video_scheduler.step(pred_v, vd, latents_video)
            latents_action = self.action_scheduler.step(pred_a, ad, latents_action)
            if action_condition is not None:
                sigma = (
                    a_ts[step + 1] / self.action_scheduler.time_scale
                    if step + 1 < len(a_ts)
                    else 0.0
                )
                latents_action = torch.where(
                    action_condition["action_mask"],
                    latents_action,
                    initial_action_noise * sigma,
                )
            latents_video[:, :, 0:1] = first_frame_latents
        return (
            (latents_action, latents_video) if return_video_latents else latents_action
        )

    # ------------------------------------------------------------------
    # HWM public interface
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _action_condition(self, examples, device, dtype, *, inference=False):
        if not getattr(self.action_model, "state_as_action_token", False):
            return None
        states, state_masks, action_masks = [], [], []
        for ex in examples:
            state = torch.as_tensor(ex["state"], device=device, dtype=dtype)
            sm = torch.as_tensor(ex["state_dim_mask"], device=device, dtype=torch.bool)
            am = torch.as_tensor(ex["action_dim_mask"], device=device, dtype=torch.bool)
            if (
                state.shape != (1, 20)
                or sm.shape != state.shape
                or am.shape != (self.action_horizon, 20)
            ):
                raise ValueError(
                    "EEF20 requires state[1,20], state_dim_mask[1,20], action_dim_mask[H,20]"
                )
            specified_dim = getattr(self.action_model, "specified_action_dim", 0)
            if specified_dim:
                observed = ex.get("specified_state")
                observed_mask = ex.get("specified_state_dim_mask")
                if (observed is None) != (observed_mask is None):
                    raise ValueError(
                        "Provide specified_state and specified_state_dim_mask together"
                    )
                if observed is None:
                    observed = state.new_zeros((1, specified_dim))
                    observed_mask = sm.new_zeros((1, specified_dim))
                else:
                    observed = torch.as_tensor(observed, device=device, dtype=dtype)
                    observed_mask = torch.as_tensor(
                        observed_mask, device=device, dtype=torch.bool
                    )
                    if (
                        observed.shape != (1, specified_dim)
                        or observed_mask.shape != observed.shape
                    ):
                        raise ValueError(
                            "specified_state and its mask must have shape [1, specified_action_dim]"
                        )
                state = torch.cat((state, observed), dim=-1)
                sm = torch.cat((sm, observed_mask), dim=-1)
                specified_mask = ex.get("specified_action_dim_mask")
                shape = (self.action_horizon, specified_dim)
                specified_mask = (
                    torch.full(shape, inference, device=device, dtype=torch.bool)
                    if specified_mask is None
                    else torch.as_tensor(
                        specified_mask, device=device, dtype=torch.bool
                    )
                )
                if specified_mask.shape != shape:
                    raise ValueError(
                        "specified_action_dim_mask must have shape [action_horizon, specified_action_dim]"
                    )
                am = torch.cat((am, specified_mask), dim=-1)
            if not torch.isfinite(state[sm]).all():
                raise ValueError("Nonfinite valid action-prefix state")
            if "action_is_pad" in ex:
                am = (
                    am
                    & ~torch.as_tensor(
                        ex["action_is_pad"], device=device, dtype=torch.bool
                    )[:, None]
                )
            states.append(torch.where(sm, state, 0))
            state_masks.append(sm)
            action_masks.append(am)
        return dict(
            state=torch.stack(states),
            state_mask=torch.stack(state_masks),
            action_mask=torch.stack(action_masks),
        )
