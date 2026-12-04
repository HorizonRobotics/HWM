import argparse
import asyncio
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from .policy import Policy
from .codec import CAMERAS, ENCODING, FPS, checked_geometry
from hwm.memory import VisualMemoryBuffer, VisualMemoryConfig

RPC_CAMERAS = {
    "main": "cam_high",
    "left_wrist": "cam_left_wrist",
    "right_wrist": "cam_right_wrist",
}
STATE_PARTS = ("left_arm", "left_gripper", "right_arm", "right_gripper")


class Mind2ActPolicy:
    """One rollout per endpoint, observing once per 30 executed control steps."""

    def __init__(self, connection, metadata, camera_from_base, identity):
        self.connection, self.metadata = connection, metadata
        self.camera_from_base = checked_geometry(camera_from_base)
        self.identity = identity
        self.memory = VisualMemoryBuffer(
            VisualMemoryConfig.from_mapping(metadata["visual_memory"])
        )
        self.horizon = 30
        if (
            metadata.get("action_format") != ENCODING
            or metadata.get("camera_roles") != list(CAMERAS)
            or "mind2act" not in metadata.get("available_unnorm_keys", ())
            or int(metadata["action_chunk_size"]) < self.horizon
            or not self.memory.config.enabled
            or self.memory.config.source_fps != FPS
            or self.memory.config.history_fps != 1
        ):
            raise ValueError(
                "Mind2Act needs the native joint14 serving codec and 1 Hz history on the 30 Hz clock"
            )
        self.reset()

    def get_metadata(self):
        return {
            **self.identity,
            "ready": True,
            "action_space": "joint14",
            "arm_units": "rad",
            "gripper_range": [0, 1],
            "control_hz": FPS,
            "raw_state_dim": 14,
            "raw_action_dim": 14,
            "output_row_shift": 0,
            "cache_owner": "environment_client",
        }

    def reset(self):
        self.memory.clear()
        self.step = 0
        self.current = None

    def update_obs(self, obs):
        if self.current is not None:
            raise RuntimeError("Consume the pending observation before updating it")
        if obs["frequency"] != FPS:
            raise ValueError("Mind2Act requires 30 Hz observations")
        parts = [np.asarray(obs["state"][key], np.float32) for key in STATE_PARTS]
        if any(x.shape != (dim,) for x, dim in zip(parts, (6, 1, 6, 1), strict=True)):
            raise ValueError("Mind2Act expects left6/open1/right6/open1 state")
        cameras = {}
        for role, key in RPC_CAMERAS.items():
            frame = np.asarray(obs["images"][key])
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[0] != 3:
                raise ValueError(f"Expected RGB CHW for {key}")
            cameras[role] = dict(
                image=np.ascontiguousarray(frame.transpose(1, 2, 0)), color_space="rgb"
            )
        if not isinstance(obs["task"], str) or not obs["task"].strip():
            raise ValueError("Mind2Act requires a nonempty instruction")
        self.current = dict(
            camera_observations=cameras,
            state=np.concatenate(parts),
            lang=obs["task"],
            camera_from_base=self.camera_from_base,
            frame_indices=[
                self.step + offset for offset in self.metadata["video_frame_offsets"]
            ],
            source_fps=FPS,
            **self.memory.sample(self.step),
        )

    def get_action(self):
        if self.current is None:
            raise RuntimeError("Call update_obs before get_action")
        start = time.perf_counter()
        actions = self.connection.action(self.current)[: self.horizon]
        if actions.shape != (self.horizon, 14) or not np.isfinite(actions).all():
            raise ValueError("HWM must return finite native [30,14] actions")
        duration = time.perf_counter() - start
        self.memory.add(self.step, self.current["camera_observations"]["main"]["image"])
        self.step += self.horizon
        self.current = None
        return dict(actions=actions, need_obs=True, model_wall_s=duration)


def sha256_paths(paths) -> str:
    digest = hashlib.sha256()
    for path in paths:
        item_digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                item_digest.update(block)
        if len(paths) == 1:
            return item_digest.hexdigest()
        digest.update(item_digest.digest())
    return digest.hexdigest()


def main():
    from mind2act_eval.adapters.xpolicylab.pin import PROTOCOL_VERSION, load_xpolicy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-transform", type=Path, required=True)
    parser.add_argument("--xpolicylab-source", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--e2e-config", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19000)
    parser.add_argument("--url")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_commit):
        raise ValueError("--source-commit must be a full Git SHA")
    root = Path("model")
    connection = Policy(root)
    cfg = connection.config
    metadata = dict(
        action_format=ENCODING,
        camera_roles=list(CAMERAS),
        available_unnorm_keys=["mind2act"],
        action_chunk_size=cfg.action_horizon,
        visual_memory=cfg.history,
        video_frame_offsets=list(
            range(0, cfg.video_frames * cfg.video_stride, cfg.video_stride)
        ),
    )
    identity = dict(
        model="HWM",
        source_commit=args.source_commit,
        protocol_version=PROTOCOL_VERSION,
        checkpoint_sha256=sha256_paths([connection.checkpoint]),
        stats_sha256=sha256_paths([root / "normalization.yaml"]),
        config_sha256=sha256_paths(
            [
                root / "inference.yaml",
                args.eval_transform,
                root / "assets/x5-link6.json",
            ]
        ),
        action_horizon=30,
    )
    policy = Mind2ActPolicy(
        connection, metadata, json.loads(args.eval_transform.read_text()), identity
    )
    _, server, server_config = load_xpolicy(args.xpolicylab_source)
    service = server(model=policy, config=server_config(host=args.host, port=args.port))

    async def run():
        await service.start()
        args.e2e_config.parent.mkdir(parents=True, exist_ok=True)
        args.e2e_config.write_text(
            json.dumps(
                dict(
                    transport="xpolicy-rpc",
                    url=args.url or f"ws://{args.host}:{args.port}",
                    expected_identity=identity,
                    source_root=str(args.xpolicylab_source.resolve()),
                ),
                indent=2,
            )
            + "\n"
        )
        try:
            await service.serve_forever()
        finally:
            await service.stop()

    asyncio.run(run())


if __name__ == "__main__":
    main()
