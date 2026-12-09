from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any
import functools
import os
import tempfile
import xml.etree.ElementTree as ET
import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation

VIDEO_KEY_ORDER = ("video.robot0_agentview_left", "video.robot0_eye_in_hand", "video.robot0_agentview_right")


class CausalH264ObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.streams = {}

    def reset(self, **kwargs):
        self.streams.clear()
        return super().reset(**kwargs)

    def observation(self, observation):
        import av

        output = observation.copy()
        for key in VIDEO_KEY_ORDER:
            rgb = np.asarray(observation[key])
            if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
                raise ValueError(f"{key} must be an HWC uint8 RGB frame")
            if key not in self.streams:
                encoder = av.CodecContext.create("libx264", "w")
                encoder.height, encoder.width = rgb.shape[:2]
                encoder.time_base = Fraction(1, 20)
                encoder.framerate = Fraction(20, 1)
                encoder.pix_fmt = "yuv420p"
                encoder.thread_count = 1
                encoder.options = {"crf": "23", "tune": "zerolatency",
                                   "x264-params": "bframes=0:rc-lookahead=0:sync-lookahead=0"}
                decoder = av.CodecContext.create("h264", "r")
                decoder.thread_count = 1
                self.streams[key] = (encoder, decoder)
            encoder, decoder = self.streams[key]
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
            decoded = [f for packet in encoder.encode(frame) for f in decoder.decode(packet)]
            if len(decoded) != 1:
                raise RuntimeError(f"{key}: expected one decoded H.264 frame per control step")
            output[key] = decoded[0].to_ndarray(format="rgb24")
        return output


def install_writable_mjcf_patch() -> None:
    from robocasa.models.objects.objects import MJCFObject

    original_init = MJCFObject.__init__
    if getattr(original_init, "_hwm0_writable_mjcf_patch", False):
        return

    @functools.wraps(original_init)
    def writable_init(self: Any, *args: Any, **kwargs: Any) -> None:
        if "mjcf_path" in kwargs:
            source_path = Path(kwargs["mjcf_path"]).absolute()
            positional_index = None
        elif len(args) >= 2:
            source_path = Path(args[1]).absolute()
            positional_index = 1
        else:
            return original_init(self, *args, **kwargs)

        with tempfile.TemporaryDirectory(prefix="hwm_robocasa365_") as temp_dir:
            portable_path = Path(temp_dir) / source_path.name
            tree = ET.parse(source_path)
            for element in tree.iter():
                file_path = element.get("file")
                if file_path and not os.path.isabs(file_path):
                    element.set("file", str((source_path.parent / file_path).resolve()))
            tree.write(portable_path, encoding="utf-8")

            if positional_index is None:
                patched_kwargs = dict(kwargs)
                patched_kwargs["mjcf_path"] = str(portable_path)
                original_init(self, *args, **patched_kwargs)
            else:
                patched_args = list(args)
                patched_args[positional_index] = str(portable_path)
                original_init(self, *patched_args, **kwargs)
            self.mjcf_path = str(source_path)

    writable_init._hwm0_writable_mjcf_patch = True
    MJCFObject.__init__ = writable_init

def pose(position, rotation):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = position
    return matrix


def camera_to_world(sim, name):
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix

    return get_camera_extrinsic_matrix(sim, name)


@dataclass
class PandaToolFrames:
    body_to_site: np.ndarray
    observed_to_tool: np.ndarray
    site_to_tool: np.ndarray

    @classmethod
    def from_sim(cls, sim, robot):
        gripper = robot.gripper
        hand = robot.robot_model.eef_name
        if isinstance(gripper, dict):
            gripper, hand = gripper["right"], hand["right"]
        site = gripper.important_sites["grip_site"]
        model, data = sim.model, sim.data
        housing_xyz = np.asarray(data.get_body_xpos(gripper.root_body))
        tcp_xyz = np.asarray(data.get_site_xpos(site))
        hand_rot = data.get_body_xmat(hand).reshape(3, 3)
        site_rot = data.get_site_xmat(site).reshape(3, 3)
        joint = model.joint_name2id(gripper.joints[0])
        if model.jnt_type[joint] != 2:
            raise ValueError("Panda EEF20 needs a prismatic first finger joint")
        x = data.body_xmat[model.jnt_bodyid[joint]].reshape(3, 3) @ model.jnt_axis[joint]
        z = tcp_xyz - housing_xyz
        if np.linalg.norm(z) < 1e-6:
            raise ValueError("Panda EEF20 housing and grip site coincide")
        z = z / np.linalg.norm(z)
        y = np.cross(z, x)
        if np.linalg.norm(y) < 1e-6:
            raise ValueError("Panda EEF20 jaw axis and approach are collinear")
        y /= np.linalg.norm(y)
        aligned = pose(housing_xyz, np.column_stack((np.cross(y, z), y, z)))
        return cls(hand_rot.T @ site_rot,
                   np.linalg.solve(pose(tcp_xyz, hand_rot), aligned),
                   np.linalg.solve(pose(tcp_xyz, site_rot), aligned))


def encode_state(camera, native, tool, openness):
    target = np.linalg.solve(camera, native @ tool)
    state = np.zeros((1, 20), dtype=np.float32)
    state[0, 10:13] = target[:3, 3]
    state[0, 13:19] = target[:3, :2].T.reshape(6)
    state[0, 19] = np.clip(openness, 0, 1)
    return state

def observation_poses(observation):
    base = pose(
        observation["state.base_position"], Rotation.from_quat(observation["state.base_rotation"]).as_matrix(),
    )
    eef = pose(
        observation["state.end_effector_position_relative"],
        Rotation.from_quat(observation["state.end_effector_rotation_relative"]).as_matrix(),
    )
    return base, eef
