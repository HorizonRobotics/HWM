# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path


# HWM stores left before right. The simulator sends the right arm first.
ARM_CHANNELS = (
    (slice(0, 10), slice(20, 36)),
    (slice(10, 20), slice(36, 52)),
)


def palms():
    from hwm.utils.robotics.palm import Palm

    root = Path(__file__).parent / "assets"
    specs = (("left", ("rf", "mf", "ff", "th")), ("right", ("ff", "mf", "rf", "th")))
    for side, fingers in specs:
        names = [f"{finger}j{i}_{side}" for finger in fingers for i in range(4)]
        links = [f"{key}_{side}" for key in ("attachment_site", "ff_base", "mf_base", "rf_base",
                                            "rf_base", "th_pad", "ff_pad")]
        yield Palm(root / f"allegro_{side}.urdf", names, links, side)


def configure_processor(processor):
    processor["robot_profiles"] = {
        "right": {"channels": [[s.start, s.stop] for s in ARM_CHANNELS[1]]},
        "both": {"channels": [[0, processor["interface"]["state"]["size"]]]},
    }
