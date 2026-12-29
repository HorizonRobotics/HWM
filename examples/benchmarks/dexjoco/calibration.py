# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

_RAND_OBJ_TASK_CAMERAS = {
    "bimanual_assembly": "ego",
    "bimanual_hanoi": "ego",
    "bimanual_microwave_cook": "ego",
    "bimanual_photograph": "ego",
    "bimanual_unlock_ipad": "ego",
    "click_mouse": "ego_right",
    "fold_glasses": "front",
    "hammer_nail": "front",
    "pick_bucket": "front",
    "pinch_tongs": "front",
    "water_plant": "front",
}
_RAND_OBJ_CAMERA_FROM_WORLD = {
    "ego": (
        (0.0, -1.0000000000000002, 0.0, 0.0),
        (-0.7071067023748911, 0.0, -0.7071068599981956, 0.6363963789086718),
        (0.7071068599981956, 0.0, -0.7071067023748911, 2.474873663222415),
        (0.0, 0.0, 0.0, 1.0),
    ),
    "ego_right": (
        (0.707106781186202, -0.7071067811862018, -9.88747579061533e-7, 0.14142333373239863),
        (-0.5000004943737896, -0.49999950562621054, -0.7071067811862018, 0.5142134634976456),
        (0.4999995056262104, 0.5000004943737896, -0.707106781186202, 2.314213463497646),
        (0.0, 0.0, 0.0, 1.0),
    ),
    "front": (
        (0.0, 1.0, 0.0, 0.0),
        (0.42261823986844965, 0.0, -0.9063077972358473, 0.9006887637483711),
        (-0.9063077972358473, 0.0, -0.42261823986844965, 1.854389320196121),
        (0.0, 0.0, 0.0, 1.0),
    ),
}
