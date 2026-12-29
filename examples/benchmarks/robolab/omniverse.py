# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Omniverse scene files and local resource aliases used by RoboLab."""

OMNIVERSE_BUCKET = "omniverse-content-production.s3-us-west-2.amazonaws.com"
OMNIVERSE_CACHE = ".hwm-omniverse"
OMNIVERSE_FILES = (
    "Assets/DigitalTwin/Materials/Base/Plastics/Plastic_B.mdl",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Black_A_Albedo.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Black_A_ORM.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Blue_A_Albedo.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Blue_A_ORM.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Brown_A_Albedo.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Brown_A_ORM.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Glossy_Black_A_Albedo.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Glossy_Black_A_ORM.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Gray_A_Albedo.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Gray_A_ORM.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Green_A_Albedo.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Green_A_ORM.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Normal_1k.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_ORM_1k.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Orange_A_Albedo.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Orange_A_ORM.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Red_A_Albedo.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Red_A_ORM.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Rough_Black_A_Albedo.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Rough_Black_A_Normal.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Rough_Black_A_ORM.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Violet_A_Albedo.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Violet_A_ORM.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_White_A_Albedo.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_White_A_ORM.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Yellow_A_Albedo.png",
    "Assets/DigitalTwin/Materials/Base/Plastics/Textures/T_Plastic_Yellow_A_ORM.png",
    "Assets/Isaac/4.5/Isaac/Props/KLT_Bin/Materials/Textures/FOF_Map_Labels_D.png",
    "Assets/Isaac/4.5/Isaac/Props/KLT_Bin/Materials/Textures/FOF_Map_Magenta_Box_D.png",
    "Assets/Isaac/4.5/Isaac/Props/KLT_Bin/Materials/Textures/FOF_Mesh_Labels_D.png",
    "Assets/Isaac/4.5/Isaac/Props/KLT_Bin/small_KLT_visual.usd",
    "Assets/Isaac/4.5/Isaac/Props/KLT_Bin/small_KLT_visual_collision.usd",
    "Assets/Isaac/4.5/Isaac/Props/YCB/Axis_Aligned/Materials/Textures/011_banana_COLOR.png",
    "Assets/Isaac/4.5/Isaac/Props/YCB/Axis_Aligned/Materials/Textures/024_bowl_COLOR.png",
    "Materials/2023_1/Base/Plastics/Rubber_Textured.mdl",
    "Materials/2023_1/Base/Plastics/Rubber_Textured/Rubber_Textured_BaseColor.png",
    "Materials/2023_1/Base/Plastics/Rubber_Textured/Rubber_Textured_Normal.png",
    "Materials/2023_1/Base/Plastics/Rubber_Textured/Rubber_Textured_ORM.png",
)


def configure_assets(root):
    import omni.client

    cache = root / OMNIVERSE_CACHE
    materials = root / "assets/materials"
    dotted = OMNIVERSE_BUCKET.replace("s3-", "s3.")
    for host in (OMNIVERSE_BUCKET, dotted):
        omni.client.set_alias(f"http://{host}/Materials/", f"{materials}/")
    omni.client.set_alias(f"https://{OMNIVERSE_BUCKET}/Assets/", f"{cache}/Assets/")
    base = "Materials/2023_1"
    for prefix in ("vMaterials_2/", "Base/Plastics/Plastic"):
        omni.client.set_alias(f"https://{dotted}/{base}/{prefix}", f"{materials}/2023_1/{prefix}")
    rubber = f"{base}/Base/Plastics/Rubber_Textured"
    omni.client.set_alias(f"https://{dotted}/{rubber}", f"{cache}/{rubber}")


if __name__ == "__main__":
    for name in OMNIVERSE_FILES:
        print(f"https://{OMNIVERSE_BUCKET}/{name}")
