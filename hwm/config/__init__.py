from importlib.resources import files
import json
from pathlib import Path


def load_config(name):
    return json.loads(files(__package__).joinpath(name).read_text(encoding="utf-8"))


def model_files(checkpoint):
    checkpoint = Path(checkpoint)
    if not checkpoint.is_dir():
        raise NotADirectoryError(f"Expected a RoboCasa365 model directory: {checkpoint}")
    return (checkpoint / "transformer/diffusion_pytorch_model.safetensors",
            checkpoint / "text_encoder", checkpoint / "vae")
