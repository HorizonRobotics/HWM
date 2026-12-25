import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

from ..config import model_files

REPO = "HorizonRobotics/HWM-0-Robocasa365"
REVISION = "f2cb60e91d777e7f11a0cccaebb388528420a791"
PACKAGE = Path(__file__).resolve().parents[1]
DEFAULT = PACKAGE.parent / "assets/weights"


def matches(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == digest


def prepare_weights(checkpoint=DEFAULT):
    checkpoint = Path(checkpoint).resolve()
    if checkpoint != DEFAULT.resolve():
        weight_file, vlm, vae = model_files(checkpoint)
        for path in (weight_file, vlm / "config.json", vae / "config.json"):
            if not path.is_file():
                raise FileNotFoundError(f"Missing configured file: {path}")
        return

    manifest = (PACKAGE / "config/weights.sha256").read_text(encoding="utf-8")
    files = {name: digest for digest, name in (line.split() for line in manifest.splitlines())}
    files["SHA256SUMS"] = hashlib.sha256(manifest.encode()).hexdigest()
    print("Checking model weights (SHA-256)...", flush=True)
    for name, digest in files.items():
        path = checkpoint / name
        if matches(path, digest):
            continue
        print(f"Downloading {name} from {REPO}", flush=True)
        hf_hub_download(REPO, name, revision=REVISION, local_dir=checkpoint,
                        force_download=path.is_file())
        if not matches(path, digest):
            raise ValueError(f"SHA-256 mismatch after downloading {name}")


if __name__ == "__main__":
    prepare_weights()
