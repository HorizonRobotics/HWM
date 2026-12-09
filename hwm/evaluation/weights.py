import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "HorizonRobotics/HWM-0-Robocasa365"
REVISION = "1bc20c2aa2db7be83487c013f168378f20278282"
PACKAGE = Path(__file__).resolve().parents[1]
DEFAULT = PACKAGE.parent / "assets/weights"
POLICY = "final_ema.pt"


def matches(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == digest


def prepare_weights(checkpoint, assets):
    checkpoint, assets = Path(checkpoint).resolve(), Path(assets).resolve()
    policy_default = checkpoint == (DEFAULT / POLICY).resolve()
    assets_default = assets == DEFAULT.resolve()
    custom = ([] if policy_default else [checkpoint]) + (
        [] if assets_default else [assets / "frozen_vlm/config.json", assets / "vae/config.json"])
    for path in custom:
        if not path.is_file():
            raise FileNotFoundError(f"Missing configured file: {path}")
    if not (policy_default or assets_default):
        return

    manifest = (PACKAGE / "config/weights.sha256").read_text(encoding="utf-8")
    files = {name: digest for digest, name in
             (line.split() for line in manifest.splitlines())
             if (policy_default if name == POLICY else assets_default)}
    if policy_default and assets_default:
        files["SHA256SUMS"] = hashlib.sha256(manifest.encode()).hexdigest()
    print("Checking model weights (SHA-256)...", flush=True)
    for name, digest in files.items():
        path = DEFAULT / name
        if matches(path, digest):
            continue
        print(f"Downloading {name} from {REPO}", flush=True)
        hf_hub_download(REPO, name, revision=REVISION, local_dir=DEFAULT,
                        force_download=path.is_file())
        if not matches(path, digest):
            raise ValueError(f"SHA-256 mismatch after downloading {name}")



if __name__ == "__main__":
    prepare_weights(DEFAULT / POLICY, DEFAULT)
