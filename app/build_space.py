"""Collect everything a Hugging Face Space needs in one folder. Nothing is uploaded."""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(checkpoint: str, output: str) -> Path:
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("app.py", "requirements.txt", "README.md"):
        shutil.copy(ROOT / "app" / name, out / name)
    for source in (ROOT / "configs" / "default.yaml", ROOT / "LICENSE"):
        shutil.copy(source, out / source.name)
    shutil.copy(ROOT / "THIRD_PARTY_NOTICES.md", out)
    ignore = shutil.ignore_patterns("__pycache__", "robot")
    shutil.copytree(ROOT / "src" / "jetbot_nav", out / "jetbot_nav", ignore=ignore)
    shutil.copy(checkpoint, out / "model.pth")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="best_model.pth of MobileNetV3-Small")
    parser.add_argument("--output", default="runs/space", help="a new folder")
    args = parser.parse_args()
    print(f"ready to check and upload yourself: {build(args.checkpoint, args.output)}")
