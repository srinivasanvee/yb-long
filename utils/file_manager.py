import json
import os
import re
from datetime import datetime


def sanitize_filename(title: str) -> str:
    clean = re.sub(r"[^\w\s-]", "", title.lower())
    clean = re.sub(r"[-\s]+", "_", clean)
    return clean[:50]


def create_run_directory(base_dir: str, title: str) -> dict[str, str]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = sanitize_filename(title)
    run_dir = os.path.join(base_dir, f"{timestamp}_{slug}")
    os.makedirs(run_dir, exist_ok=True)

    return {
        "run_dir": run_dir,
        "audio": os.path.join(run_dir, "narration.wav"),
        "image": os.path.join(run_dir, "background.png"),
        "video": os.path.join(run_dir, f"{slug}.mp4"),
        "metadata": os.path.join(run_dir, "metadata.json"),
    }


def save_metadata(paths: dict[str, str], data: dict) -> None:
    with open(paths["metadata"], "w") as f:
        json.dump(data, f, indent=2)
