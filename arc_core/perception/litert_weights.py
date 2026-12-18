"""Gemma 4 E4B LiteRT weights: opt-in download and a manual-download hint.

The weights are about 4 GB, so nothing is downloaded unless ARC_AUTO_DOWNLOAD
is set to 1 / true / yes. Without it, callers get a message with the manual
download command and fall back to another backend.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

REPO_ID = "litert-community/gemma-4-E4B-it-litert-lm"
FILENAME = "gemma-4-E4B-it.litertlm"
DOWNLOAD_URL = f"https://huggingface.co/{REPO_ID}/resolve/main/{FILENAME}"


def auto_download_enabled() -> bool:
    return os.environ.get("ARC_AUTO_DOWNLOAD", "").strip().lower() in ("1", "true", "yes")


def missing_model_message(model_path: str) -> str:
    local_dir = os.path.dirname(model_path) or "."
    return (
        f"LiteRT model not found at {model_path}. Automatic download is off.\n"
        f"Download it (about 4 GB) with one of:\n"
        f"  hf download {REPO_ID} {FILENAME} --local-dir {local_dir}\n"
        f"  curl -L -o {model_path} {DOWNLOAD_URL}\n"
        f"or set ARC_AUTO_DOWNLOAD=1 to download it automatically, "
        f"or set LITERT_MODEL_PATH to an existing file."
    )


def download(model_path: str) -> bool:
    """Download the weights into the folder of model_path. Returns True if the file exists afterwards."""
    from huggingface_hub import hf_hub_download

    local_dir = os.path.dirname(model_path) or "."
    os.makedirs(local_dir, exist_ok=True)
    logger.info("Downloading %s/%s into %s (about 4 GB)", REPO_ID, FILENAME, local_dir)
    hf_hub_download(repo_id=REPO_ID, filename=FILENAME, local_dir=local_dir)
    return os.path.isfile(model_path)
