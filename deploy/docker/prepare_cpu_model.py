"""Populate the Docker volume for the Qwen3 CPU demo."""

import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError


MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


def missing_files(snapshot: Path) -> list[str]:
    return [name for name in MODEL_FILES if not (snapshot / name).is_file()]


def main(model: str) -> None:
    try:
        cached = Path(snapshot_download(model, allow_patterns=MODEL_FILES, local_files_only=True))
    except LocalEntryNotFoundError:
        cached = None

    if cached is not None and not missing_files(cached):
        print(f"Using cached weights for {model}.")
        return

    print(f"Preparing weights for {model} from Hugging Face (about 1.5 GB on an empty cache).", flush=True)
    snapshot = Path(snapshot_download(model, allow_patterns=MODEL_FILES))
    missing = missing_files(snapshot)
    if missing:
        raise SystemExit(f"Model cache is incomplete: {', '.join(missing)}")
    print(f"Model cache is ready for {model}.")


if __name__ == "__main__":
    main(sys.argv[1])
