"""Publish the selected checkpoint's text context for the local OpenCode launcher."""

import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from huggingface_hub import hf_hub_download, try_to_load_from_cache


def model_context(model: str) -> int | None:
    model_path = Path(model).expanduser()
    config_path = model_path / "config.json"
    try:
        if not model_path.is_dir():
            cached = try_to_load_from_cache(model, "config.json")
            config_path = Path(cached) if isinstance(cached, str) else Path(
                hf_hub_download(model, "config.json", etag_timeout=4)
            )
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

    if not isinstance(config, dict):
        return None
    for section in (config.get("text_config"), config):
        if isinstance(section, dict):
            for key in ("max_position_embeddings", "max_sequence_length", "max_seq_len", "n_positions"):
                value = section.get(key)
                if type(value) is int and value > 0:
                    return value
    return None


def publish_context(model: str, target: Path) -> int:
    context = model_context(model)
    if context is None:
        print(f"MLX Flash: kein Kontextlimit in den Modellmetadaten für {model}; OpenCode nutzt 8192.", file=sys.stderr)
        context = 8192
    document = f"{context}\n"
    if target.is_file() and target.read_text(encoding="utf-8") == document:
        return context

    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as pending:
        pending.write(document)
    temp_path = Path(pending.name)
    try:
        temp_path.replace(target)
    finally:
        temp_path.unlink(missing_ok=True)
    return context


if __name__ == "__main__":
    print(publish_context(sys.argv[1], Path(sys.argv[2])))
