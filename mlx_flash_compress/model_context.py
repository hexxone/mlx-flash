"""Publish the selected checkpoint's token limits for the local OpenCode launcher."""

import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from huggingface_hub import hf_hub_download, try_to_load_from_cache

from mlx_flash_compress.openai_compat import DEFAULT_MAX_OUTPUT_TOKENS

DEFAULT_CONTEXT = 8192

# Final-answer budgets documented in the Qwen model cards. Converted
# checkpoints do not necessarily record these in generation_config.json.
QWEN_OUTPUT_LIMITS = {"qwen4_moe": 131_072, "qwen3": 32_768}


def _read_model_metadata(model: str, filename: str) -> dict:
    model_path = Path(model).expanduser()
    config_path = model_path / filename
    try:
        if not model_path.is_dir():
            cached = try_to_load_from_cache(model, filename)
            config_path = Path(cached) if isinstance(cached, str) else Path(
                hf_hub_download(model, filename, etag_timeout=4)
            )
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return config if isinstance(config, dict) else {}


def _first_limit(sections, keys) -> int | None:
    for section in sections:
        if isinstance(section, dict):
            for key in keys:
                value = section.get(key)
                if type(value) is int and value > 0:
                    return value
    return None


def _publish_number(target: Path, limit: int) -> None:
    document = f"{limit}\n"
    if target.is_file() and target.read_text(encoding="utf-8") == document:
        return

    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as pending:
        pending.write(document)
    temp_path = Path(pending.name)
    try:
        temp_path.replace(target)
    finally:
        temp_path.unlink(missing_ok=True)


def resolve_limits(model: str, max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS) -> tuple[int, int]:
    config = _read_model_metadata(model, "config.json")
    sections = (config.get("text_config"), config)
    context = _first_limit(sections, ("max_position_embeddings", "max_sequence_length", "max_seq_len", "n_positions"))
    if context is None:
        print(
            f"MLX Flash: No context limit found in the metadata for {model}. "
            f"Using {DEFAULT_CONTEXT} tokens.",
            file=sys.stderr,
        )
        context = DEFAULT_CONTEXT

    output_keys = ("max_output_tokens", "max_completion_tokens")
    output = _first_limit(sections, output_keys)
    if output is None:
        generation = _read_model_metadata(model, "generation_config.json")
        output = _first_limit((generation,), (*output_keys, "max_new_tokens"))
    if output is None:
        output = QWEN_OUTPUT_LIMITS.get(config.get("model_type"), max_output_tokens)
    return context, min(output, max(1, context - 1), max_output_tokens)


def publish_limits(context: int, output: int, context_file: Path | None, output_file: Path | None) -> None:
    if output_file is not None:
        _publish_number(output_file, output)
    if context_file is not None:
        _publish_number(context_file, context)


if __name__ == "__main__":
    output_file = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    context, output = resolve_limits(sys.argv[1])
    publish_limits(context, output, Path(sys.argv[2]), output_file)
    print(context if output_file is None else f"context={context} output={output}")
