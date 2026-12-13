"""Read Qwen4 PLE embedding rows directly from local safetensors."""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_flash_compress.expert_streaming import SafetensorsMap


class _PLEWeights(SafetensorsMap):
    def has_embedding(self, prefix):
        return all(f"{prefix}.{part}" in self._tensor_map for part in ("weight", "scales", "biases"))

    def rows(self, key, indices):
        path, info = self._tensor_map[key]
        dtype = np.uint16 if info.dtype == "BF16" else self._NP_DTYPES[info.dtype]
        data = np.ndarray(
            info.shape,
            dtype=dtype,
            buffer=self._get_mmap(path),
            offset=self._data_offsets[path] + info.data_offset,
        )
        rows = mx.array(data[indices])
        return rows.view(mx.bfloat16) if info.dtype == "BF16" else rows


class _DiskEmbedding(nn.Module):
    def __init__(self, weights, prefix, original):
        super().__init__()
        self._weights = weights
        self._prefix = prefix
        self._group_size = original.group_size
        self._bits = original.bits
        self._mode = original.mode

    def __call__(self, rows):
        indices = np.asarray(rows)
        return mx.dequantize(
            self._weights.rows(f"{self._prefix}.weight", indices),
            scales=self._weights.rows(f"{self._prefix}.scales", indices),
            biases=self._weights.rows(f"{self._prefix}.biases", indices),
            group_size=self._group_size,
            bits=self._bits,
            mode=self._mode,
        )


def offload_qwen4_ple(model, model_path):
    """Install disk-backed tables before evaluating a lazily loaded model."""
    if not type(model).__module__.startswith("mlx_lm.models.qwen4_exp."):
        raise ValueError("Unsupported Qwen4 text model for PLE SSD offload")
    weights = _PLEWeights(sorted(Path(model_path).glob("model*.safetensors")))
    count = 0
    for layer_index, layer in enumerate(model.model.layers):
        ple = getattr(layer, "ple", None)
        if ple is None:
            continue
        embedding = ple.ple_embedding
        tables = []
        for head, table in enumerate(embedding.ngram_embedding):
            prefix = f"model.layers.{layer_index}.ple.ple_embedding.ngram_embedding.{head}"
            if not isinstance(table, nn.QuantizedEmbedding) or table.mode != "affine":
                raise ValueError(f"Unsupported Qwen4 PLE quantization for {prefix}")
            if not weights.has_embedding(prefix):
                raise ValueError(f"Missing Qwen4 PLE tensors for {prefix}")
            tables.append(_DiskEmbedding(weights, prefix, table))
        embedding.ngram_embedding = tables
        count += len(tables)
    if not count:
        raise ValueError("No Qwen4 PLE tables to offload")
    return count
