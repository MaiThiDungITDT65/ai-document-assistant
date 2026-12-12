"""Khởi tạo một lần và kiểm tra mô hình embedding đa ngôn ngữ vào bộ nhớ đệm cục bộ."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Disable Xet transport by default on Windows to prevent HuggingFace Hub download stalls.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np  # noqa: E402

from src.config import load_config  # noqa: E402
from src.embeddings import EmbeddingService  # noqa: E402


def main() -> int:
    """Download the embedding model if missing and verify CPU vector inference."""
    config = load_config()
    print(f"Đang kiểm tra mô hình embedding: {config.embeddings.model_name}")
    service = EmbeddingService.from_config(
        config.embeddings,
        local_files_only=False,
    )

    vector = service.embed_query("Kiểm tra mô hình embedding đa ngôn ngữ")
    if vector.shape != (service.dimension,) or vector.dtype != np.float32:
        raise RuntimeError(
            f"Vector kiểm tra không hợp lệ: shape={vector.shape}, dtype={vector.dtype}"
        )

    cache_source = (
        "đã có sẵn trong cache cục bộ (không cần tải lại)"
        if service.loaded_from_local_cache
        else "đã tải mới về cache HuggingFace cục bộ"
    )
    print(f"Trạng thái cache: {cache_source}")
    print(
        f"Xác minh thành công: thiết bị={service.device}, "
        f"chiều vector={service.dimension}, max_seq_length={service.max_seq_length}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
