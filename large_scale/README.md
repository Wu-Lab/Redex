# Large-Scale and GPU-Assisted Redex

This directory contains the memory-optimized and GPU-assisted implementation of Redex for large-scale spatial omics datasets (up to >1 million cells).

## Key Improvements

- **64-gene block-wise feature scoring (`method.py`)**: Processes features in 64-gene blocks and releases spatial weights immediately after scoring, substantially lowering peak RAM while keeping the 6-neighbor spatial graph, percentile thresholds (25th, 50th, 75th), and maximum-score rule unchanged.
- **Unified CPU and GPU scoring (`score_features`)**: Uses CUDA automatically when available (`device="cuda"`), or pass `device="cpu"` to run the exact same 64-gene block pipeline on CPU.
- **Memory-efficient spatial graph (`preprocess.py`, `Redex.py`)**: Uses exact `cKDTree` neighbor search and sparse adjacency representations during spatial domain segmentation.

## Quick Usage

```python
import sys
sys.path.insert(0, "large_scale")

from method import score_features, merge_files_and_compute_max

# Feature scoring on raw counts (uses CUDA if available; pass device="cpu" for CPU)
results = score_features(
    adata_for_scoring,
    min_cells=20,
    block_size=64,
    thresholds=(25, 50, 75),
    k_neighbors=6,
    device=None,  # "cuda" or "cpu"
)
ranked_genes = merge_files_and_compute_max(results)
```

> **Note:** `score_features` normalizes `adata_for_scoring` in place. Pass a separate raw `AnnData` object to `Redex(...)` for downstream spatial domain segmentation.
