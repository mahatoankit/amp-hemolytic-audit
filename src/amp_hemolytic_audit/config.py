"""Central configuration loader and hardware-safe runtime settings.

All experiment hyperparameters, split seeds, and filtering rules are loaded from
``configs/{data,models,eval}.yaml`` as the single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIGS_DIR = ROOT_DIR / "configs"
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DATA_SPLITS_DIR = ROOT_DIR / "data" / "splits"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"

HEMOPI2_RAW_BASE_URL = "https://raw.githubusercontent.com/raghavagps/hemopi2/main/Dataset"
DATASET_FILES = {
    "cross_val": "cross_val_dataset.csv",
    "independent": "independent_dataset.csv",
}
QMAP_HF_DATASET = "anthol42/qmap_benchmark_2025"


@lru_cache(maxsize=4)
def load_yaml_config(name: str) -> dict[str, Any]:
    """Load a YAML configuration manifest from ``configs/<name>.yaml``."""
    filename = name if name.endswith(".yaml") else f"{name}.yaml"
    cfg_path = CONFIGS_DIR / filename
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_all_configs() -> dict[str, dict[str, Any]]:
    """Return ``data``, ``models``, and ``eval`` configuration dictionaries."""
    return {
        "data": load_yaml_config("data"),
        "models": load_yaml_config("models"),
        "eval": load_yaml_config("eval"),
    }


_DATA_CFG = load_yaml_config("data")
SEED: int = int(_DATA_CFG["seed"])
SPLIT_SEEDS: tuple[int, ...] = tuple(int(s) for s in _DATA_CFG["split_seeds"])
MIN_SEQ_LEN: int = int(_DATA_CFG["filtering"]["min_length"])
MAX_SEQ_LEN: int = int(_DATA_CFG["filtering"]["max_length"])
HC50_THRESHOLD_UM: float = float(_DATA_CFG["thresholds"]["binary_hc50_standard_uM"])
HC50_ACUTE_THRESHOLD_UM: float = float(_DATA_CFG["thresholds"]["binary_hc50_acute_uM"])
IDENTITY_THRESHOLDS: tuple[float, ...] = tuple(
    float(t) for t in _DATA_CFG["homology_splits"]["identity_thresholds"]
)


@dataclass(frozen=True)
class RuntimeConfig:
    """Hardware-aware PyTorch execution configuration."""

    device: str
    vram_gb: float
    seq_batch_size: int
    esm_batch_size: int
    ig_batch_size: int
    use_amp: bool


def _is_cuda_usable() -> bool:
    """Verify CUDA is available AND the GPU architecture has compiled kernels."""
    if not torch.cuda.is_available():
        return False
    try:
        # Catch unsupported compute capabilities (e.g. MX350 sm_61 on cu132 builds)
        x = torch.zeros(2, device="cuda")
        _ = (x + 1.0).item() if x.numel() == 1 else float((x + 1.0).sum().item())
        return True
    except RuntimeError:
        return False


def get_runtime_config(preferred_device: str | None = None) -> RuntimeConfig:
    """Resolve compute device with automatic CPU fallback on unsupported GPUs."""
    pref = (preferred_device or load_yaml_config("models").get("device", "auto")).lower()
    if pref == "cpu" or not _is_cuda_usable():
        return RuntimeConfig(
            device="cpu",
            vram_gb=0.0,
            seq_batch_size=32,
            esm_batch_size=16,
            ig_batch_size=8,
            use_amp=False,
        )

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    low_vram = vram_gb <= 4.0
    return RuntimeConfig(
        device="cuda",
        vram_gb=round(vram_gb, 2),
        seq_batch_size=32 if low_vram else 64,
        esm_batch_size=16 if low_vram else 64,
        ig_batch_size=4 if low_vram else 32,
        use_amp=True,
    )
