from __future__ import annotations

import os
from pathlib import Path
from typing import Any


REQUIRED_CONFIG_FILES = ("config.json", "preprocessor_config.json")
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def resolve_hf_model_id(model_id: str, road_model_cfg: dict[str, Any] | None = None) -> str:
    """Prefer a complete local Hugging Face snapshot, fallback to remote id.

    `transformers.from_pretrained("org/model")` may still contact Hugging Face
    for metadata even when files are cached. Passing a snapshot directory avoids
    that network check. If no complete local snapshot exists, return the original
    model id so the normal online download path still works.
    """

    cfg = road_model_cfg or {}
    if not bool(cfg.get("prefer_local_hf_cache", True)):
        return model_id

    raw_model_path = Path(str(model_id)).expanduser()
    if raw_model_path.exists():
        return str(raw_model_path.resolve())

    explicit = cfg.get("hf_local_model_path")
    if explicit:
        explicit_path = Path(str(explicit)).expanduser()
        if explicit_path.exists() and _is_complete_snapshot(explicit_path):
            return str(explicit_path.resolve())

    cache_dir = _hub_cache_dir(cfg)
    snapshot = _find_cached_snapshot(model_id, cache_dir)
    return str(snapshot) if snapshot is not None else model_id


def _hub_cache_dir(cfg: dict[str, Any]) -> Path:
    if cfg.get("hf_cache_dir"):
        return Path(str(cfg["hf_cache_dir"])).expanduser()
    if os.environ.get("HUGGINGFACE_HUB_CACHE"):
        return Path(os.environ["HUGGINGFACE_HUB_CACHE"]).expanduser()
    if os.environ.get("TRANSFORMERS_CACHE"):
        return Path(os.environ["TRANSFORMERS_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _find_cached_snapshot(model_id: str, cache_dir: Path) -> Path | None:
    if "/" not in model_id:
        return None
    repo_cache = cache_dir / f"models--{model_id.replace('/', '--')}"
    snapshots_dir = repo_cache / "snapshots"
    if not snapshots_dir.exists():
        return None

    ref_snapshot = _snapshot_from_ref(repo_cache)
    if ref_snapshot and _is_complete_snapshot(ref_snapshot):
        return ref_snapshot

    candidates = [path for path in snapshots_dir.iterdir() if path.is_dir() and _is_complete_snapshot(path)]
    if not candidates:
        return None
    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0].resolve()


def _snapshot_from_ref(repo_cache: Path) -> Path | None:
    ref_path = repo_cache / "refs" / "main"
    if not ref_path.exists():
        return None
    sha = ref_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not sha:
        return None
    return (repo_cache / "snapshots" / sha).resolve()


def _is_complete_snapshot(path: Path) -> bool:
    if not path.is_dir():
        return False
    has_configs = all((path / name).exists() for name in REQUIRED_CONFIG_FILES)
    has_weights = any((path / name).exists() for name in WEIGHT_FILES)
    return has_configs and has_weights
