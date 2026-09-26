from __future__ import annotations

import importlib.util
from pathlib import Path

IGNORED_NAMES = {
    "README.md",
    "download_modelscope.log",
    "download_modelscope.pid",
    "download_modelscope.py",
    "download_modelscope_cli.sh",
    "__pycache__",
}

MODEL_MARKERS = {
    "config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
}


def model_dir(models_root: str | Path, model_name: str) -> Path:
    return Path(models_root) / model_name


def looks_like_model_dir(path: Path) -> bool:
    if not path.is_dir() or path.name.startswith(".") or path.name in IGNORED_NAMES:
        return False
    if (path / "model.py").exists():
        return True
    return any((path / marker).exists() for marker in MODEL_MARKERS)


def list_models(models_root: str | Path) -> dict[str, list[str]]:
    root = Path(models_root)
    if not root.exists():
        return {"models": []}
    return {"models": [p.name for p in sorted(root.iterdir()) if looks_like_model_dir(p)]}


def load_model_module(models_root: str | Path, model_name: str):
    path = model_dir(models_root, model_name) / "model.py"
    if not path.exists():
        raise FileNotFoundError(f"Missing adapter model.py for {model_name}: {path}")
    module_name = f"medts_external_{model_name}".replace("-", "_").replace(".", "_")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load model module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
