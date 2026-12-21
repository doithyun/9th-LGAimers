from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent / "model")
    return parser.parse_args()


def short(value, limit=12):
    if isinstance(value, dict):
        keys = list(value)
        return {"type": "dict", "keys": keys[:limit], "key_count": len(keys)}
    if isinstance(value, (list, tuple)):
        return {"type": type(value).__name__, "length": len(value)}
    return {"type": type(value).__name__}


def inspect_python(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    functions = [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    classes = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
    return {"functions": functions, "classes": classes}


def inspect_one(path):
    suffix = path.suffix.lower()
    if suffix == ".json":
        return short(json.loads(path.read_text(encoding="utf-8")))
    if suffix == ".py":
        return inspect_python(path)
    if suffix == ".npz":
        import numpy as np

        with np.load(path, allow_pickle=False) as data:
            return {name: {"shape": list(data[name].shape), "dtype": str(data[name].dtype)} for name in data.files}
    if suffix == ".joblib":
        import joblib

        return short(joblib.load(path))
    if suffix == ".pt":
        import torch

        state = torch.load(path, map_location="cpu", weights_only=True)
        tensors = list(state.values()) if isinstance(state, dict) else []
        return {
            "type": type(state).__name__,
            "tensor_count": len(tensors),
            "parameter_count": int(sum(value.numel() for value in tensors if hasattr(value, "numel"))),
        }
    if suffix == ".cbm":
        from catboost import CatBoost

        model = CatBoost()
        model.load_model(str(path))
        params = model.get_all_params()
        return {
            "tree_count": model.tree_count_,
            "depth": params.get("depth"),
            "learning_rate": params.get("learning_rate"),
            "random_seed": params.get("random_seed"),
        }
    return {"bytes": path.stat().st_size}


def main():
    model_dir = parse_args().model_dir.resolve()
    for path in sorted(model_dir.iterdir()):
        if not path.is_file():
            continue
        try:
            detail = inspect_one(path)
        except Exception as error:
            detail = {"error": f"{type(error).__name__}: {error}"}
        print(f"\n[{path.name}]")
        print(json.dumps(detail, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
