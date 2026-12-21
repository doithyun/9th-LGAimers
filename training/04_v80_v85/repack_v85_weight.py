"""Repack an already trained V85 work directory at another expert weight.

This changes only one frozen metadata scalar.  It never retrains a model and
does not read train/test data.  Build the 0.25 submission first, then use this
utility to create the bounded 0.40 variant in seconds.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--expert-weight", type=float, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    args = parser.parse_args()
    if not 0.10 <= args.expert_weight <= 0.45:
        raise ValueError("--expert-weight must stay in [0.10, 0.45]")

    script = args.work_dir / "script.py"
    requirements = args.work_dir / "requirements.txt"
    model_dir = args.work_dir / "model"
    metadata_path = model_dir / "v80_metadata.json"
    for path in (script, requirements, metadata_path):
        if not path.exists():
            raise FileNotFoundError(path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("version") != "v80_v30_replacement_fixed25_final_2":
        raise ValueError("The work directory is not a completed V85 build")
    if metadata.get("uses_2025_labels") is not False:
        raise ValueError("Invalid V85 metadata")
    old = float(metadata["blend_weight"])
    metadata["blend_weight"] = float(args.expert_weight)
    metadata["repacked_from_weight"] = old
    metadata["repacked_without_retraining"] = True
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    names = {"script.py", "requirements.txt"}
    names.update(
        path.relative_to(args.work_dir).as_posix()
        for path in model_dir.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    )
    args.zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        args.zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for name in sorted(names):
            archive.write(args.work_dir / Path(name), name)
    with zipfile.ZipFile(args.zip_path) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != names:
            raise RuntimeError("Repacked V85 ZIP failed its integrity check")
    print(
        f"READY: {args.zip_path} expert_weight={args.expert_weight:.2f} "
        f"size={args.zip_path.stat().st_size / 1024**2:.2f} MB"
    )


if __name__ == "__main__":
    main()
