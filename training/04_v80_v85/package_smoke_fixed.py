"""Package the fixed full V85 source and the tiny no-retrain recovery patch."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def verify(path: Path, prefix: str) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        names = archive.namelist()
    if bad is not None or not names or not all(name.startswith(prefix) for name in names):
        raise RuntimeError(f"Invalid package {path}: bad={bad}")
    return names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-output", type=Path, required=True)
    parser.add_argument("--patch-output", type=Path, required=True)
    args = parser.parse_args()

    excluded = {
        "v30_validation_predictions.csv",
        "v41_validation_predictions.csv",
    }
    files = [
        path for path in ROOT.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
        and path.name not in excluded
    ]
    args.full_output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        args.full_output, "w", zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for path in sorted(files):
            archive.write(
                path, f"baseball_v85_fixed/{path.relative_to(ROOT).as_posix()}"
            )

    patch_files = ("recover_completed_v85.py", "README_SMOKE_RECOVERY.md")
    with zipfile.ZipFile(
        args.patch_output, "w", zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for filename in patch_files:
            archive.write(ROOT / filename, f"v85_recovery/{filename}")

    full_names = verify(args.full_output, "baseball_v85_fixed/")
    patch_names = verify(args.patch_output, "v85_recovery/")
    print(
        f"READY full={args.full_output} files={len(full_names)} "
        f"size={args.full_output.stat().st_size/1024**2:.2f} MB"
    )
    print(
        f"READY patch={args.patch_output} files={len(patch_names)} "
        f"size={args.patch_output.stat().st_size/1024:.1f} KiB"
    )


if __name__ == "__main__":
    main()
