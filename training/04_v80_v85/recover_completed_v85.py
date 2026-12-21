"""Smoke and package an already-trained V85 work tree without retraining."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    return parser.parse_args()


def validate_completed_workdir(work: Path) -> None:
    required = {
        work / "script.py",
        work / "requirements.txt",
        work / "model" / "v80_metadata.json",
        work / "model" / "v80_v41_offset.cbm",
        work / "model" / "v80_cause_middle.cbm",
        work / "model" / "v80_cause_reverse.cbm",
        work / "model" / "v80_cause_outside.cbm",
    }
    missing = sorted(str(path) for path in required if not path.exists())
    if missing:
        raise FileNotFoundError(
            "V85 training did not reach a package-ready work tree: " + str(missing)
        )
    source = (work / "script.py").read_text(encoding="utf-8")
    if "def apply_v80_replacement" not in source or "V85 recent200" not in source:
        raise RuntimeError("Work tree is not a completed V85 directional build")
    compile(source, str(work / "script.py"), "exec")


def archive_workdir(work: Path, output: Path) -> set[str]:
    output.parent.mkdir(parents=True, exist_ok=True)
    expected = {"script.py", "requirements.txt"}
    expected.update(
        path.relative_to(work).as_posix()
        for path in (work / "model").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )
    with zipfile.ZipFile(
        output, "w", zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for name in sorted(expected):
            archive.write(work / Path(name), name)
    return expected


def smoke_test(directory: Path, data_dir: Path) -> None:
    """Run full, shuffled, and one-row checks with aligned templates."""
    local_data = directory / "data"
    local_data.mkdir(exist_ok=True)
    source_test = pd.read_csv(data_dir / "test.csv", encoding="utf-8-sig")
    source_sample = pd.read_csv(
        data_dir / "sample_submission.csv", encoding="utf-8-sig"
    )
    if source_test.row_id.duplicated().any() or source_sample.row_id.duplicated().any():
        raise RuntimeError("V85 recovery smoke inputs contain duplicate row_id")

    def run_case(rows: pd.DataFrame, label: str) -> pd.DataFrame:
        row_ids = set(rows.row_id.tolist())
        case_sample = source_sample.loc[source_sample.row_id.isin(row_ids)].copy()
        if len(case_sample) != len(rows) or set(case_sample.row_id) != row_ids:
            raise RuntimeError(f"V85 recovery row_id mismatch before run: {label}")
        rows.to_csv(local_data / "test.csv", index=False, encoding="utf-8-sig")
        case_sample.to_csv(
            local_data / "sample_submission.csv",
            index=False,
            encoding="utf-8-sig",
        )
        output_path = directory / "output" / "submission.csv"
        if output_path.exists():
            output_path.unlink()
        completed = subprocess.run(
            [sys.executable, "script.py"], cwd=directory,
            text=True, capture_output=True,
        )
        print(completed.stdout)
        if completed.returncode:
            print(completed.stderr)
            raise RuntimeError(f"Recovered V85 smoke failed: {label}")
        return pd.read_csv(output_path)

    result = run_case(source_test, "original")
    if list(result.columns[:2]) != ["row_id", "control_success"]:
        raise RuntimeError(f"Invalid recovered V85 columns: {result.columns.tolist()}")
    if (
        len(result) != len(source_sample)
        or result.row_id.tolist() != source_sample.row_id.tolist()
    ):
        raise RuntimeError("Recovered V85 row_id/order mismatch")
    probability = result.control_success.to_numpy(np.float64)
    if not np.isfinite(probability).all() or not (
        (probability >= 0.0) & (probability <= 1.0)
    ).all():
        raise RuntimeError("Recovered V85 probabilities are invalid")

    baseline = result.set_index("row_id").control_success
    shuffled = run_case(
        source_test.sample(frac=1.0, random_state=85).reset_index(drop=True),
        "shuffled",
    ).set_index("row_id").control_success
    if not np.allclose(
        baseline.loc[shuffled.index].to_numpy(), shuffled.to_numpy(), atol=1e-10
    ):
        raise RuntimeError("Recovered V85 inference changes after row shuffle")
    if len(source_test):
        one_id = source_test.iloc[0].row_id
        single = run_case(source_test.iloc[[0]].copy(), "single-row")
        single_value = float(
            single.loc[single.row_id.eq(one_id), "control_success"].iloc[0]
        )
        if not np.isclose(float(baseline.loc[one_id]), single_value, atol=1e-10):
            raise RuntimeError("Recovered V85 one-row inference is not invariant")


def validate_zip(path: Path, expected: set[str]) -> None:
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        names = set(archive.namelist())
        unsafe = [
            name for name in names
            if name.startswith("/") or ".." in Path(name).parts
        ]
    if bad is not None or names != expected or unsafe:
        raise RuntimeError(
            f"Invalid recovered V85 ZIP: bad={bad} "
            f"missing={sorted(expected-names)} extra={sorted(names-expected)} "
            f"unsafe={unsafe}"
        )


def main() -> None:
    args = parse_args()
    validate_completed_workdir(args.work_dir)
    for filename in ("test.csv", "sample_submission.csv"):
        if not (args.data_dir / filename).exists():
            raise FileNotFoundError(args.data_dir / filename)

    print("V85 recovery: models found; no retraining will be performed", flush=True)
    smoke_test(args.work_dir, args.data_dir)
    expected = archive_workdir(args.work_dir, args.zip_path)
    validate_zip(args.zip_path, expected)

    # Independently extract and smoke the artifact that will actually be uploaded.
    with tempfile.TemporaryDirectory(
        prefix="v85_recovered_zip_", dir=args.work_dir.parent
    ) as directory:
        extracted = Path(directory)
        with zipfile.ZipFile(args.zip_path) as archive:
            archive.extractall(extracted)
        smoke_test(extracted, args.data_dir)
    print(
        f"READY WITHOUT RETRAINING: {args.zip_path} "
        f"size={args.zip_path.stat().st_size / 1024**2:.2f} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
