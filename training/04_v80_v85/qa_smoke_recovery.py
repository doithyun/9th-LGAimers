"""Dependency-light regression test for the aligned one-row smoke fixture."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from recover_completed_v85 import (
    archive_workdir, smoke_test, validate_completed_workdir, validate_zip,
)


FAKE_SCRIPT = r'''
import os
import pandas as pd

# V85 recent200 synthetic fixture
def apply_v80_replacement():
    pass

test = pd.read_csv("data/test.csv")
sample = pd.read_csv("data/sample_submission.csv")
prediction = {
    row_id: 0.51 + 0.001 * int(str(row_id).rsplit("_", 1)[-1])
    for row_id in test.row_id
}
sample["control_success"] = sample.row_id.map(prediction)
if sample.control_success.isna().any():
    raise ValueError("Missing predictions after row_id merge")
os.makedirs("output", exist_ok=True)
sample.to_csv("output/submission.csv", index=False)
'''


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="v85_smoke_fixture_") as directory:
        root = Path(directory)
        work = root / "work"
        data = root / "official"
        work.mkdir()
        data.mkdir()
        rows = pd.DataFrame({
            "row_id": [f"TEST_{index:07d}" for index in range(5)],
            "game_month": [3, 4, 5, 6, 7],
        })
        sample = pd.DataFrame({
            "row_id": rows.row_id,
            "control_success": 0.5,
        })
        rows.to_csv(data / "test.csv", index=False)
        sample.to_csv(data / "sample_submission.csv", index=False)
        (work / "script.py").write_text(FAKE_SCRIPT, encoding="utf-8")
        (work / "requirements.txt").write_text("", encoding="utf-8")
        model = work / "model"
        model.mkdir()
        for filename in (
            "v80_metadata.json", "v80_v41_offset.cbm",
            "v80_cause_middle.cbm", "v80_cause_reverse.cbm",
            "v80_cause_outside.cbm",
        ):
            (model / filename).write_text("fixture", encoding="utf-8")
        validate_completed_workdir(work)
        smoke_test(work, data)
        package = root / "recovered.zip"
        expected = archive_workdir(work, package)
        validate_zip(package, expected)
    print("V85 aligned smoke regression: OK")


if __name__ == "__main__":
    main()
