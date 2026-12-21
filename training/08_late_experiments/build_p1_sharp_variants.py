from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path


REQUIRED_TOP = {"model", "script.py", "requirements.txt"}


def label(beta: float) -> str:
    magnitude = int(round(abs(beta) * 1000))
    return f"p1_f{magnitude:03d}"


def build(source_zip: Path, output_dir: Path, beta: float) -> Path:
    output_path = output_dir / f"{label(beta)}.zip"
    with tempfile.TemporaryDirectory(prefix="p1_sharp_") as temporary:
        root = Path(temporary)
        with zipfile.ZipFile(source_zip) as archive:
            archive.extractall(root)
        top = {path.name for path in root.iterdir()}
        if top != REQUIRED_TOP:
            raise ValueError(f"Unexpected top-level structure: {sorted(top)}")

        config_path = root / "model" / "v230_level.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["v710"]["beta"]["sharp_f"] = float(beta)
        config["probe"] = {
            "source": source_zip.name,
            "axis": "v710.beta.sharp_f",
            "value": float(beta),
            "row_independent": True,
        }
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

        with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(root / "script.py", "script.py")
            archive.write(root / "requirements.txt", "requirements.txt")
            for path in sorted((root / "model").rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(root).as_posix())

    with zipfile.ZipFile(output_path) as archive:
        top = {name.split("/", 1)[0] for name in archive.namelist()}
        if top != REQUIRED_TOP:
            raise RuntimeError(f"Broken output structure: {sorted(top)}")
        written = json.loads(archive.read("model/v230_level.json"))
        actual = float(written["v710"]["beta"]["sharp_f"])
        if actual != float(beta):
            raise RuntimeError(f"sharp_f mismatch: {actual} != {beta}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("baseball_submit_p1.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--betas", default="-0.09,-0.18")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    values = [float(value.strip()) for value in args.betas.split(",") if value.strip()]
    for beta in values:
        path = build(args.base.resolve(), args.output_dir.resolve(), beta)
        print(f"created {path}  sharp_f={beta:+.4f}")


if __name__ == "__main__":
    main()
