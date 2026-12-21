"""Package the current inference model using the competition ZIP layout."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main() -> None:
    root = Path(__file__).resolve().parent
    output = root / "submit.zip"
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for name in ("script.py", "requirements.txt"):
            archive.write(root / name, name)
        for path in sorted((root / "model").rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
                continue
            archive.write(path, path.relative_to(root).as_posix())
    print(f"Created {output}")


if __name__ == "__main__":
    main()
