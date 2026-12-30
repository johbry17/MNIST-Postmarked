"""
convert_notebooks.py — Post-render script called by `quarto render`.

Converts both project notebooks to standalone HTML using the Observatory
theme template. Run automatically after Quarto renders the main report.

Usage (manual):
    python scripts/convert_notebooks.py
"""

import subprocess
import sys
from pathlib import Path


def convert(notebook: Path, output_dir: Path, template: Path) -> None:
    result = subprocess.run(
        [
            sys.executable, "-m", "nbconvert",
            "--to", "html",
            "--template", str(template),
            "--embed-images",
            str(notebook),
            "--output-dir", str(output_dir),
            "--output", notebook.stem,
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        print(f"  OK  {notebook.name}  ->  {output_dir / notebook.stem}.html")
    else:
        print(f"  FAIL  {notebook.name}:", result.stderr.strip(), file=sys.stderr)


def main() -> None:
    root = Path(__file__).parent.parent
    notebooks_dir = root / "notebooks"
    output_dir = root / "docs"
    template = root / "templates" / "observatory"

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Converting notebooks to HTML...")
    for nb in sorted(notebooks_dir.glob("*.ipynb")):
        convert(nb, output_dir, template)
    print("Done.")


if __name__ == "__main__":
    main()
