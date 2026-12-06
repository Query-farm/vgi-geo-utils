"""Run the notebooks end to end and save executed copies under output/ (gitignored).

    uv run --locked python execute.py                 # every notebook
    uv run --locked python execute.py 01_*.ipynb      # just one

The committed notebooks stay output-free; this never writes back to them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent


def main() -> int:
    names = sys.argv[1:] or sorted(p.name for p in HERE.glob("[0-9][0-9]_*.ipynb"))
    out_dir = HERE / "output"
    out_dir.mkdir(exist_ok=True)
    for name in names:
        nb = nbformat.read(HERE / name, as_version=4)
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
        target = out_dir / name
        nbformat.write(nb, target)
        print(f"executed {name} -> {target.relative_to(HERE)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
