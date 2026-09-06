"""Verify the committed notebook matches its generator.

``notebooks/walkthrough.ipynb`` is generated from
:mod:`scripts.build_notebook`. This check calls ``build()`` in process rather
than running that script, so the committed notebook and its embedded outputs
are never overwritten.

Only cell types and sources are compared. Executing a notebook rewrites cell
ids and embeds outputs, neither of which the generator controls.

Run from the repository root::

    python scripts/check_notebook_sync.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO_ROOT / "notebooks" / "walkthrough.ipynb"
GENERATOR = REPO_ROOT / "scripts" / "build_notebook.py"

HINT = """
Regenerate and re-execute it:
  python scripts/build_notebook.py
  cd notebooks && jupyter nbconvert --to notebook --execute --inplace walkthrough.ipynb
"""


def load_generator():
    """Import ``scripts/build_notebook.py`` as a module.

    Returns:
        The imported module, exposing ``build()``.
    """
    spec = importlib.util.spec_from_file_location("build_notebook", GENERATOR)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {GENERATOR}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    """Compare the committed notebook against a freshly generated one.

    Returns:
        ``0`` if they match, ``1`` otherwise.
    """
    if not NOTEBOOK.exists():
        print(f"error: {NOTEBOOK} does not exist.{HINT}", file=sys.stderr)
        return 1

    committed = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    expected = load_generator().build()

    actual_cells = [(c["cell_type"], c["source"]) for c in committed["cells"]]
    expected_cells = [(c["cell_type"], c["source"]) for c in expected["cells"]]

    if actual_cells != expected_cells:
        print(
            f"error: {NOTEBOOK.name} is out of sync with {GENERATOR.name}.",
            file=sys.stderr,
        )
        if len(actual_cells) != len(expected_cells):
            print(
                f"  cell count: committed {len(actual_cells)}, "
                f"generated {len(expected_cells)}",
                file=sys.stderr,
            )
        # strict=False on purpose: a length mismatch is reported above, and
        # we still want to point at the first differing cell in the overlap.
        pairs = zip(actual_cells, expected_cells, strict=False)
        for index, (actual, wanted) in enumerate(pairs):
            if actual != wanted:
                print(f"  first difference at cell {index}", file=sys.stderr)
                break
        print(HINT, file=sys.stderr)
        return 1

    print(f"Notebook matches the generator ({len(actual_cells)} cells).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
