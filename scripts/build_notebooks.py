"""Convertit notebooks/src_py/*.py (cellules '# %%' et '# %% [markdown]')
en notebooks .ipynb, puis les exécute si --run est passé."""
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]


def convert(src: Path) -> Path:
    cells, kind, buf = [], None, []

    def flush():
        text = "\n".join(buf).strip("\n")
        if kind == "md":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
            cells.append(new_markdown_cell(text))
        elif kind == "code" and text:
            cells.append(new_code_cell(text))

    for line in src.read_text().splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("md" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                            "language": "python"}})
    out = ROOT / "notebooks" / (src.stem + ".ipynb")
    nbformat.write(nb, out)
    return out


if __name__ == "__main__":
    run = "--run" in sys.argv
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    for src in sorted((ROOT / "notebooks" / "src_py").glob("*.py")):
        if names and not any(n in src.stem for n in names):
            continue
        out = convert(src)
        print("écrit", out.name, flush=True)
        if run:
            from nbconvert.preprocessors import ExecutePreprocessor
            nb = nbformat.read(out, as_version=4)
            ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(out.parent)}})
            nbformat.write(nb, out)
            print("exécuté", out.name, flush=True)
