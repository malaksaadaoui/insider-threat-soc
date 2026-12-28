import json

src = open("fusion_comparison_pipeline.py", encoding="utf-8-sig").read().lstrip("\n")
src = "\n" + src
parts = src.split("\n# %%")
cells = []
for i, part in enumerate(parts):
    if i == 0:
        continue
    body = part.strip("\n")
    if not body:
        continue
    lines = body.split("\n")
    first = lines[0].strip()
    rest = "\n".join(lines[1:])
    if first == "[markdown]":
        md = []
        for ln in rest.split("\n"):
            if ln.startswith("# "):
                md.append(ln[2:])
            elif ln.startswith("#"):
                md.append(ln[1:])
            else:
                md.append(ln)
        cells.append({"cell_type": "markdown", "metadata": {},
                      "source": "\n".join(md).strip("\n")})
    else:
        code = (("# " + first + "\n") if first else "") + rest
        cells.append({"cell_type": "code", "metadata": {},
                      "execution_count": None, "outputs": [],
                      "source": code.strip("\n")})

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}},
      "nbformat": 4, "nbformat_minor": 5}
with open("fusion_comparison.ipynb", "w", encoding="utf-8") as fh:
    json.dump(nb, fh, indent=1)
print("cells:", len(cells),
      "| markdown:", sum(1 for c in cells if c["cell_type"] == "markdown"),
      "| code:", sum(1 for c in cells if c["cell_type"] == "code"))
errors = 0
for j, c in enumerate(cells):
    if c["cell_type"] == "code":
        try:
            compile(c["source"], "<cell %d>" % j, "exec")
        except SyntaxError as e:
            errors += 1
            print("SYNTAX ERROR in cell", j, ":", e)
print("syntax errors:", errors)
