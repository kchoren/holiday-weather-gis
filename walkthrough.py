"""Step-by-step presenter for build_holiday_layers.py.

For each "# %%" step in that script it shows the code, waits for Enter, runs it, then waits again
so you can talk through the printed output and any map window (close the map to continue).

  .venv\\Scripts\\python.exe GIS_TipsAndTricks\\Holiday_Special\\walkthrough.py [first_step] [output_folder]

first_step is the step number to start from (default 0); steps before it run silently so the
variables they create exist. Output goes to a scratch folder by default so the Pro layers are not touched.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["WALKTHROUGH"] = "1"         # tells the script to open figure windows instead of only saving them
SCRIPT = Path(__file__).resolve().parent / "build_holiday_layers.py"

first = int(sys.argv[1]) if len(sys.argv) > 1 else 0
out = sys.argv[2] if len(sys.argv) > 2 else str(Path(tempfile.gettempdir()) / "holiday_walkthrough")
sys.argv = [str(SCRIPT), out]           # the build script reads its output folder from argv

# Split the source on "# %%" marker lines; the first chunk is the setup cell
cells, current = [], []
for line in SCRIPT.read_text(encoding="utf8").splitlines():
	if line.startswith("# %%") and any(l.startswith("# %%") for l in current):      # the docstring joins the setup cell
		cells.append(current)
		current = []
	current.append(line)
cells.append(current)

ns = {"__file__": str(SCRIPT), "__name__": "__walkthrough__"}      # one shared namespace, like a notebook kernel


def run(lines, label):
	"""Execute one cell; the line offset keeps tracebacks pointing at the right place."""
	code = "\n" * label + "\n".join(lines)
	exec(compile(code, str(SCRIPT), "exec"), ns)


offset = 0
for n, cell in enumerate(cells):
	m = next(k for k, l in enumerate(cell) if l.startswith("# %%"))
	title = cell[m].replace("# %%", "").strip()
	step = n - 1                         # cell 0 is setup, so "Step 0." is cell 1
	if step < first:                     # fast-forward: run without showing
		run(cell, offset)
	else:
		print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)
		print("\n".join(cell[m + 1:]).replace("\t", "    "))
		input("\n--- press Enter to run this step ---")
		print("-" * 100)
		run(cell, offset)
		if n < len(cells) - 1:
			input("\n--- output above; press Enter for the next step ---")
	offset += len(cell)
print("\nWalkthrough finished. Layers are in", out)
