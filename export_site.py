"""Pre-compute everything the walkthrough server would send and save it as files under docs/data.

GitHub Pages cannot run Python, so docs/index.html reads these files in place of calling a server.

  python export_site.py [data_folder]

data_folder holds the downloads and defaults to holiday_data next to this script.
"""
import gzip
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if len(sys.argv) > 1:
	os.environ["HOLIDAY_DATA"] = str(Path(sys.argv[1]).resolve())         # read by the app and the build script
SITE = HERE / "docs" / "data"
HOMES = ["PANC", "PAFA", "PAJN"]

# import the app as a library: give it a scratch output folder and keep it from writing cache files into SRC
os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
work = Path(tempfile.mkdtemp(prefix="holiday_export_"))
sys.argv = [str(HERE / "walkthrough_app.py"), str(work)]
import walkthrough_app as app


def write(path, content):
	"""Write text, bytes, or a JSON-able object under docs/data."""
	f = SITE / path
	f.parent.mkdir(parents=True, exist_ok=True)
	if isinstance(content, (dict, list)):
		content = json.dumps(content, separators=(",", ":"))
	if isinstance(content, str):
		content = content.encode("utf8")
	f.write_bytes(content)


def write_grid(path, a, scale):
	"""Save a grid as gzipped int16 (value x scale, -32768 = no data) so the page can read clicked values."""
	packed = np.where(np.isnan(a), -32768, np.round(a * scale)).astype("<i2")
	write(path, gzip.compress(packed.tobytes(), 9, mtime=0))


def clean(text):
	"""Replace local folder paths in printed output before it is published."""
	for folder, label in ((work, "output"), (app.DATA, "holiday_data"), (HERE, "project")):
		text = text.replace(str(folder), label).replace(folder.as_posix(), label)
	return text


def export_step(i, home, name):
	"""Run one step and save what it printed, plotted and tabulated."""
	r = app.run_step(i, home)
	if r["error"]:
		raise RuntimeError(r["error"])
	r["text"] = clean(r["text"])
	for image in r["images"]:
		write(f"img/{image}", (work / image).read_bytes())
	write(f"runs/{name}.json", r)


def export_results(home):
	"""Save the map overlay and value grid of every step result."""
	for key, v in app.RESULTS.items():
		name = f"{key}_{home}" if key == "warmer" else key        # only this layer depends on the home city
		write(f"results/{name}.png", app.render_png(app.state["ns"][v["array"]], v))
		write_grid(f"results/{name}.bin", app.state["ns"][v["array"]], v.get("scale", 100) * 10)


shutil.rmtree(SITE, ignore_errors=True)           # start clean so no stale files get published
app.reset()

print("steps")
write("steps.json", [{k: s[k] for k in ("id", "title", "intro", "code")} for s in app.steps])
home_step = next(i for i, s in enumerate(app.steps) if s["title"].startswith("Step 5"))
for i in range(home_step):
	export_step(i, "PANC", f"step{i}")
for home in reversed(HOMES):                      # Anchorage last, so it is the state left behind
	export_step(home_step, home, f"step{home_step}_{home}")
	export_results(home)
write("markers.json", app.top_markers())
write("isotherms.json", app.isotherm_geojson())

print("stations")
app.load_stations()
if "error" in app.stations:
	raise RuntimeError(app.stations["error"])
write("stations.json", {k: app.stations[k] for k in ("asos", "coop", "airports")})
for kind, ids in (("asos", [r[0] for r in app.stations["asos"]]), ("coop", [r[0] for r in app.stations["coop"]]),
		("airport", [r[0] for r in app.stations["airports"]])):
	# the airport markers from Step 3 open ASOS charts for hubs too, so include every station with sky cover
	if kind == "asos":
		ids = sorted(app.stations["sky_counts"].index.get_level_values(0).unique())
	write(f"charts/{kind}.json", {sid: app.station_detail(kind, sid) for sid in ids})

print("PRISM overlays (the slow part)")
write("meta.json", app.prism_meta())
for var in app.VARS:
	for year in range(2014, 2026):
		for day in range(22, 29):
			date = f"{year}12{day}"
			write(f"prism/{var}_{date}.png", app.prism_png(var, date))
			write_grid(f"prism/{var}_{date}.bin", app.prism_grid(var, date), 10)

print("stacked frames")
for k, frame in enumerate(app.stack_frames(), 1):
	write(f"stack/{k}.png", frame)
write("stack/labels.json", app.stack["labels"])

shutil.rmtree(work, ignore_errors=True)
size = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file())
print(f"wrote {sum(1 for f in SITE.rglob('*') if f.is_file())} files, {size / 1e6:.0f} MB, to {SITE}")
