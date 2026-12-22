"""Interactive, browser-based walkthrough of build_holiday_layers.py.

Starts a small local web server and opens a page where each "# %%" step of the build script
can be read, run, and viewed one at a time, next to a Leaflet map of the data.

  .venv\\Scripts\\python.exe GIS_TipsAndTricks\\Holiday_Special\\walkthrough_app.py [output_folder] [port]

The page itself is served from localhost. The Leaflet library and the USGS imagery basemap come from the
internet; without a connection the map still works but shows no background map.
Output goes to a temp folder by default so the Pro layers are not touched; pass a folder to write elsewhere.
Press Ctrl+C in the terminal to stop.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colormaps, colors as mcolors
from PIL import Image

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "build_holiday_layers.py"
PAGE = HERE / "walkthrough_app.html"
DATA = Path(os.environ.get("HOLIDAY_DATA", HERE / "holiday_data"))     # override to keep data elsewhere
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.gettempdir()) / "holiday_walkthrough"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8765

# PRISM grid definition (same as the build script): 4-km CONUS, EPSG:4269
H, W, RES, X0, Y0 = 621, 1405, 1 / 24, -125.0208333333, 49.9375

# Data tables to show under a step's output: step title prefix -> [(heading, variable name, columns)]
TABLES = {
	"Step 3": [("Best snowy airports (chance of a snow-prone day)", "snowy", ["lon", "lat", "val"]),
		("Best tropical airports (chance of a sunny 68-76 F day)", "tropic", ["lon", "lat", "val"])],
	"Step 4": [("Well-spread places most likely to have snow on the ground", "top_white", ["name", "state", "p_white"])],
	"Step 5": [("Destinations ranked by sunny, 68-84 F days", "dest", ["name", "mean_high", "warmer_than_home", "sunny", "joint_68_84"])],
}

# ---------------------------------------------------------------- the build script, split into steps
cells, current = [], []
for line in SCRIPT.read_text(encoding="utf8").splitlines():
	if line.startswith("# %%") and any(l.startswith("# %%") for l in current):      # the docstring joins the setup cell
		cells.append(current)
		current = []
	current.append(line)
cells.append(current)

steps = []
offset = 0
for i, cell in enumerate(cells):
	m = next(k for k, l in enumerate(cell) if l.startswith("# %%"))       # index of this cell's marker line
	# the comment lines right after the marker explain the step
	intro = []
	for line in cell[m + 1:]:
		if not line.startswith("#"):
			break
		intro.append(line.lstrip("# ").rstrip())
	steps.append(dict(id=i, title=cell[m].replace("# %%", "").strip(), intro=" ".join(intro),
		code="\n".join(cell[m + 1:]), offset=offset))
	offset += len(cell)

# the walkthrough stops before the "write layers" step; running build_holiday_layers.py still writes them
while steps[-1]["title"].startswith("Step 6"):
	steps.pop()
	cells.pop()

state = {}
run_lock = threading.Lock()         # steps share one namespace, so only one may run at a time


def reset():
	"""Start a fresh namespace, like restarting a notebook kernel."""
	sys.argv = [str(SCRIPT), str(OUT)]          # the build script reads its output folder from argv
	state["ns"] = {"__file__": str(SCRIPT), "__name__": "__walkthrough_app__"}
	state["done"] = -1                          # index of the last cell that has run
	state["s2png"] = {}                         # rendered result overlays
	state["home"] = "PANC"                      # home airport chosen for Step 5


def run_cell(i):
	"""Run one cell in the shared namespace; return its printed text, any error, and the PNGs that existed before."""
	buf = io.StringIO()
	before = {p: p.stat().st_mtime for p in OUT.glob("*.png")}
	error = None
	try:
		with contextlib.redirect_stdout(buf):
			exec(compile("\n" * steps[i]["offset"] + "\n".join(cells[i]), str(SCRIPT), "exec"), state["ns"])
		state["done"] = max(state["done"], i)
	except Exception:
		error = traceback.format_exc()
	return buf.getvalue(), error, before


def run_step(i, home=None):
	"""Run any earlier cells that have not run yet (silently), then the requested one."""
	with run_lock:
		if home in ("PANC", "PAFA", "PAJN"):
			state["home"] = home
		state["ns"]["HOME_CITY"] = state["home"]                    # read by Step 5 in the build script
		state["s2png"].clear()                                      # a re-run can change any overlay
		for j in range(state["done"] + 1, i):
			run_cell(j)
		started = time.time()
		text, error, before = run_cell(i)
		# maps and charts the step saved while it ran
		images = sorted(p.name for p in OUT.glob("*.png") if before.get(p) != p.stat().st_mtime)
		tables = []
		if not error:
			for heading, var, cols in next((t for k, t in TABLES.items() if steps[i]["title"].startswith(k)), []):
				df = state["ns"].get(var)
				if df is not None:
					df = df.reset_index().round(2)
					cols = [df.columns[0]] + [c for c in cols if c in df.columns]
					tables.append(dict(heading=heading, columns=cols, rows=df[cols].head(12).astype(str).values.tolist()))
		return dict(text=text, error=error, images=images, tables=tables, seconds=round(time.time() - started, 1))


# ---------------------------------------------------------------- station data for the map
RANK = {"CLR": 0, "SKC": 0, "FEW": 1, "SCT": 2, "BKN": 3, "OVC": 4, "VV": 4}
AIRPORT_NAMES = {"PANC": "Anchorage", "PAFA": "Fairbanks", "PAJN": "Juneau", "PHNL": "Honolulu", "PHOG": "Maui (Kahului)",
	"PHKO": "Kona", "PHLI": "Kauai (Lihue)", "PHTO": "Hilo", "SEA": "Seattle", "PDX": "Portland", "PHX": "Phoenix",
	"TUS": "Tucson", "LAS": "Las Vegas", "LAX": "Los Angeles", "SFO": "San Francisco", "SAN": "San Diego",
	"PSP": "Palm Springs", "DEN": "Denver", "SLC": "Salt Lake City", "MSP": "Minneapolis", "ORD": "Chicago",
	"DFW": "Dallas", "IAH": "Houston", "SAT": "San Antonio", "ATL": "Atlanta", "MIA": "Miami", "MCO": "Orlando",
	"TPA": "Tampa"}
# standard-time offset from UTC in late December, used to find local midday
UTC_OFFSET = {**{s: -9 for s in ["PANC", "PAFA", "PAJN"]}, **{s: -10 for s in ["PHNL", "PHOG", "PHKO", "PHLI", "PHTO"]},
	**{s: -8 for s in ["SEA", "PDX", "LAX", "SFO", "SAN", "PSP", "LAS"]}, **{s: -7 for s in ["PHX", "TUS", "DEN", "SLC"]},
	**{s: -6 for s in ["MSP", "ORD", "DFW", "IAH", "SAT"]}, **{s: -5 for s in ["ATL", "MIA", "MCO", "TPA"]}}
stations = {}                       # filled by load_stations() in a background thread
stations_ready = threading.Event()


def cached(path):
	"""Return the cache file whether it was left compressed (.csv.gz) or unzipped (.csv)."""
	path = Path(path)
	plain = path.with_suffix("") if path.suffix == ".gz" else path
	return path if path.exists() else plain


def load_stations():
	"""Read the cached downloads once and boil them down to what the map needs."""
	try:
		# ASOS sky cover: per-station location plus counts of each sky category by year
		sky = pd.read_csv(cached(DATA / "iem" / "sky.csv.gz"), dtype=str)
		sky["worst"] = sky[["skyc1", "skyc2", "skyc3", "skyc4"]].apply(lambda c: c.map(RANK)).max(axis=1)    # cloudiest layer
		sky = sky.dropna(subset=["worst"]).assign(worst=lambda d: d.worst.astype(int), year=lambda d: d.valid.str[:4],
			lon=lambda d: d.lon.astype(float), lat=lambda d: d.lat.astype(float))
		loc = sky.groupby("station").agg(lon=("lon", "first"), lat=("lat", "first"), n=("worst", "size"),
			days=("valid", lambda v: v.str[:10].nunique()))             # days with at least one report, out of 84
		counts = sky.groupby(["station", "year", "worst"]).size().unstack(fill_value=0).reindex(columns=range(5), fill_value=0)
		stations["sky_counts"] = counts
		del sky

		# major hub airports (the talk destinations and Alaska/Hawaii): location from the hourly files, daily highs from the daily files
		hourly = pd.concat([pd.read_csv(cached(DATA / "akhi" / f), dtype=str) for f in ("hourly.csv.gz", "hourly_akhi.csv.gz")])
		hourly[["lon", "lat"]] = hourly[["lon", "lat"]].astype(float)
		air = hourly.groupby("station")[["lon", "lat"]].first()
		# sky cover at local midday (11:00-14:59 standard time), counted by category and year like the ASOS chart
		hourly["t"] = pd.to_datetime(hourly.valid) + pd.to_timedelta(hourly.station.map(UTC_OFFSET), unit="h")
		mid = hourly[(hourly.t.dt.month == 12) & hourly.t.dt.day.between(22, 28) & hourly.t.dt.hour.between(11, 14)].copy()
		mid["worst"] = mid[["skyc1", "skyc2", "skyc3", "skyc4"]].apply(lambda c: c.map(RANK)).max(axis=1)
		mid = mid.dropna(subset=["worst"]).assign(worst=lambda d: d.worst.astype(int), year=lambda d: d.t.dt.year.astype(str))
		stations["sky_air"] = mid.groupby(["station", "year", "worst"]).size().unstack(fill_value=0).reindex(columns=range(5), fill_value=0)
		del hourly, mid
		stations["daily"] = pd.concat([pd.read_csv(cached(DATA / "akhi" / f)) for f in ("daily.csv.gz", "daily_akhi.csv.gz")]
			).set_index("station").sort_index()
		stations["airports"] = [[s, AIRPORT_NAMES.get(s, s), round(r.lon, 4), round(r.lat, 4)] for s, r in air.iterrows()]

		# the airports also report sky cover; show them only as the red "major hubs" layer
		# map only stations with a full or mostly full record: a report on at least 75% of the 84 days
		asos = loc[~loc.index.isin(air.index) & (loc.days >= 0.75 * 84)]
		stations["asos"] = [[s, round(r.lon, 4), round(r.lat, 4), int(r.n)] for s, r in asos.iterrows()]

		# COOP snow depth: lower 48 plus Alaska
		meta = pd.concat([pd.read_csv(DATA / "coop" / "coop_meta.csv"), pd.read_csv(DATA / "akhi" / "ak_coop_meta.csv").assign(state="AK")])
		snow = pd.concat([pd.read_csv(cached(DATA / "coop" / "coop_snow.csv.gz"), usecols=["station", "day", "snowd_in"]),
			pd.read_csv(cached(DATA / "akhi" / "ak_coop_snow.csv.gz"), usecols=["station", "day", "snowd_in"])])
		# same rule as the analysis: depth reported on at least 75% of days, 24+ values, 8+ years
		rec = snow.groupby("station").agg(n_days=("day", "size"), n_valid=("snowd_in", "count"), years=("day", lambda d: d.str[:4].nunique()))
		good = rec[(rec.n_valid / rec.n_days >= .75) & (rec.n_valid >= 24) & (rec.years >= 8)].index
		meta = meta[meta.station.isin(good)]
		stations["coop"] = [[r.station, r["name"], r.state, round(r.lon, 4), round(r.lat, 4)] for _, r in meta.iterrows()]
		stations["coop_names"] = {r.station: r["name"] for _, r in meta.iterrows()}
		stations["snow"] = snow.set_index("station").sort_index()
	except Exception:
		stations["error"] = traceback.format_exc()
		print(stations["error"])
	stations_ready.set()


def station_detail(kind, sid):
	"""Data behind the chart for one clicked station."""
	if kind == "asos":
		c = stations["sky_counts"].loc[sid]
		return dict(title=f"{sid}: sky cover at 18-21 UTC, Dec 22-28",
			years=[dict(year=y, counts=[int(v) for v in r]) for y, r in c.iterrows()])
	if kind == "coop":
		df = stations["snow"]
		rows = df.loc[[sid]] if sid in df.index else df.iloc[0:0]
		return dict(title=f"{stations['coop_names'].get(sid, sid)} ({sid}): snow depth on Dec 24-26 mornings",
			rows=[dict(day=r.day, depth=None if pd.isna(r.snowd_in) else float(r.snowd_in)) for r in rows.itertuples()])
	df = stations["daily"]
	rows = df.loc[[sid]]
	sky = stations["sky_air"]
	return dict(title=f"{AIRPORT_NAMES.get(sid, sid)} ({sid}): daily high and midday sky cover, Dec 22-28",
		rows=[dict(day=r.day, high=None if pd.isna(r.max_temp_f) else float(r.max_temp_f)) for r in rows.itertuples()],
		years=[dict(year=y, counts=[int(v) for v in r]) for y, r in sky.loc[sid].iterrows()] if sid in sky.index.get_level_values(0) else [])


# ---------------------------------------------------------------- PRISM grids as map overlays
SUNNY_CMAP = mcolors.LinearSegmentedColormap.from_list("sunny", ["#4a5d73", "#9fb3c8", "#fff2b3", "#ffc107"])      # cloudy gray-blue -> sunny yellow
VARS = {"tmax": dict(label="Daily high temperature", unit="°F", vmin=-10, vmax=80, cmap="RdYlBu_r"),
	"tmean": dict(label="Daily mean temperature", unit="°F", vmin=-10, vmax=80, cmap="RdYlBu_r"),
	"ppt": dict(label="Daily precipitation", unit="mm", vmin=0, vmax=25, cmap="Blues", clear_below=0.1)}
# Rasters the steps produce (fractions): the namespace array to draw and how to color it. Cells at ~0 stay transparent.
RESULTS = {
	"p72": dict(step=2, array="p72", label="Days with a 68-76 F high", vmin=0, vmax=0.5, cmap="YlOrRd", clear_below=0.005,
		note="Share of the 84 days, Dec 22-28 2014-2025, with a daily high from 68 to 76 F."),
	"p_snow": dict(step=2, array="p_snow", label="Freezing-and-wet days (snow-prone proxy)", vmin=0, vmax=0.5, cmap="Blues", clear_below=0.005,
		note="Share of the 84 days with a mean temperature at or below 32 F and at least 0.1 inch of precipitation."),
	"sunny": dict(step=3, array="sunny", label="Sunny share (airport sky cover)", vmin=0, vmax=1, cmap=SUNNY_CMAP, clear_below=0.0001,
		note="Share of daytime sky reports that are scattered cloud or better, interpolated from airports (IDW)."),
	"tropical": dict(step=3, array="tropical", label="Tropical score: sunny 68-76 F day", vmin=0, vmax=0.5, cmap="YlOrRd", clear_below=0.005,
		note="Chance of a sunny 68-76 F day = sunny share x share of days at 68-76 F."),
	"warmer": dict(step=5, array="warmer", label="Degrees warmer than home", vmin=-20, vmax=60, cmap="RdYlBu_r", clear_below=None, scale=1, unit="\u00b0F",
		note="Average Dec 22-28 high minus the average high at the home airport chosen in Step 5."),
	"white": dict(step=4, array="white", label="Observed snowy holiday (COOP)", vmin=0, vmax=1, cmap="Blues", clear_below=0.005,
		note="Share of Dec 24-26 mornings with at least 1 inch of snow on the ground; blank beyond 75 km from a station."),
}
BOUNDS = [[Y0 - H * RES, X0], [Y0, X0 + W * RES]]          # [[south, west], [north, east]]
png_cache = {}


def prism_grid(var, date):
	"""One PRISM day as float: deg F for temperatures, mm for precipitation, NaN where there is no data."""
	a = np.load(DATA / "prism" / f"{var}_{date}.npy").astype("float32")
	a[a == -32768] = np.nan
	a /= 100.0
	return a * 9 / 5 + 32 if var != "ppt" else a


def cmap_of(v):
	return colormaps[v["cmap"]] if isinstance(v["cmap"], str) else v["cmap"]


def render_png(a, v):
	"""Color a grid with a variable's ramp and resample its rows to Web Mercator so it lines up with the basemap."""
	merc = lambda lat: np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
	top, bottom = merc(Y0), merc(Y0 - H * RES)
	h_out = int(W * (top - bottom) / np.radians(W * RES))          # keeps cells square on the map
	lat_out = np.degrees(2 * np.arctan(np.exp(np.linspace(top, bottom, h_out))) - np.pi / 2)
	b = a[np.clip(((Y0 - lat_out) / RES).astype(int), 0, H - 1)]
	rgba = (cmap_of(v)(np.clip((b - v["vmin"]) / (v["vmax"] - v["vmin"]), 0, 1)) * 255).astype("uint8")
	clear = np.isnan(b) if v.get("clear_below") is None else np.isnan(b) | (b < v["clear_below"])
	rgba[..., 3] = np.where(clear, 0, 255)                          # transparent ocean (and dry / zero cells when clear_below is set)
	buf = io.BytesIO()
	Image.fromarray(rgba, "RGBA").save(buf, "PNG")
	return buf.getvalue()


def prism_png(var, date):
	"""PNG overlay for one PRISM day (cached)."""
	key = (var, date)
	if key not in png_cache:
		png_cache[key] = render_png(prism_grid(var, date), VARS[var])
	return png_cache[key]


# ---- Step 1 map layers: the stack of 84 grids as a running average, and isotherms from the step's own result
YEARS, DAYS = range(2014, 2026), range(22, 29)
ISOTHERM_LEVELS = [20, 30, 32, 40, 50, 60, 70, 72, 80]
stack = {"frames": None, "labels": None}
stack_lock = threading.Lock()


def stack_frames():
	"""Render frame k = average of the first k daily-high grids (k = 1..84); the last frame is the Step 1 mean."""
	with stack_lock:
		if stack["frames"] is None:
			dates = [f"{y}12{d}" for y in YEARS for d in DAYS]              # same order as the build script
			raw = np.stack([np.load(DATA / "prism" / f"tmax_{dt}.npy") for dt in dates])          # int16, value x 100
			valid = (raw != -32768).all(axis=0)                             # land cells with data on all 84 days
			total = np.zeros((H, W), "float32")
			frames = []
			for k in range(len(dates)):
				total += raw[k] / 100.0 * 9 / 5 + 32
				frames.append(render_png(np.where(valid, total / (k + 1), np.nan), VARS["tmax"]))
			stack["frames"], stack["labels"] = frames, [f"{dt[:4]}-12-{dt[6:]}" for dt in dates]
			del raw
	return stack["frames"]


def result_png(name):
	"""Overlay of one step result, or None until its step has run."""
	a = state["ns"].get(RESULTS[name]["array"])
	if a is None:
		return None
	if name not in state["s2png"]:
		state["s2png"][name] = render_png(a, RESULTS[name])
	return state["s2png"][name]


def result_value(name, lat, lon):
	"""Value at the clicked cell, in percent (None outside the grid / on the ocean)."""
	a = state["ns"].get(RESULTS[name]["array"])
	r, c = int((Y0 - lat) / RES), int((lon - X0) / RES)
	if a is None or not (0 <= r < H and 0 <= c < W) or np.isnan(a[r, c]):
		return None
	return round(float(a[r, c]) * RESULTS[name].get("scale", 100), 1)


def top_markers():
	"""Best places found so far: snowy and tropical airports (Step 3) and snowy-holiday places (Step 4)."""
	ns, out = state["ns"], {}
	for key, var in (("snowy", "snowy"), ("tropical", "tropic")):
		df = ns.get(var)
		if df is not None:
			out[key] = [dict(id=i, label=i, lon=float(r.lon), lat=float(r.lat), val=float(r.val)) for i, r in df.iterrows()]
	df = ns.get("top_white")
	if df is not None:
		out["white"] = [dict(id=i, label=str(r["name"]).title(), lon=float(r.lon), lat=float(r.lat), val=float(r.p_white)) for i, r in df.iterrows()]
	return out


def isotherm_geojson():
	"""Contour lines of the Step 1 mean-high grid (None until Step 1 has run)."""
	from contourpy import contour_generator
	a = state["ns"].get("tmax_mean")
	if a is None:
		return None
	lon = X0 + RES * (np.arange(W) + .5)
	lat = Y0 - RES * (np.arange(H) + .5)
	gen = contour_generator(lon, lat, np.ma.masked_invalid(a))
	feats = [{"type": "Feature", "properties": {"high_F": lvl},
		"geometry": {"type": "LineString", "coordinates": np.round(seg, 3).tolist()}}
		for lvl in ISOTHERM_LEVELS for seg in gen.lines(lvl) if len(seg) >= 4]
	return {"type": "FeatureCollection", "features": feats}


def prism_meta():
	return dict(bounds=BOUNDS, years=list(range(2014, 2026)), days=list(range(22, 29)),
		results={k: dict(step=v["step"], label=v["label"], vmin=v["vmin"], vmax=v["vmax"], scale=v.get("scale", 100), unit=v.get("unit", "%"),
			note=v["note"] + (" Cells at 0% are clear." if v.get("clear_below") is not None else ""),
			stops=[mcolors.to_hex(cmap_of(v)(t)) for t in np.linspace(0, 1, 9)]) for k, v in RESULTS.items()},
		vars={k: dict(label=v["label"], unit=v["unit"], vmin=v["vmin"], vmax=v["vmax"],
			stops=[mcolors.to_hex(cmap_of(v)(t)) for t in np.linspace(0, 1, 9)]) for k, v in VARS.items()})


def prism_value(var, date, lat, lon):
	"""Value of the grid cell under a clicked point, or None outside the grid / on the ocean."""
	r, c = int((Y0 - lat) / RES), int((lon - X0) / RES)
	if not (0 <= r < H and 0 <= c < W):
		return None
	x = prism_grid(var, date)[r, c]
	return None if np.isnan(x) else round(float(x), 1)


# ---------------------------------------------------------------- web server
class Handler(BaseHTTPRequestHandler):
	def send(self, body, ctype="application/json", code=200):
		if isinstance(body, (dict, list)):
			body = json.dumps(body)
		if isinstance(body, str):
			body = body.encode("utf8")
		self.send_response(code)
		self.send_header("Content-Type", ctype)
		self.send_header("Content-Length", str(len(body)))
		self.send_header("Cache-Control", "no-store")
		self.end_headers()
		self.wfile.write(body)

	def do_GET(self):
		url = urllib.parse.urlparse(self.path)
		q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
		try:
			if url.path == "/":
				self.send(PAGE.read_text(encoding="utf8"), "text/html; charset=utf-8")
			elif url.path == "/state_boundaries.geojson":
				self.send((HERE / "docs" / "state_boundaries.geojson").read_bytes())
			elif url.path == "/api/steps":
				self.send([{k: s[k] for k in ("id", "title", "intro", "code")} for s in steps])
			elif url.path == "/api/stations":
				stations_ready.wait()
				if "error" in stations:
					self.send(dict(error=stations["error"]), code=500)
				else:
					self.send({k: stations[k] for k in ("asos", "coop", "airports")})
			elif url.path == "/api/station":
				stations_ready.wait()
				self.send(station_detail(q["kind"], q["id"]))
			elif url.path == "/api/prism/meta":
				self.send(prism_meta())
			elif url.path == "/api/stack/build":
				frames = stack_frames()
				self.send(dict(n=len(frames), labels=stack["labels"]))
			elif url.path.startswith("/stack/"):
				k = int(Path(url.path).stem)
				self.send(stack_frames()[k - 1], "image/png")
			elif url.path == "/api/isotherms":
				gj = isotherm_geojson()
				self.send(gj if gj else dict(error="Run Step 1 first"), code=200 if gj else 404)
			elif url.path.startswith("/result/"):
				name = Path(url.path).stem
				png = result_png(name) if name in RESULTS else None
				self.send(png if png else "Run its step first", "image/png" if png else "text/plain", 200 if png else 404)
			elif url.path == "/api/result/value":
				self.send(dict(value=result_value(q["layer"], float(q["lat"]), float(q["lon"])), unit=RESULTS[q["layer"]].get("unit", "%")))
			elif url.path == "/api/markers":
				self.send(top_markers())
			elif url.path == "/api/prism/value":
				v = prism_value(q["var"], q["date"], float(q["lat"]), float(q["lon"]))
				self.send(dict(value=v, unit=VARS[q["var"]]["unit"]))
			elif url.path.startswith("/prism/"):
				var, date = Path(url.path).stem.split("_")
				if var in VARS and date.isdigit() and (DATA / "prism" / f"{var}_{date}.npy").exists():
					self.send(prism_png(var, date), "image/png")
				else:
					self.send("not found", "text/plain", 404)
			elif url.path.startswith("/img/"):
				f = OUT / Path(url.path[5:]).name          # .name blocks any path tricks
				if f.suffix == ".png" and f.exists():
					self.send(f.read_bytes(), "image/png")
				else:
					self.send("not found", "text/plain", 404)
			else:
				self.send("not found", "text/plain", 404)
		except (KeyError, ValueError, IndexError):
			self.send("bad request", "text/plain", 400)

	def do_POST(self):
		body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
		if self.path == "/api/run" and 0 <= body.get("step", -1) < len(steps):
			self.send(run_step(body["step"], body.get("home")))
		elif self.path == "/api/reset":
			with run_lock:
				reset()
			self.send({"ok": True})
		else:
			self.send("bad request", "text/plain", 400)

	def log_message(self, *args):
		pass                                    # keep the terminal quiet


if __name__ == "__main__":
	OUT.mkdir(parents=True, exist_ok=True)
	reset()
	threading.Thread(target=load_stations, daemon=True).start()          # about 10 s; the map waits for it
	server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)          # localhost only
	print(f"Walkthrough running at http://127.0.0.1:{PORT}  (output: {OUT})\nPress Ctrl+C to stop.")
	webbrowser.open(f"http://127.0.0.1:{PORT}")
	try:
		server.serve_forever()
	except KeyboardInterrupt:
		pass
