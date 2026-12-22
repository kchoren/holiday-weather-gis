"""Where to go for a snowy or tropical holiday: all the raster math, outside ArcGIS Pro.

Reads the pre-downloaded cache in holiday_data/ and writes GeoTIFFs, a GeoJSON of
isotherms, CSV tables and PNG maps to holiday_gis_layers/. ArcGIS Pro is only used
to display the results.

Three ways to run it:
  all at once      .venv\\Scripts\\python.exe GIS_TipsAndTricks\\Holiday_Special\\build_holiday_layers.py [output_folder]
  step by step     .venv\\Scripts\\python.exe GIS_TipsAndTricks\\Holiday_Special\\walkthrough.py
  in an editor     the "# %%" lines mark cells that VS Code, Spyder or PyCharm can run one at a time
"""
# %% Setup: libraries, grid definition, and helper functions
import json
import os
import sys
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import matplotlib
# Draw to files only (no window) unless the walkthrough or an interactive editor is driving
INTERACTIVE = "WALKTHROUGH" in os.environ or "ipykernel" in sys.modules
if not INTERACTIVE:
	matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

warnings.filterwarnings("ignore", "Mean of empty slice")    # ocean cells are all-NaN

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("HOLIDAY_DATA", HERE / "holiday_data"))     # override to keep data elsewhere
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "holiday_gis_layers"
RASTERS = OUT / "rasters"
RASTERS.mkdir(parents=True, exist_ok=True)

YEARS = range(2014, 2026)       # 12 holiday weeks
DAYS = range(22, 29)            # Dec 22-28 -> 84 samples per cell

# PRISM 4-km CONUS grid, EPSG:4269 (cell size is 1/24 degree)
H, W, RES, X0, Y0 = 621, 1405, 1 / 24, -125.0208333333, 49.9375
TRANSFORM = from_origin(X0, Y0, RES, RES)
LON = X0 + RES * (np.arange(W) + 0.5)
LAT = Y0 - RES * (np.arange(H) + 0.5)
LON2D, LAT2D = np.meshgrid(LON, LAT)
EXTENT = [LON[0], LON[-1], LAT[-1], LAT[0]]
ASPECT = 1 / np.cos(np.radians(37.5))
K0 = np.cos(np.radians(37.5)) * 111     # degrees of longitude -> km at mid-latitude
NODATA = -9999


@contextmanager
def timed(label):
	"""Print how long a step took."""
	t = time.perf_counter()
	yield
	print(f"[{time.perf_counter() - t:6.2f} s] {label}")


def show(fig, name):
	"""Save a figure next to the layers; open it in a window when running interactively."""
	fig.savefig(OUT / name, dpi=200)
	if INTERACTIVE:
		plt.show()
	plt.close(fig)


def write_tif(name, a):
	"""Save a float array as a compressed GeoTIFF, with NaN stored as nodata."""
	with rasterio.open(RASTERS / f"{name}.tif", "w", driver="GTiff", height=H, width=W, count=1,
			dtype="float32", crs="EPSG:4269", transform=TRANSFORM, nodata=NODATA, compress="deflate") as s:
		s.write(np.where(np.isnan(a), NODATA, a).astype("float32"), 1)


def cached(path):
	"""Return the cache file whether it was left compressed (.csv.gz) or unzipped (.csv)."""
	path = Path(path)
	plain = path.with_suffix("") if path.suffix == ".gz" else path
	return path if path.exists() else plain


def load(var):
	"""Stack the 84 daily grids for one PRISM variable into (days, rows, cols)."""
	a = np.stack([np.load(DATA / "prism" / f"{var}_{y}12{d}.npy") for y in YEARS for d in DAYS]).astype("float32")
	a[a == -32768] = np.nan             # cache stores value x100 as int16, -32768 = no data
	return a / 100.0


def idw(stn, values, k, mask):
	"""Inverse-distance-weighted surface from points to the grid cells in `mask`.

	Returns the surface and the distance (km) from each masked cell to its nearest station.
	"""
	tree = cKDTree(np.c_[stn.lon * K0, stn.lat * 111])
	dist, idx = tree.query(np.c_[LON2D[mask] * K0, LAT2D[mask] * 111], k=k)
	w = 1 / np.maximum(dist, 1.0) ** 2          # floor at 1 km so a cell on a station does not divide by zero
	out = np.full((H, W), np.nan, "float32")
	out[mask] = (w * values[idx]).sum(1) / w.sum(1)
	return out, dist[:, 0]


def top_places(df, score, n, sep=4.5):
	"""Best-scoring points, skipping any within `sep` degrees of one already picked so they spread out."""
	pick = []
	for code, r in df.assign(val=score).dropna(subset=["val"]).sort_values("val", ascending=False).iterrows():
		if all(np.hypot(r.lon - p.lon, r.lat - p.lat) >= sep for _, p in pick):
			pick.append((code, r))
		if len(pick) == n:
			break
	return pd.DataFrame([r.rename(c) for c, r in pick])


def sample(a, lons, lats):
	"""Read raster values at point locations (nearest cell)."""
	i = [np.argmin(abs(LAT - y)) for y in lats]
	j = [np.argmin(abs(LON - x)) for x in lons]
	return a[i, j]


# %% Step 0. The data we pulled
# PRISM: daily 4-km grids of max temperature, mean temperature and precipitation, Dec 22-28, 2014-2025.
# IEM ASOS: airport sky-cover reports, used to decide what counts as a "sunny" day.
# IEM COOP: volunteer snow-depth observations, used to check the snowy side against reality.
# IEM airports: daily highs and midday sky for Anchorage, Hawaii and 20 Lower 48 destinations.
for var in ("tmax", "tmean", "ppt"):
	print(f"PRISM {var:5s}: {len(list((DATA / 'prism').glob(var + '_*.npy')))} daily grids")
print(f"  -> 3 variables x {len(YEARS)} years x {len(DAYS)} days = {3 * len(YEARS) * len(DAYS)} grids, each {H} x {W} cells")
for sub in ("iem", "coop", "akhi"):
	for f in sorted((DATA / sub).iterdir()):
		print(f"{sub:5s} {f.name:22s} {f.stat().st_size / 1e6:7.1f} MB")

# %% Step 1. Stack the grids and average them: the "Cell Statistics" step
# Each grid is 621 x 1405 cells. Stacking the 84 high-temperature grids gives one 3-D array
# (days, rows, cols), and the mean over the day axis is the whole Cell Statistics tool in one line.
with timed("load 84 daily max-temperature grids"):
	tmax = load("tmax") * 9 / 5 + 32                        # deg F
valid = ~np.isnan(tmax).any(axis=0)                         # land cells with data on all 84 days
with timed("mean high (Cell Statistics)"):
	tmax_mean = np.where(valid, np.nanmean(tmax, axis=0), np.nan)
print(tmax.shape, "->", tmax_mean.shape)
print(f"mean high {np.nanmin(tmax_mean):.0f} to {np.nanmax(tmax_mean):.0f} F")

# Map the average high with the 72 F ("tropical") and 32 F ("snowy") isotherms
fig, ax = plt.subplots(figsize=(8, 4.6))
im = ax.imshow(tmax_mean, extent=EXTENT, cmap="RdYlBu_r", vmin=10, vmax=80, aspect=ASPECT)
ax.contour(LON, LAT, tmax_mean, [72], colors="#b30000", linewidths=1.8)
ax.contour(LON, LAT, tmax_mean, [32], colors="#08306b", linewidths=1.8)
ax.set_title("Average holiday-week high: 72 F (red) and 32 F (blue) isotherms", loc="left")
ax.axis("off")
fig.colorbar(im, ax=ax, shrink=.8, label="Mean daily high, Dec 22-28 (F)")
show(fig, "isotherms.png")

# %% Step 2. Raster math with boolean arrays: how often is it warm, how often is it snow-prone?
# A comparison like (tmax >= 68) gives a True/False grid for every day; averaging over the day axis
# turns those into "share of days". This replaces Con() plus Cell Statistics.
with timed("share of days with a 68-76 F high"):
	p72 = np.where(valid, np.mean((tmax >= 68) & (tmax <= 76), axis=0), np.nan)
del tmax                                                    # free ~280 MB before loading the next stacks
with timed("share of freezing-and-wet days"):
	tmean = load("tmean") * 9 / 5 + 32
	ppt = load("ppt")                                       # mm
	# "snow-prone" proxy: mean temperature at or below freezing AND at least 0.1 inch of precipitation
	p_snow = np.where(valid, np.mean((tmean <= 32) & (ppt >= 2.54), axis=0), np.nan)    # 2.54 mm = 0.1 in
del tmean, ppt
print(f"max chance of a 68-76 F day {np.nanmax(p72):.2f} | max chance of a snow-prone day {np.nanmax(p_snow):.2f}")

# %% Step 3. Sunny: from airport points to a surface
# ASOS reports sky cover in layers (CLR/FEW/SCT/BKN/OVC). A report counts as "sunny" if its cloudiest
# layer is scattered or better. Average that per airport, then interpolate with inverse-distance
# weighting (the 8 nearest stations, power 2). Geostatistical Wizard is the Pro equivalent.
with timed("sunny fraction per station"):
	sky = pd.read_csv(cached(DATA / "iem" / "sky.csv.gz"), dtype=str)
	rank = {"CLR": 0, "SKC": 0, "FEW": 1, "SCT": 2, "BKN": 3, "OVC": 4, "VV": 4}
	sky["worst"] = sky[["skyc1", "skyc2", "skyc3", "skyc4"]].apply(lambda c: c.map(rank)).max(axis=1)   # cloudiest layer
	sky = sky.dropna(subset=["worst"]).assign(lon=lambda d: d.lon.astype(float), lat=lambda d: d.lat.astype(float),
		year=lambda d: d.valid.str[:4], sunny=lambda d: d.worst <= 2, clear=lambda d: d.worst == 0)
	stn = sky.groupby("station").agg(lon=("lon", "first"), lat=("lat", "first"), n=("sunny", "size"),
		years=("year", "nunique"), sunny=("sunny", "mean"), clear=("clear", "mean"))
	stn = stn[(stn.n >= 150) & (stn.years >= 8) & stn.lon.between(-125, -66.5) & stn.lat.between(24, 50)]
print(f"{len(sky):,} sky reports -> {len(stn)} stations kept")

with timed("IDW to the PRISM grid (cKDTree)"):
	sunny, d_nearest = idw(stn, stn.sunny.values, 8, valid)
	dist_km = np.full((H, W), np.nan, "float32")
	dist_km[valid] = d_nearest                              # how far each cell is from a real observation
# Chance of a sunny, 68-76 F day: multiply the two surfaces (assumes sun and temperature are independent)
tropical = sunny * p72
print(f"max tropical score {np.nanmax(tropical):.2f}")

# Top airports (three-letter ASOS codes with a long record), spread out by 4.5 degrees
big = stn[stn.index.str.fullmatch(r"[A-Z]{3}") & (stn.n >= 1500)]
snowy = top_places(big, sample(p_snow, big.lon, big.lat), 7)
tropic = top_places(big, sample(tropical, big.lon, big.lat), 7)
print("snowy:   ", ", ".join(f"{c} {v:.0%}" for c, v in snowy.val.items()))
print("tropical:", ", ".join(f"{c} {v:.0%}" for c, v in tropic.val.items()))

fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
for ax, a, cmap, ttl, pts in [(axs[0], p_snow, "Blues", "Chance of a snow-prone day", snowy),
		(axs[1], tropical, "YlOrRd", "Chance of a sunny 72 F day", tropic)]:
	im = ax.imshow(a, extent=EXTENT, cmap=cmap, vmin=0, vmax=.5, aspect=ASPECT)
	ax.scatter(pts.lon, pts.lat, s=18, c="k")
	for c, r in pts.iterrows():
		ax.annotate(c, (r.lon, r.lat), xytext=(4, 4), textcoords="offset points", fontweight="bold")
	ax.set_title(ttl, loc="left")
	ax.axis("off")
	fig.colorbar(im, ax=ax, shrink=.8, extend="max")
show(fig, "snowy_vs_tropical.png")

# %% Step 4. Snowy: check the proxy against observed snow depth (NWS COOP)
# A snowy holiday follows the usual snow-cover rule: at least 1 inch of snow on the ground on the morning in question.
# Count it from COOP observers on Dec 24-26 mornings (12 years = 36 samples per station),
# interpolate it, and see how well the PRISM freezing-and-wet proxy tracks it.
with timed("snowy-holiday probability per COOP station"):
	coop_dir = DATA / "coop"
	D = pd.read_csv(cached(coop_dir / "coop_snow.csv.gz")).merge(pd.read_csv(coop_dir / "coop_meta.csv"), on="station")
	D["year"] = D.day.str[:4]
	coop = D.groupby("station").agg(name=("name", "first"), state=("state", "first"), lat=("lat", "first"),
		lon=("lon", "first"), elev_m=("elev_m", "first"), n_days=("snowd_in", "size"), n_valid=("snowd_in", "count"),
		years=("year", "nunique"), n_snow=("snowd_in", lambda s: (s >= 1).sum()))
	coop["p_white"] = coop.n_snow / coop.n_valid
	coop["valid_frac"] = coop.n_valid / coop.n_days
	# a missing depth means "not measured" (zeros are reported), so require mostly complete records
	coop = coop[(coop.valid_frac >= .75) & (coop.n_valid >= 24) & (coop.years >= 8)
		& coop.lon.between(-125, -66.5) & coop.lat.between(24, 50)]
print(len(coop), "stations kept")

with timed("IDW to grid, blank cells > 75 km from a station"):
	white, d_coop = idw(coop, coop.p_white.values, 6, valid)
	far = np.zeros((H, W), bool)
	far[valid] = d_coop > 75                                # do not invent snow depth far from any observer
	white[far] = np.nan

# Rank correlation says the proxy orders places well; Minnesota shows where it badly understates
ok = pd.DataFrame({"proxy": sample(p_snow, coop.lon, coop.lat), "obs": coop.p_white.values,
	"state": coop.state.values}).dropna(subset=["proxy"])
mn = ok[ok.state == "MN"]
print(f"proxy vs observed rank correlation {spearmanr(ok.proxy, ok.obs)[0]:.2f}")
print(f"Minnesota median: observed {mn.obs.median():.2f} vs proxy {mn.proxy.median():.2f}")

# Well-spread places with the highest observed chance of snow on the ground
top_white = top_places(coop, coop.p_white.values, 6, sep=3)

fig, ax = plt.subplots(figsize=(8, 4.6))
im = ax.imshow(white, extent=EXTENT, cmap="Blues", vmin=0, vmax=1, aspect=ASPECT)
ax.set_title("Share of Dec 24-26 mornings with >= 1 inch of snow on the ground (COOP)", loc="left", fontsize=10)
ax.axis("off")
fig.colorbar(im, ax=ax, shrink=.8)
show(fig, "snowy_holiday.png")

# %% Step 5. Starting from Alaska: where should an Alaskan go?
# PRISM does not cover Alaska or Hawaii, so for home and Hawaii (and ~20 popular destinations)
# we use airport stations directly. Sun is judged at local midday (11:00-14:59 standard time), and
# because temperature and sky come from the same airport we count days that are BOTH sunny and
# 68-84 F directly, with no independence assumption.
HOME = ["PANC", "PAFA", "PAJN"]
HAWAII = ["PHNL", "PHOG", "PHKO", "PHLI", "PHTO"]
NAME = {"PANC": "Anchorage", "PAFA": "Fairbanks", "PAJN": "Juneau", "PHNL": "Honolulu", "PHOG": "Maui (Kahului)",
	"PHKO": "Kona", "PHLI": "Kauai (Lihue)", "PHTO": "Hilo", "SEA": "Seattle", "PDX": "Portland", "PHX": "Phoenix",
	"TUS": "Tucson", "LAS": "Las Vegas", "LAX": "Los Angeles", "SFO": "San Francisco", "SAN": "San Diego",
	"PSP": "Palm Springs", "DEN": "Denver", "SLC": "Salt Lake City", "MSP": "Minneapolis", "ORD": "Chicago",
	"DFW": "Dallas", "IAH": "Houston", "SAT": "San Antonio", "ATL": "Atlanta", "MIA": "Miami", "MCO": "Orlando",
	"TPA": "Tampa"}
# standard-time offset from UTC in late December, used to find local midday
UTC_OFFSET = {**{s: -9 for s in HOME}, **{s: -10 for s in HAWAII},
	**{s: -8 for s in ["SEA", "PDX", "LAX", "SFO", "SAN", "PSP", "LAS"]},
	**{s: -7 for s in ["PHX", "TUS", "DEN", "SLC"]}, **{s: -6 for s in ["MSP", "ORD", "DFW", "IAH", "SAT"]},
	**{s: -5 for s in ["ATL", "MIA", "MCO", "TPA"]}}

with timed("local-midday sky + daily highs -> destination table"):
	akhi = DATA / "akhi"
	hr = pd.concat([pd.read_csv(cached(akhi / f), dtype=str) for f in ("hourly.csv.gz", "hourly_akhi.csv.gz")])
	dy = pd.concat([pd.read_csv(cached(akhi / f)) for f in ("daily.csv.gz", "daily_akhi.csv.gz")])
	hr["t"] = pd.to_datetime(hr.valid) + pd.to_timedelta(hr.station.map(UTC_OFFSET), unit="h")    # UTC -> local standard
	hr = hr[(hr.t.dt.month == 12) & hr.t.dt.day.between(22, 28) & hr.t.dt.hour.between(11, 14)].copy()   # local 11:00-14:59
	hr["worst"] = hr[["skyc1", "skyc2", "skyc3", "skyc4"]].apply(lambda c: c.map(rank)).max(axis=1)
	hr = hr.dropna(subset=["worst"]).assign(sunny=lambda d: d.worst <= 2, day=lambda d: d.t.dt.strftime("%Y-%m-%d"))
	# a day is "sunny" when at least half its midday reports are scattered cloud or better
	sd = hr.groupby(["station", "day"]).sunny.mean().rename("sun").reset_index().assign(sunny_day=lambda d: d.sun >= .5)
	dy = dy.merge(sd[["station", "day", "sunny_day"]], on=["station", "day"], how="left")

	def summarize(g):
		"""Per-airport mean high, sunny share, and share of days that are both sunny and 68-84 F."""
		ok = g.max_temp_f.notna() & g.sunny_day.notna()
		warm = g.max_temp_f.between(68, 84)
		return pd.Series(dict(mean_high=g.max_temp_f.mean(), sunny=g.sunny_day.dropna().astype(float).mean(),
			p_68_84=warm[g.max_temp_f.notna()].mean(), joint_68_84=(warm & g.sunny_day.eq(True))[ok].mean()))

	dest = dy.groupby("station").apply(summarize).assign(name=lambda d: d.index.map(NAME))
	# the home airport everything is compared with: PANC (Anchorage), PAFA (Fairbanks) or PAJN (Juneau);
	# the walkthrough app sets HOME_CITY from its picker, and a plain run defaults to Anchorage
	HOME_CITY = globals().get("HOME_CITY", "PANC")
	home_name = NAME[HOME_CITY]
	home_high = dest.loc[HOME_CITY, "mean_high"]
	dest["warmer_than_home"] = dest.mean_high - home_high
	dest = dest.sort_values("joint_68_84", ascending=False)
print(dest[["name", "mean_high", "warmer_than_home", "sunny", "joint_68_84"]].round(2).head(10).to_string())
print(f"{home_name} average high Dec 22-28: {home_high:.1f} F")

# "How much warmer than home?" is one line of raster math on the mean-high grid
warmer = np.where(valid, tmax_mean - home_high, np.nan)
print(f"{np.mean(warmer[valid] >= 50):.1%} of lower-48 land averages 50 F or more above {home_name}")

# Destinations compared with the home city (Hawaii in orange)
d6 = dest[~dest.index.isin(HOME)].sort_values("joint_68_84")
y = np.arange(len(d6))
col = ["#d95f02" if s in HAWAII else "#9aa5b1" for s in d6.index]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 7), sharey=True)
axs[0].barh(y, d6.joint_68_84 * 100, color=col)
axs[0].set_yticks(y)
axs[0].set_yticklabels(d6.name)
axs[0].set_xlabel("Days that are sunny with a 68-84 F high (%)")
axs[0].set_title("Chance of a sunny, warm holiday-week day", loc="left")
axs[1].hlines(y, home_high, d6.mean_high, color=".8")
axs[1].scatter(d6.mean_high, y, c=col, zorder=3)
axs[1].axvline(home_high, color="#08306b", ls="--")
axs[1].set_xlabel("Average daily high, Dec 22-28 (F)")
axs[1].set_title(f"{home_name}: {home_high:.0f} F (dashed)", loc="left")
fig.tight_layout()
show(fig, f"from_{home_name.lower()}_destinations.png")

# %% Step 6. Write the layers for ArcGIS Pro
# GeoTIFFs for every grid we made, a GeoJSON of isotherm lines, and CSV tables of the stations.
with timed("write GeoTIFFs, isotherm GeoJSON, CSVs"):
	for name, a in dict(tmax_mean_F=tmax_mean, p_high_68to76F=p72, p_snow_day=p_snow, sunny_idw=sunny,
			tropical_score=tropical, p_snowy_holiday=white, dist_nearest_station_km=dist_km,
			**{f"warmer_than_{home_name.lower()}_F": warmer}).items():
		write_tif(name, a)

	# contour lines every few degrees; the high_F attribute lets Pro highlight 32 F and 72 F
	cs = plt.figure().add_subplot().contour(LON, LAT, tmax_mean, [20, 30, 32, 40, 50, 60, 70, 72, 80])
	plt.close("all")
	feats = [{"type": "Feature", "properties": {"high_F": float(lvl)},
		"geometry": {"type": "LineString", "coordinates": np.round(sg, 4).tolist()}}
		for lvl, segs in zip(cs.levels, cs.allsegs) for sg in segs if len(sg) >= 4]
	(RASTERS / "isotherms_mean_high_F.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))

	stn.to_csv(OUT / "sunny_stations.csv")
	coop.to_csv(OUT / "snowy_holiday_stations.csv", index_label="station")
	dest.to_csv(OUT / "destination_comparison.csv", index_label="station")
	snowy.to_csv(OUT / "top_snowy_airports.csv", index_label="station")
	tropic.to_csv(OUT / "top_tropical_airports.csv", index_label="station")
	top_white.to_csv(OUT / "top_snowy_holiday_places.csv", index_label="station")
print("wrote", sorted(p.name for p in RASTERS.iterdir()))
print("done ->", OUT)
