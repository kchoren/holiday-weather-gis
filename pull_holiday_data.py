"""Download the data behind the holiday weather talk into holiday_data/.

This is shown in the talk but not run live: a full pull takes about 15 minutes.
Every step skips files that already exist, so it is safe to re-run after a failure.
build_holiday_layers.py reads the cache this script writes.

Sources:
  PRISM Climate Group, Oregon State University   daily 4-km grids (tmax, tmean, ppt)
  Iowa Environmental Mesonet (IEM), Iowa State   ASOS airport sky cover and temperature, COOP snow depth

Both services ask for polite use: PRISM blocks a file downloaded twice in 24 hours,
and IEM answers HTTP 429 (too many requests) when hit too fast.
"""
import io
import json
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

DATA = Path(__file__).resolve().parent / "holiday_data"
YEARS = range(2014, 2026)       # 12 holiday weeks
DAYS = range(22, 29)            # Dec 22-28 -> 84 days per cell
STATES = ("AL AZ AR CA CO CT DE FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR "
	"PA RI SC SD TN TX UT VT VA WA WV WI WY").split()

# Airports for the "where should an Alaskan go" table
HOME = ["PANC", "PAFA", "PAJN"]                                         # Anchorage, Fairbanks, Juneau
HAWAII = ["PHNL", "PHOG", "PHKO", "PHLI", "PHTO"]                        # Honolulu, Maui, Kona, Kauai, Hilo
MENU = ["SEA", "PDX", "PHX", "TUS", "LAS", "LAX", "SFO", "SAN", "PSP", "DEN",
	"SLC", "MSP", "ORD", "DFW", "IAH", "SAT", "ATL", "MIA", "MCO", "TPA"]
MENU_NETWORKS = ["WA", "OR", "AZ", "NV", "CA", "CO", "UT", "MN", "IL", "TX", "GA", "FL"]


def have(path):
	"""True if the file is already cached, compressed (.csv.gz) or unzipped (.csv)."""
	path = Path(path)
	return path.exists() or path.with_suffix("").exists()


@contextmanager
def timed(label):
	"""Print how long a step took."""
	t = time.perf_counter()
	yield
	print(f"[{time.perf_counter() - t:7.1f} s] {label}")


def fetch(url, tries=4):
	"""Download a URL as text, retrying; wait much longer after a 429 so the server lets us back in."""
	for k in range(tries):
		try:
			return urllib.request.urlopen(url, timeout=180).read().decode()
		except Exception as e:
			if k == tries - 1:
				raise
			time.sleep(20 if "429" in str(e) else 3)


# ---------------------------------------------------------------- PRISM daily grids
def get_prism(job):
	"""Download one PRISM daily grid and cache it as a compact NumPy array."""
	var, y, d = job
	out = DATA / "prism" / f"{var}_{y}12{d}.npy"
	if out.exists():
		return
	# the service returns a zip holding a GeoTIFF; read it from memory, then through a temp file for rasterio
	url = f"https://services.nacse.org/prism/data/get/us/4km/{var}/{y}12{d}"
	z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=120).read()))
	tif = DATA / "prism" / f"_tmp_{var}_{y}{d}.tif"
	tif.write_bytes(z.read([n for n in z.namelist() if n.endswith(".tif")][0]))
	with rasterio.open(tif) as s:
		a = s.read(1).astype("float32")
		a[a < -9000] = np.nan                   # PRISM's nodata (ocean) becomes NaN
	tif.unlink()
	# store value x100 as int16 (about 1.7 MB per grid instead of 3.5 MB); -32768 marks no data
	np.save(out, np.where(np.isnan(a), -32768, np.round(a * 100)).astype("int16"))
	time.sleep(1)                               # be polite: one file per second per thread


def pull_prism():
	jobs = [(v, y, d) for y in YEARS for d in DAYS for v in ("tmax", "tmean", "ppt")]       # 252 grids
	with ThreadPoolExecutor(2) as ex:           # two threads: faster, still gentle on the server
		list(ex.map(get_prism, jobs))


# ---------------------------------------------------------------- ASOS sky cover, whole lower 48
def get_sky(job):
	"""One day of ASOS sky-cover reports for every airport in the lower 48."""
	y, d = job
	q = [("data", f"skyc{i}") for i in (1, 2, 3, 4)] + [("latlon", "yes"), ("format", "onlycomma"), ("tz", "UTC"), ("missing", "empty"),
		("year1", y), ("month1", 12), ("day1", d), ("hour1", 18), ("minute1", 0),         # 18-21 UTC = daytime across the lower 48
		("year2", y), ("month2", 12), ("day2", d), ("hour2", 22), ("minute2", 0)]
	q += [("network", f"{s}_ASOS") for s in STATES]                                      # one ASOS network per state
	url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?" + urllib.parse.urlencode(q)
	return pd.read_csv(io.StringIO(fetch(url)), dtype=str)


def pull_sky():
	out = DATA / "iem" / "sky.csv.gz"
	if have(out):
		return
	with ThreadPoolExecutor(3) as ex:
		parts = list(ex.map(get_sky, [(y, d) for y in YEARS for d in DAYS]))               # 84 day-requests
	pd.concat(parts).to_csv(out, index=False)


# ---------------------------------------------------------------- COOP snow depth (observed snowy holiday)
def coop_meta(state):
	"""Station names and locations for one state's COOP network."""
	url = f"https://mesonet.agron.iastate.edu/geojson/network/{state}_COOP.geojson"
	return [dict(station=f["id"], name=f["properties"]["sname"], state=f["properties"]["state"],
		elev_m=f["properties"]["elevation"], lon=f["geometry"]["coordinates"][0], lat=f["geometry"]["coordinates"][1])
		for f in json.loads(fetch(url))["features"]]


def coop_days(job):
	"""Daily snow depth for one state and one year, Dec 24-26."""
	s, y = job
	q = urllib.parse.urlencode(dict(network=f"{s}_COOP", sts=f"{y}-12-24", ets=f"{y}-12-26", format="csv"))
	return pd.read_csv(io.StringIO(fetch("https://mesonet.agron.iastate.edu/cgi-bin/request/daily.py?" + q)),
		usecols=["station", "day", "snow_in", "snowd_in", "precip_in"], na_values=["None"])


def pull_coop():
	folder = DATA / "coop"
	if have(folder / "coop_snow.csv.gz"):
		return
	with ThreadPoolExecutor(2) as ex:
		pd.DataFrame([r for rs in ex.map(coop_meta, STATES) for r in rs]).to_csv(folder / "coop_meta.csv", index=False)
		pd.concat(ex.map(coop_days, [(s, y) for s in STATES for y in YEARS])).to_csv(folder / "coop_snow.csv.gz", index=False)   # 576 requests


# ---------------------------------------------------------------- airports for the Alaska comparison
def pull_airports(ids, networks, suffix):
	"""Hourly sky + temperature and daily summaries for a short list of airports."""
	def hourly(y):
		# all hours Dec 21-29 UTC; build_holiday_layers.py filters to local midday later
		q = [("data", "tmpf")] + [("data", f"skyc{i}") for i in (1, 2, 3, 4)] + [("latlon", "yes"), ("format", "onlycomma"),
			("tz", "UTC"), ("missing", "empty"), ("year1", y), ("month1", 12), ("day1", 21), ("hour1", 0), ("minute1", 0),
			("year2", y), ("month2", 12), ("day2", 30), ("hour2", 0), ("minute2", 0)]
		url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?" + urllib.parse.urlencode(q + [("station", s) for s in ids])
		return pd.read_csv(io.StringIO(fetch(url)), dtype=str)

	def daily(job):
		n, y = job
		url = "https://mesonet.agron.iastate.edu/cgi-bin/request/daily.py?" + urllib.parse.urlencode(
			dict(network=n, sts=f"{y}-12-22", ets=f"{y}-12-28", format="csv"))
		df = pd.read_csv(io.StringIO(fetch(url)), na_values=["None"],
			usecols=["station", "day", "max_temp_f", "min_temp_f", "precip_in", "snow_in", "snowd_in"])
		return df[df.station.isin(ids)]                  # the request returns the whole network; keep our airports

	with ThreadPoolExecutor(2) as ex:
		pd.concat(ex.map(hourly, YEARS)).to_csv(DATA / "akhi" / f"hourly{suffix}.csv.gz", index=False)
		pd.concat(ex.map(daily, [(n, y) for n in networks for y in YEARS])).to_csv(DATA / "akhi" / f"daily{suffix}.csv.gz", index=False)


def pull_all_airports():
	if have(DATA / "akhi" / "daily_akhi.csv.gz"):
		return
	# Gotcha: IEM lists Alaska and Hawaii airports under four-letter codes (PANC, PHNL)
	# but lower-48 airports under three letters (SEA, MIA), and each lives in its own state network
	pull_airports(MENU, [f"{s}_ASOS" for s in MENU_NETWORKS], "")
	pull_airports(HOME + HAWAII, ["AK_ASOS", "HI_ASOS"], "_akhi")


if __name__ == "__main__":
	for sub in ("prism", "iem", "coop", "akhi"):
		(DATA / sub).mkdir(parents=True, exist_ok=True)
	with timed("PRISM: 252 daily grids"):
		pull_prism()
	with timed("IEM: ASOS sky cover, 84 day-requests"):
		pull_sky()
	with timed("IEM: COOP station list + 576 state-year requests"):
		pull_coop()
	with timed("IEM: airports (lower 48, then Alaska and Hawaii)"):
		pull_all_airports()
	print("cache ready in", DATA)
