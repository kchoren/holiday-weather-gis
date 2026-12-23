# Where should you go for the Holidays (statistically speaking)

Using climate data to pick the perfect vacation spot: a talk for GIS users in Anchorage, Fairbanks and Juneau
about finding a snowy or tropical holiday in the lower 48 or Hawaii.

## The web page

`docs/` is a static copy of the interactive walkthrough. It shows saved output for each step, next to a map of
the stations, daily grids and result layers. It needs no server, only a browser with internet access
(for Leaflet and the basemap). It can also be accessed here: <https://kchoren.github.io/holiday-weather-gis/>.

To publish it, open the repository's **Settings > Pages**, choose **Deploy from a branch**, then `main` and `/docs`.

To preview it on your own computer (opening the file directly will not work):

```
python -m http.server --directory docs 8000
```

Then browse to <http://localhost:8000>.

## Running the code

The downloaded data is not in the repository. It needs Python with `numpy pandas scipy matplotlib pillow rasterio contourpy`.

| File | What it does |
|---|---|
| `pull_holiday_data.py` | Downloads the data into `holiday_data/` (about 15 minutes) |
| `build_holiday_layers.py` | Runs the whole analysis and writes rasters, tables and charts |
| `walkthrough.py` | Step-by-step version in the terminal |
| `walkthrough_app.py` | Step-by-step version in the browser, running the code live |
| `export_site.py` | Rebuilds `docs/data/` for the web page |

The download script has not been tested from an empty folder.

## Data sources

- [PRISM Climate Group, Oregon State University](https://prism.oregonstate.edu/): daily 4-km temperature and precipitation grids
- [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/): airport (ASOS) weather and COOP snow depth
- NWS Cooperative Observer Program: snow observations
- Basemap: [USGS The National Map](https://www.usgs.gov/programs/national-geospatial-program/national-map), Imagery Only
- State outlines: [U.S. Census Bureau cartographic boundaries](https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html), 2023, 1:5,000,000

All figures cover December 22-28, 2014-2025.

PRISM's [terms of use](https://prism.oregonstate.edu/terms/) allow its data and map graphics to be freely reproduced and
distributed with credit:

- Data: PRISM Group, Oregon State University, https://prism.oregonstate.edu, accessed 17 Dec 2026.
- Maps: Copyright ©2026, PRISM Group, Oregon State University, https://prism.oregonstate.edu, map created 22 Dec 2026.

Update these dates, here and in `docs/index.html`, after downloading data or rebuilding the maps.
