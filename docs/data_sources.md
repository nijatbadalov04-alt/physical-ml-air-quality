# Data sources

None of the raw data is bundled with this repository (size and licensing). All three sources are
free. No credentials are stored anywhere in this repo; supply your own via the official clients.

---

## 1. AURN observations (DEFRA)

Reference-grade hourly UK air-quality observations. **No API key.**

- Portal: <https://uk-air.defra.gov.uk/>
- Per-site-per-year R data: `https://uk-air.defra.gov.uk/openair/R_data/{SITE}_{YEAR}.RData`
- Site catalogue (lat/lon, type): `https://uk-air.defra.gov.uk/openair/R_data/AURN_metadata.RData`

`src/data/aurn.py` downloads and parses these with the pure-Python `rdata` library. Values are
already in micrograms per cubic metre. The 26 site codes used in the paper are listed in
`scripts/01_download_data.py`.

Expected local layout after `scripts/01_download_data.py`:

```
$AQ_DATA_DIR/raw/aurn/{SITE}_{YEAR}.RData
$AQ_DATA_DIR/raw/aurn/{SITE}.parquet     # parsed hourly table
```

## 2. ERA5 meteorology

Hourly meteorology at each station's exact coordinates, including boundary-layer height.

- **Keyless (used here):** Open-Meteo archive API, `https://archive-api.open-meteo.com/v1/archive`.
  `src/data/era5.py` requests temperature, surface pressure, wind speed/direction, precipitation,
  and boundary-layer height, and derives the u/v wind components.
- **Alternative:** Copernicus Climate Data Store (CDS) ERA5 / ARCO-ERA5. Create a free account at
  <https://cds.climate.copernicus.eu/>, install `cdsapi`, and place your key in `~/.cdsapirc`
  (never commit it).

Expected local layout:

```
$AQ_DATA_DIR/raw/era5/{SITE}.parquet
```

## 3. CAMS European regional forecast (Copernicus ADS)

The regional chemistry-transport forecast used by the hybrid. **Requires a free account.**

- Register: <https://ads.atmosphere.copernicus.eu/>
- Install the client: `pip install cdsapi`, and place your ADS key in `~/.cdsapirc`
  (host `https://ads.atmosphere.copernicus.eu/api`). **Do not commit this file.**
- Dataset: `cams-europe-air-quality-forecasts` (ensemble median), 0.1°, micrograms per cubic
  metre, variables: PM2.5, PM10, nitrate, sulphate, ammonium, secondary inorganic aerosol, dust,
  wildfire/residential PM, organic matter. One NetCDF per 00 UTC initialization; the `time` axis
  is lead hours from initialization. The deployable archive begins 2023-06.

Request template (fill in your own variables/area/dates; this stores no credentials):

```python
import cdsapi
c = cdsapi.Client()
c.retrieve(
    "cams-europe-air-quality-forecasts",
    {
        "model": "ensemble",
        "type": "forecast",
        "variable": ["particulate_matter_2.5um", "particulate_matter_10um", "..."],
        "level": "0",
        "date": "2024-01-01/2024-12-31",
        "leadtime_hour": [str(h) for h in range(0, 73)],
        "time": "00:00",
        "area": [53.8, -2.6, 51.2, 0.2],   # N, W, S, E (UK box)
        "format": "netcdf",
    },
    "cams_2024.nc",
)
```

`src/data/cams.py::extract_cams` reads a folder of these NetCDFs and extracts station cells. It
converts longitude from the 0–360 grid to −180..180 and sorts before nearest-neighbour selection,
so stations just west of the prime meridian resolve to the correct cell.

Expected local layout:

```
$AQ_DATA_DIR/raw/cams/{YYYY-MM-DD}.nc
```

---

`AQ_DATA_DIR` defaults to `./data` (git-ignored). Set it to relocate the cache:

```bash
export AQ_DATA_DIR=/path/to/large/disk/aq-data
```
