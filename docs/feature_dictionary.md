# Feature dictionary

Every feature used in the paper, its source, units, and **leakage classification**:

- **deployable** — available at forecast time in a real deployment (past observations, calendar,
  or a physical forecast issued at or before the origin);
- **oracle** — uses information not available at deployment (future weather, or the
  observation-assimilated reanalysis). Oracle features are used only to build deliberately strong
  reference baselines and are clearly labelled as such; they never enter a deployable model.

## Local autoregressive (source: AURN observations)

| Feature | Definition | Units | Leakage |
|---|---|---|---|
| `y0` | concentration at the origin | µg/m³ | deployable |
| `lag1, lag3, lag6, lag24, lag168` | concentration lagged 1/3/6/24/168 h before origin | µg/m³ | deployable |
| `rm3, rm24` | rolling 3 h / 24 h mean at origin | µg/m³ | deployable |
| `rs24` | rolling 24 h standard deviation at origin | µg/m³ | deployable |

## Calendar (source: deterministic from the target timestamp)

| Feature | Definition | Units | Leakage |
|---|---|---|---|
| `hsin, hcos` | hour-of-day, sine/cosine encoded | — | deployable |
| `dsin, dcos` | day-of-week, sine/cosine encoded | — | deployable |
| `msin, mcos` | month-of-year, sine/cosine encoded | — | deployable |
| `wknd` | weekend indicator for the target hour | {0,1} | deployable |
| `lead` | forecast lead time | h | deployable |

## Meteorology (source: ERA5 / Open-Meteo)

| Feature | Definition | Units | Leakage |
|---|---|---|---|
| `blh_o, ws10_o, u10_o, v10_o, t2m_c_o, sp_hpa_o, tp_mm_o` | boundary-layer height, 10 m wind speed and u/v components, 2 m temperature, surface pressure, precipitation, **at the origin** | m, m/s, m/s, °C, hPa, mm | deployable |
| `blh_t, ws10_t, ... , tp_mm_t` | the same variables **at the target hour** | as above | **oracle** (future weather; used only by the XGBoost(+wx) reference baseline) |

## Physical forecast (source: CAMS European regional forecast, init ≤ origin)

| Feature | Definition | Units | Leakage |
|---|---|---|---|
| `cams_pm2p5` | CAMS PM2.5 forecast valid at the target hour | µg/m³ | deployable |
| `cams_pm10` | CAMS PM10 forecast | µg/m³ | deployable |
| `cams_no3, cams_so4, cams_nh4` | nitrate, sulphate, ammonium aerosol | µg/m³ | deployable |
| `cams_sia` | secondary inorganic aerosol | µg/m³ | deployable |
| `cams_dust` | mineral dust | µg/m³ | deployable |
| `cams_pm_wildfire` | wildfire/residential PM contribution | µg/m³ | deployable |
| `cams_om` | organic matter | µg/m³ | deployable |

CAMS variables are *forecasts* issued at the 00 UTC initialization at or before the origin and
valid at the target hour, so they carry no future observed information.

## Spatial / upwind (source: AURN network, observations up to the origin)

| Feature | Definition | Units | Leakage |
|---|---|---|---|
| `upwind_pm25` | wind-direction-selected upwind station PM2.5 at the origin | µg/m³ | deployable |
| `region_mean_pm25` | regional-mean PM2.5 across network stations at the origin | µg/m³ | deployable |

## Labels and regimes

| Item | Definition | Leakage |
|---|---|---|
| episode threshold | per-station 90th percentile of observed concentration, fixed on the **calibration** split | deployable (calibration-only) |
| episode regime (MM-CP 4-D) | high-concentration / stagnation indicator from origin-only meteorology and lookback | deployable |
| CAMS reanalysis | observation-assimilated CAMS composition | **oracle** (never a deployable input) |
