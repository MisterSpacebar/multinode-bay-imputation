# Virginia Key (VAKF1) Historical Meteorological Observations, 2020–2025

**Dataset documentation and initial quality audit**  
**Station:** VAKF1 / NOAA water-level station 8723214 — Virginia Key, Florida  
**Source:** NOAA National Data Buoy Center (NDBC), historical *standard meteorological* observations  
**Files documented:** `vakf1h2020.txt` through `vakf1h2025.txt` (six original annual text exports)  
**Documentation prepared:** November 2026  
**Status:** Historical observations, not a live feed or a verified operational forecasting product.

> **Key finding:** These six files supply a useful, high-frequency **coastal wind and weather reference**, including 2025 conditions relevant to North Biscayne Bay. They **do not contain usable tide/water-level or rainfall observations**; the corresponding tide field is missing throughout, and there is no precipitation column. Do not confuse this station's archive with a local North Biscayne Bay water-quality station.

## 1. Dataset identification and provenance

| Item | Description |
|---|---|
| Station name | Virginia Key, Florida |
| NDBC station identifier | `VAKF1` |
| NOAA NOS station identifier | `8723214` |
| Owning/maintaining agency | NOAA National Ocean Service (NOS) |
| Data distribution | NOAA National Data Buoy Center (NDBC) historical standard-meteorological archive |
| Reported station coordinates | **25.731° N, 80.162° W** (approximate station-page precision) |
| Setting | Fixed coastal monitoring site at Virginia Key, southeastern Miami-Dade County, Florida |
| Historical years in this local copy | **2020, 2021, 2022, 2023, 2024 and 2025** |
| Time zone of raw observations | **UTC**, not Miami local time |
| Predominant observation interval | **6 minutes**, with real outages and omissions |
| Raw format | Whitespace-delimited plain text; two comment/header lines followed by numeric records |
| Intended project role | External **coastal meteorological covariate** for observed-only Biscayne Bay dissolved-oxygen/hypoxia analyses |

The current NOAA station page lists site elevation **1.7 m above mean sea level**, anemometer height **10.2 m above site elevation**, air-temperature sensor height **5 m above site elevation**, barometer elevation **4.5 m above mean sea level**, and sea-temperature sensor depth **1.8 m below MLLW**. These are *current published station metadata*, not a guarantee that every instrument or exposure was identical during 2020–2025. Verify any historical instrumentation or relocation details separately when estimating long-term trends.

**Authoritative references:**

- [NDBC VAKF1 station history and historical downloads](https://www.ndbc.noaa.gov/station_history.php?station=vakf1)
- [NDBC VAKF1 station page and equipment details](https://www.ndbc.noaa.gov/station_page.php?station=vakf1)
- [NDBC measurement descriptions, units and missing-value conventions](https://www.ndbc.noaa.gov/faq/measdes.shtml)
- [NOAA CO-OPS / NOS Virginia Key station 8723214](https://tidesandcurrents.noaa.gov/stationhome.html?id=8723214) — **separate source for actual water-level observations**

### Recommended attribution

> National Oceanic and Atmospheric Administration (NOAA), National Ocean Service (NOS), observations distributed by the National Data Buoy Center (NDBC). *Station VAKF1 (8723214), Virginia Key, Florida: historical standard meteorological observations, 2020–2025.* NDBC Station History: https://www.ndbc.noaa.gov/station_history.php?station=vakf1. Download/access date: **[enter original download date]**.

The source files do not record the download date, the real-time receipt timestamp, or the original public-release timestamp for each reading. Store download dates separately in your data manifest.

## 2. File inventory and observational coverage

Each file is an individual calendar year in UTC. The six inspected files have consistent **18-column headers** and, together, contain **517,874 reported rows**. No duplicate or invalid timestamps were found in the uploaded copies.

| Filename | Rows | Nominal 6-min timestamps present | Valid wind speed among reported rows | Valid air temperature among reported rows | Longest interval without a row |
|---|---:|---:|---:|---:|---:|
| `vakf1h2020.txt` | 86,899 | 98.93% | 91.09% | 95.53% | 20.0 h |
| `vakf1h2021.txt` | 82,176 | 93.81% | 99.30% | 99.44% | **288.2 h** |
| `vakf1h2022.txt` | 86,997 | 99.31% | 98.95% | 84.10% | 23.5 h |
| `vakf1h2023.txt` | 87,353 | 99.72% | 98.33% | 93.68% | 5.8 h |
| `vakf1h2024.txt` | 87,365 | 99.46% | 98.58% | 82.01% | 9.5 h |
| `vakf1h2025.txt` | 87,084 | 99.41% | 95.39% | 73.73% | 15.5 h |
| **Total** | **517,874** | — | — | — | — |

**How to read these percentages:**

1. **Nominal timestamps present** divides the number of unique reported records by the theoretical number of UTC six-minute slots in that year (87,840 for a leap year; 87,600 otherwise).
2. **Valid wind speed / air temperature** describes how many *existing rows* carry a non-sentinel value for that variable. It is **not** the percent of all theoretically possible observations. A year can have missing time slots *and* missing values within rows.
3. **Longest interval without a row** comes from the gap between consecutive archived timestamps. It does not count runs where rows exist but wind or another variable is encoded as missing.
4. These figures are an audit of the **six uploaded copies**, not a certification of official NOAA measurement quality, sensor health, or continuous station operation.

**Important data gap:** The longest interruption spans approximately **2021-01-27 14:48 UTC to 2021-02-08 15:00 UTC** (about 12 days). Any interpolation across that outage would be scientifically unjustified without an independent source.

For the **June–September 2025** period, important to the local water-quality work, the archived wind speed is especially complete. After conversion to `America/New_York` calendar days, **121 of 122 days** have at least **90%** of nominal six-minute wind-speed readings: June 30/30, July 31/31, August 31/31, and September 29/30. The remaining September day still has observations but misses that chosen daily coverage threshold. This does **not** establish when the archived values first became publicly available.

## 3. Raw file structure

Both header lines start with `#` and **must not be parsed as observations**:

```text
#YY  MM DD hh mm WDIR WSPD GST  WVHT   DPD   APD MWD   PRES  ATMP  WTMP  DEWP  VIS  TIDE
#yr  mo dy hr mn degT m/s  m/s     m   sec   sec degT   hPa  degC  degC  degC   mi    ft
2025 01 01 00 00 174  4.7  5.6 99.00 99.00 99.00 999 1014.9  24.4  24.0 999.0 99.0 99.00
```

The example is the **first observation in the uploaded 2025 file**. It says that, at **2025-01-01 00:00 UTC** (19:00 EST on December 31, 2024), the reported wind came **from 174° true**, with wind speed **4.7 m/s** and gust **5.6 m/s**, pressure **1014.9 hPa**, air temperature **24.4°C**, and water temperature **24.0°C**. The wave, dew-point, visibility, and tide placeholders are missing data—not real values.

Despite filenames containing `h`, the observations in these files are **predominantly every six minutes**, **not one row per hour**. Determine cadence from timestamps rather than filenames.

### Column dictionary

| Column | Meaning | Units | Historical missing sentinel in these files | Status/use in this six-file collection |
|---|---|---|---|---|
| `YY` | Four-digit observation year | year | — | Timestamp part |
| `MM` | Observation month | 1–12 | — | Timestamp part |
| `DD` | Observation day | 1–31 | — | Timestamp part |
| `hh` | Hour of observation | 0–23, **UTC** | — | Timestamp part |
| `mm` | Minute | 0–59 | — | Timestamp part |
| `WDIR` | Direction **from which** wind blows, clockwise from true north | degrees true | `999` | **Useful**; circular direction; `360` represents north |
| `WSPD` | Reported wind speed | m/s | `99.0` | **Useful**; primary coastal wind predictor |
| `GST` | Reported wind gust | m/s | `99.0` | **Useful**; short-term high-wind indicator |
| `WVHT` | Significant wave height | m | `99.00` | **Entirely missing** in all six files |
| `DPD` | Dominant wave period | seconds | `99.00` | **Entirely missing** |
| `APD` | Average wave period | seconds | `99.00` | **Entirely missing** |
| `MWD` | Mean wave direction | degrees true | `999` | **Entirely missing** |
| `PRES` | Sea-level atmospheric pressure, as reported in NDBC standard met | hPa | `9999.0` | **Useful** weather covariate; audit pressure outliers |
| `ATMP` | Air temperature | °C | `999.0` | **Useful** but appreciably incomplete in some years |
| `WTMP` | Water temperature at station sensor | °C | `999.0` | **Useful coastal reference**, **not** temperature at a North Bay DO station |
| `DEWP` | Dew-point temperature | °C | `999.0` | **Entirely missing** |
| `VIS` | Visibility | file header: `mi` | `99.0` | **Entirely missing**; generic NDBC documentation commonly specifies `nmi`, so do not infer a conversion from these absent values |
| `TIDE` | Water level / tidal field in NDBC standard met format | ft | `99.00` | **Entirely missing**; retrieve true water levels separately from NOAA CO-OPS |

The missing-value sentinels depend on the **field**, rather than being a single universal number. Preserve the original raw records; convert sentinels to `NaN` in a processed copy. In particular:

- `WSPD = 0.0` is a valid calm-wind measurement; it is **not missing**.
- `WDIR = 360` is a northward compass bearing (equivalent to `0°` for trigonometry), **not** the `999` sentinel.
- A wind direction during near-calm conditions can have little practical meaning. Do not treat an arbitrary calm direction as a strong directional signal.
- `PRES = 9999.0`, `ATMP = 999.0`, and `WVHT = 99.00` are missing, **not extreme physical measurements**.
- NDBC archives contain historical post-processed data; field-specific range and consistency screening is still appropriate for local modeling.

## 4. Interpretation for the North Biscayne Bay project

This dataset provides an **external coastal meteorological boundary/driver**, not a direct oxygen measurement. Its most immediately useful variables are:

| Potential feature | Suggested derivation | Scientific use / limitation |
|---|---|---|
| Daily mean wind speed | Mean valid `WSPD` over local calendar day | General wind forcing; does not resolve within-day gusts |
| Daily maximum gust | Maximum valid `GST` | Possible storm/mixing episodes; verify actual valid coverage |
| Wind vector components | Convert **from** direction and speed to zonal/meridional components | Retains wind orientation without invalid arithmetic averaging of angles |
| Wind speed squared | `WSPD ** 2` aggregated within day | Simple stress-like proxy; **not** physically calibrated wind stress |
| Daily mean air temperature | Mean valid `ATMP` | Atmospheric heating proxy, but coverage varies by year |
| Daily mean coastal water temperature | Mean valid `WTMP` | Offshore/coastal comparison; **do not** replace instrument-specific bay or canal temperature |
| Mean pressure and pressure change | Summary of valid `PRES` | Synoptic variability / front passage proxy |

**Physical interpretation is conditional.** Wind can contribute to aeration, vertical mixing, and transport, but the sign and magnitude of its relationship with dissolved oxygen depend on local depth, stratification, river/canal discharge, wind direction, and exchange restrictions. Virginia Key is not the same water body or microclimate as a North Miami interior canal. Retain `source_station = VAKF1` and treat these features as **regional proxy observations** until tested against local measurements.

For the hypoxia onset analysis, a clean ablation order is:

1. **Observed DO-only logistic reference** (existing baseline).
2. DO + **time-valid** Virginia Key wind speed and optionally vector components.
3. Add lagged MIA rainfall as a **separate source**, using explicit availability assumptions.
4. Only later add **station-specific local water level** or **Virginia Key coastal tide** as clearly distinguished hydrodynamic drivers.

Do **not** expect an older VAKF1 archive to create new independent oxygen-onset events; it adds covariate history, not more DO outcomes. Your current 2026 DO analysis also cannot use these files as 2026 measured winds without downloading the 2026 archive.

## 5. Quality-assurance and temporal processing rules

### Raw preservation

Keep these exact `.txt` files **immutable**. Save any cleaned data and aggregate outputs to a separate directory and record their transformation code/configuration. Retain source filename, year, station ID, raw timestamp, missing flags and audit counts. See the SHA-256 fingerprints at the end of this document.

### Time zone and daily boundaries

All `YY MM DD hh mm` timestamps are **UTC**. Local day-level dissolved-oxygen targets use **`America/New_York`**; convert observations to that zone *before* grouping into daily wind features. This causes some local dates to contain 230 or 250 nominal six-minute slots on daylight-saving change days, rather than 240. Do not shift the raw timestamps manually by a fixed -5 or -4 hours.

At the beginning/end of an annual UTC file, a Miami local day may span **two different annual files**. For continuous aggregation, concatenate all six annual files in UTC **before** resampling into local days.

### Observation coverage

Use independent `n_valid` and coverage metrics for `WSPD`, `GST`, `WDIR`, `ATMP`, `PRES`, and `WTMP`. The number of rows present is not sufficient. For a nominal six-minute grid, compute:

`coverage = valid_measurements / expected_six_minute_slots_in_local_day`

A practical initial gate for daily wind features is **90%**; for sensitivity testing, also report results under **95%**. The threshold is an analyst choice, not an official NOAA validity guarantee. Leave days below threshold missing rather than interpolating long gaps. Require the appropriate wind direction value when computing wind vectors.

### Basic QC recommendations

- Parse as whitespace-delimited; skip both lines beginning `#`; require the expected columns or fail with a schema error.
- Parse timestamps in UTC; verify they are valid, unique, and chronologically increasing. The audited copies had **zero duplicate timestamps**.
- Replace all field-specific sentinels before computing averages, percentiles, maxima, or derived quantities.
- Verify physically plausible values separately for each variable; flag suspicious wind/gust, temperature and pressure jumps for review rather than silently clipping valid storms.
- Do not average directional angles directly: `359°` and `1°` should average toward **north**, not 180°.
- Inspect major outages, especially the ~12-day early-2021 gap and incomplete wind periods in early 2025.
- Distinguish **absent timestamps**, **present rows with missing wind**, and **observations flagged as suspect**. None can be treated as zero wind.
- Because daily station temperature sensors have different missingness than wind, avoid requiring every meteorological field for a **wind-only** model.

### Forecast-time availability: important limitation

A timestamp in this historical archive says **when the measurement was observed**, not when NOAA first transmitted, published or archived it. NDBC describes historical files as post-processed; they do not encode per-observation public release times. Accordingly:

- For **descriptive analysis**, align the observation timestamp to environmental outcomes and label the result retrospective.
- For **strict retrospective forecasting**, issue-date features must be limited to data known by that issue time. Observation end time alone is necessary but may not be sufficient: publication/ingest latency must also be considered.
- **Do not fabricate** `wind_available_at_utc` and report it as verified. If an assumed delay is used, call it a **scenario/sensitivity assumption** with an explicit provenance flag. The existing `trustworthy.time_valid_forcing` interface requires source availability timestamps; raw VAKF1 history by itself cannot supply verified values for that field.
- For realistic historical replay, use source ingest timestamps when obtainable or explicitly compare conservative fixed-lag scenarios against models using no wind. A 1-day lag does not automatically prove data was available by issuance.

## 6. Minimal Python loading example

This snippet reads the **raw files without overwriting them**, interprets the file-specific missing codes, and derives correctly signed *wind-toward* vector components. It does not assume a publication time or create operational forcing metadata.

```python
from pathlib import Path
import numpy as np
import pandas as pd

COLUMNS = (
    "YY MM DD hh mm WDIR WSPD GST WVHT DPD APD MWD "
    "PRES ATMP WTMP DEWP VIS TIDE"
).split()
MISSING = {
    "WDIR": 999, "WSPD": 99.0, "GST": 99.0,
    "WVHT": 99.00, "DPD": 99.00, "APD": 99.00,
    "MWD": 999, "PRES": 9999.0,
    "ATMP": 999.0, "WTMP": 999.0, "DEWP": 999.0,
    "VIS": 99.0, "TIDE": 99.00,
}

files = sorted(Path("water_data/virginia_key").glob("vakf1h20*.txt"))
parts = []
for path in files:
    frame = pd.read_csv(
        path, sep=r"\s+", comment="#", header=None, names=COLUMNS
    )
    frame["source_file"] = path.name
    parts.append(frame)
raw = pd.concat(parts, ignore_index=True)

for column, sentinel in MISSING.items():
    raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw.loc[raw[column].eq(sentinel), column] = np.nan

raw["timestamp_utc"] = pd.to_datetime(
    raw[["YY", "MM", "DD", "hh", "mm"]].rename(columns={
        "YY": "year", "MM": "month", "DD": "day",
        "hh": "hour", "mm": "minute"
    }), utc=True, errors="raise"
)
raw = raw.sort_values("timestamp_utc")
assert raw["timestamp_utc"].is_unique

# Meteorological FROM-direction --> wind movement TO components.
theta = np.deg2rad(raw["WDIR"] % 360)
raw["wind_u_east_mps"] = -raw["WSPD"] * np.sin(theta)
raw["wind_v_north_mps"] = -raw["WSPD"] * np.cos(theta)

# Resample in local time, with a distinct validity count for wind speed.
local = raw.set_index("timestamp_utc").tz_convert("America/New_York")
daily = local.resample("D").agg(
    wind_mps_mean=("WSPD", "mean"),
    wind_mps_max=("WSPD", "max"),
    gust_mps_max=("GST", "max"),
    wind_u_mean=("wind_u_east_mps", "mean"),
    wind_v_mean=("wind_v_north_mps", "mean"),
    wind_valid_n=("WSPD", "count"),
    air_temp_c_mean=("ATMP", "mean"),
    water_temp_c_mean=("WTMP", "mean"),
    pressure_hpa_mean=("PRES", "mean"),
)
# DST-aware number of expected six-minute observations in each local day.
next_midnight = daily.index + pd.DateOffset(days=1)
daily["wind_expected_n"] = (
    (next_midnight - daily.index) / pd.Timedelta(minutes=6)
).astype(int)
daily["wind_coverage"] = (
    daily["wind_valid_n"] / daily["wind_expected_n"]
)
daily.loc[daily["wind_coverage"] < 0.90,
          ["wind_mps_mean", "wind_u_mean", "wind_v_mean"]] = np.nan

# Keep a local calendar date and provenance for later joining to DO targets.
daily["date_local"] = daily.index.date
print(daily.head())
```

**Important:** This code is an illustrative loader. It does not replace a versioned QA pipeline, validate exact sensor acquisition intervals, reconstruct NOAA ingest times, or turn `TIDE = 99.00` into water-level observations. If an instrument reports irregular samples, a simple arithmetic daily mean weights each *record*, not the elapsed duration between observations; prefer explicit time weighting if irregular intervals become significant.

## 7. Recommended normalized outputs and naming

Prefer keeping three different data layers:

```text
water_data/
  virginia_key/
    VAKF1_2020-2025_README.md       # this documentation
    vakf1h2020.txt                  # raw, immutable
    vakf1h2021.txt
    vakf1h2022.txt
    vakf1h2023.txt
    vakf1h2024.txt
    vakf1h2025.txt

processed_weather/                  # generated; do not overwrite raw files
  vakf1_6min_cleaned.csv            # UTC timestamp, one row per source record
  vakf1_daily_local.csv             # Miami local day, metric summaries + coverage
  vakf1_qc_summary.csv              # by-year/month missingness and gaps
```

Useful normalized columns in the daily export include:

`date_local`, `station_id`, `source_id`, `wind_mps_mean`, `gust_mps_max`, `wind_u_mean`, `wind_v_mean`, `air_temp_c_mean`, `water_temp_c_mean`, `pressure_hpa_mean`, `wind_valid_n`, `wind_expected_n`, `wind_coverage`, `observed_start_utc`, `observed_end_utc`, `available_at_utc`, and `availability_basis`.

Set `available_at_utc` to **missing** unless its value is actually known or a separately documented *assumed* timestamp. Store the assumption in `availability_basis`, never disguise it as observed metadata. A separate feature-building step can later map this coastal record to Bay stations as a **regional forcing source**, without conflating VAKF1 with a water-quality sensor node.

## 8. Known limitations / what these files cannot answer

1. **No dissolved oxygen, salinity, or chlorophyll** in the uploaded standard meteorological records. Oxygen and salinity come from other instruments/datasets.
2. **No rainfall column.** Continue using a separately sourced MIA rainfall series with its own provenance and temporal assumptions.
3. **No usable TIDE data in these six files.** The archived `TIDE` entry is `99.00` in **100%** of records. For measured water levels, retrieve separate NOAA CO-OPS water-level products and document their vertical datum and timestamps.
4. **No wave metrics in the archive copies.** `WVHT`, `DPD`, `APD`, and `MWD` are all missing in every row.
5. **No 2026 winds.** The historical data end in 2025; do not extend them into the 2026 oxygen dataset by carrying forward values or averaging previous years.
6. **Regional rather than local representation.** Conditions over Virginia Key may differ from conditions along the 135th Street canal, upper Bay, and inland residential waterways. This is an empirical modeling limitation, not a reason to merge the sites.
7. **Timestamp is not release time.** These annual archives are not a real-time audit trail; strict operational timing requires more provenance.
8. **Historical instrument continuity is not established by these files.** Station ID and today’s site specifications do not guarantee unchanged sensor elevation, calibration, exposure, or instrument type during all six years.
9. **Missingness is variable-specific.** For example, `ATMP` is populated in only 73.73% of rows in 2025 even while wind speed is populated in 95.39%. Build feature-specific QC rather than dropping every row where any field is absent.
10. **Sampling interval is nominal, not guaranteed.** Gaps and irregular observations occur; report the denominator and threshold used for each aggregation.

## 9. Reproducibility fingerprints (SHA-256)

The following checksums identify the exact **uploaded text-file contents** audited for this README. If a local file has a different checksum, treat it as a new revision and rerun the audit. Checksums do not imply that NOAA certified the content.

```text
e51a8965bd42b37138c16e6d597d7e8b0c4ab863af2badc51e60540c1e0b1150  vakf1h2020.txt
d66c313ef582b833be377c5241c48adfb39358a642e84b802382927a65eaf91b  vakf1h2021.txt
82fbd9b40fd1da06311ead1c1bb29789c3e8746f879b63b429828b583b78e317  vakf1h2022.txt
5bce9f2e370ed85eaf5737b888f68b1b42b3ea33017f7b7526884b3d95f43f86  vakf1h2023.txt
15fa319665eb040eb6d49bd380266d0b1eff71866642d0e642925ab9ff005626  vakf1h2024.txt
8de33edeeea51e929ed1b58bbe1212531640f7dbe06442de858c587f8669b3d0  vakf1h2025.txt
```

---

**Dataset steward note:** Use these data first to test whether *measured coastal wind speed and direction* explain low-oxygen regime transitions beyond the existing DO-only historical baseline. Do not label a modeling association causal, and do not claim wind improves onset detection until paired, station-aware, strictly time-valid evaluation supports that conclusion.
