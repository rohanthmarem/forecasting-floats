# Forecasting Floats

Can frontier coding agents win a historical DARPA ocean-drift challenge without data leakage, transfer those builds across two years of newer Atlantic drifters, and draw calibrated 90 percent search zones?

- **Interactive article:** [https://forecasting-floats.pages.dev/](https://forecasting-floats.pages.dev/)
- **Releases & large datasets:** [Releases](https://github.com/rohanthmarem/forecasting-floats/releases) (archived weather/ocean forcing grids in `v1.0.0`, full search-zone datasets and standalone offline article in `v1.1.1`)

## Summary of results

### 1. 2021 DARPA Sofar Spotter replay (88 eligible buoys, cutoff `2021-11-22 17:00 UTC`)

Two fresh agent sessions (GPT-6.3 Astra in Codex and Claude Opus 5.6 in Claude Code) built forecast programs using only 6 practice starts from June 6–11, 2021, with no contest name, target score, or November data. Locked snapshots were verified by SHA256 and executed offline under `sandbox-exec` with anonymized buoy IDs.

| Method | DARPA points (88 buoys) | Complete 75 tracks | Continuous skill | Day 10 median error |
| --- | ---: | ---: | ---: | ---: |
| **Claude Opus 5.6 (locked)** | **574** | **527** | **52.45** | **56.7 km** |
| Chris Wasson (official 2021 winner) | 498 | N/A | N/A | N/A |
| GPT-6.3 Astra (locked) | 472 | 442 | 46.79 | 68.3 km |
| Staying put | 47 | 45 | 0.00 | 129.2 km |
| Straight line (3-day velocity) | 44 | 36 | -33.18 | 196.3 km |

*Post-hoc checks:* Using the plain median of Opus's own 2,000 simulated paths instead of its DARPA knockout optimizer scores **638** (`612` for the mean). Running Opus's later 500-member working edit (not the pre-locked 1,000-member submission) scores **620** (`573` on the 75 complete tracks). Linearly extrapolating the 13 missing day-10 observations over their 15–58 minute gaps gives Opus `589` and Astra `472`; switching from spherical great-circle distance (DARPA's rule) to WGS84 moves Opus `574 -> 571` and Astra `472 -> 470`.

### 2. Two-year monthly OSMC drifter benchmark (Dec 2024 – Nov 2026)

We evaluated 24 non-overlapping monthly start dates spaced 15–49 days apart (`2,132` buoy starts; `2,104` moving starts after removing 28 nearly stationary starts; **345 unique physical 7-digit WMO drifters** from NOAA's public OSMC feed paired with HYCOM ESPC-D-V02).

| Evaluation suite | Method | Continuous skill | Day 2 median | Day 10 median | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| **In-domain OSMC (`headtohead/`)** | `Astra-1` + `Opus-1` midpoint | **40.76** | **12.6 km** | **66.5 km** | 50/50 blend of in-domain builds |
| In-domain OSMC (`headtohead/`) | `Astra-1` | 39.65 | 12.4 km | 67.9 km | Trained on 12 OSMC dates (Oct 2023 – Oct 2024) |
| In-domain OSMC (`headtohead/`) | `Opus-1` | 39.61 | 13.3 km | 68.0 km | `Astra-1 - Opus-1` 95% CI: `[-0.75, +0.83]` |
| Out-of-domain June-2021 builds | Opus cloud median (post-hoc) | 30.84 | 15.4 km | 79.9 km | +0.81 over Opus knockout pin (`p < 0.0001`) |
| Out-of-domain June-2021 builds | Opus (locked June-2021) | 30.03 | 15.4 km | 80.6 km | `Opus - Astra` 95% CI: `[-1.19, +2.25]` |
| Out-of-domain June-2021 builds | Astra (locked June-2021) | 29.50 | 15.4 km | 83.6 km | June-2021 Spotter build on OSMC drifters |
| Baselines | Staying put | 0.00 | 30.4 km | 114.0 km | Skill scale reference |
| Baselines | Straight line (3-day velocity) | -8.28 | 23.5 km | 136.4 km | Degrades past day 2 |

### 3. Calibrated 90 percent search zones (Year 1 calibration -> Year 2 test)

Year 1 (`12` starts, Dec 2024 – Nov 2025, `5,043` checks) selects and calibrates each method via leave-one-date-out cross-validation. Year 2 (`12` starts, Dec 24, 2025 – Nov 6, 2026, `5,336` checks, starting 49 days after Year 1's last start, with 20-day histories that begin 19 days after Year 1's last forecast ends) is used only for scoring. The June-2021 zones were scored again after a code fix, with identical results. The in-domain zones were a follow-up: a review had already checked how often plain circles and raw ensembles from those builds caught Year 2 buoys, so they are weaker evidence than a blind test.

| Suite | Method | Overall catch (3-mo block CI) | Day 2 area | Day 10 area | Day 10 catch | Exact-90% Year 2 day-10 area |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **In-domain OSMC** | **Blended ellipse (`pair1_best`)** | **89.7%** (`88.2–91.2%`) | **2,800 km²** | **71,500 km²** | **90.4%** | **68,700 km²** |
| In-domain OSMC | Blended by speed (`pair1_even`) | 89.7% (`87.9–91.6%`) | 3,100 km² | 75,200 km² | 90.3% | 74,300 km² |
| In-domain OSMC | Raw 100-path ellipse (uncalibrated) | 89.1% (`87.0–90.9%`) | 3,100 km² | 83,200 km² | 90.2% | N/A |
| In-domain OSMC | `Astra-1` ellipse / `Opus-1` ellipse | 89.4% / 89.7% | 2,800 / 3,600 km² | 73,000 / 73,900 km² | 89.3% / 90.1% | 76,400 / 72,800 km² |
| Out-of-domain June-2021 | Blended ellipse (`pair_best`) | 90.3% (`88.3–92.6%`) | 4,100 km² | 87,000 km² | 89.8% | 87,800 km² |
| Out-of-domain June-2021 | Blended by speed (`pair_even`) | 90.7% (`88.5–93.1%`) | 4,500 km² | 91,600 km² | 90.2% | 89,300 km² |
| Out-of-domain June-2021 | Uncalibrated Opus 2,000-path KDE | 78.7% (`75.1–82.4%`) | 3,800 km² | 65,000 km² | 77.6% | N/A |
| Baselines | Staying put circle / Straight line circle | 88.7% / 87.7% | 14,700 / 11,700 km² | 172,500 / 302,400 km² | 89.3% / 88.0% | 180,000 / 371,000 km² |

Independent recomputation agreed on **99.96%** of June-2021 verdicts and **99.98%** of in-domain verdicts. Swapping calibration and test years gave **90.0%** (June-2021) and **90.3%** (in-domain).

## Repository layout

- `clean2021/` — Isolated 2021 DARPA replay harness, frozen June-2021 Astra and Opus submissions (`clean2021/frozen/`), SHA256 lock manifests, and `check_replay.py`.
- `headtohead/` — In-domain OSMC benchmark (`Astra-1` and `Opus-1`), and its graded checkpoints and metrics (`headtohead/record/result/`). The sealed 50-member ensembles are in `headtohead-ensembles.tar.gz` under release `v1.1.1`.
- `bench/` — Continuous moving-buoy skill scoring code (`bench/score.py`, `bench/test_score.py`).
- `blind/` — An earlier blind test on ten monthly starts from October 2023 to July 2024, with its manifests, locked forecasts, and verification tests (`blind/test_blind.py`, `blind/test_blind_results.py`).
- `regions/` — 90% search-zone methodology, calibration, grading, independent verification, and both locked plans:
  - `regions/methods.py`, `regions/choose.py`, `regions/grade.py`, `regions/contest.py`, `regions/verify.py` (June-2021 OOD suite)
  - `regions/indomain.py` (in-domain `headtohead` suite) and `regions/qc_sensitivity.py` (Footnote 3 raw OSMC QC & ratio-bootstrap sensitivity check)
  - `regions/plan.json`, `regions/summary.json`, `regions/indomain-plan.json`, `regions/indomain-summary.json`
- `post-src/` & `post/` — Interactive article source (`post-src/post.txt`), static site build pipeline (`post-src/build.py`, `post-src/zones.py`, `post-src/appendix.py`, `post-src/parts.py`, `post-src/offline.py`), built Cloudflare Pages site (`post/`), and standalone offline copy (`Forecasting-Floats-Post.html`).
- `licenses/` — Font licenses (Hanken Grotesk, IBM Plex Sans/Mono under SIL OFL 1.1).
- Root scripts (`evaluate.py`, `freeze.py`, `independent.py`, `test_replay.py`, etc.) — Early exploratory dry run and independent DARPA point scorer.

## Key methodological disclosures

1. **Instrument & model shift:** The 2021 contest used undrogued surface Sofar Spotter buoys with HYCOM GOFS 3.1. The 2024–2026 OSMC feed consists of 7-digit WMO drifters (mostly 15 m drogued GDP drifters plus older undrogued units) paired with HYCOM ESPC-D-V02. Reporting both the June-2021 builds (out of domain) and `headtohead/` builds (in domain) separates transfer error from in-domain skill.
2. **Physical drifter reuse across years:** The 2,132 monthly starts come from **345 unique drifters**, with **59.1%** of Year 2 starts drawn from surviving Year 1 drifters (non-overlapping in time and drifted south into the calmer subtropical gyre, median `31.6°N`, vs newly deployed Year 2 drifters near the Gulf Stream at `41.8°N`). Even with speed stratification, coverage on brand-new fast Year 2 drifters drops to `~84.5%` (vs `86.6%` for the uncalibrated 100-member in-domain ellipse). We report 3-month moving-block bootstrap confidence intervals alongside standard i.i.d. date intervals.
3. **Objective-function mismatch:** Locked Opus was explicitly tuned to maximize DARPA's 32 km knockout cliff, not continuous distance or region calibration. Replacing its knockout pin with its own simulated cloud median improves both 2021 points (`574 -> 638`) and 24-month OSMC skill (`30.03 -> 30.84`).
4. **Hardware wall-clock safeguard in Opus:** Frozen Opus contains a `1300s` wall-clock cap (`hurry_seconds`) that reduces ensemble size tenfold on slow machines. Our slowest recorded run completed in `1194s` (`2024-12-08`), and every saved cloud contains exact `2,000` trajectories, though slower CPUs may trigger the fallback.
5. **Raw OSMC feed QC:** Real-time GTS drifter data is uncurated. After excluding 28 stationary starts (`<= 1 km` over 72 h), 15 of the 2,104 moving starts still exhibited land/pickup/frozen-GPS anomalies; removing them shifts skill by `+0.24` to `+0.49` and Year 2 coverage by `+0.07 pp`.

## Reproducing results

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Verify the locked 2021 DARPA replay (Astra 472, Opus 574)
.venv/bin/python -B clean2021/check_replay.py

# 2. Run the automated verification suite (48 tests out of the box; +24 in blind/ after unpacking v1.0.0 raw inputs)
.venv/bin/pytest -q regions/ bench/test_score.py test_replay.py
# Optional (requires blind raw inputs from release v1.0.0):
# .venv/bin/pytest -q blind/test_blind.py blind/test_blind_results.py

# 3. Verify Footnote 3 raw OSMC QC & ratio-bootstrap sensitivity checks
.venv/bin/python -B regions/qc_sensitivity.py

# 4. Verify the in-domain headtohead search zones (after unpacking headtohead-ensembles.tar.gz from release v1.1.1)
.venv/bin/python -B regions/indomain.py all

# 5. Rebuild the interactive article, data exports, and standalone HTML
.venv/bin/python -B post-src/zones.py
.venv/bin/python -B post-src/appendix.py
.venv/bin/python -B post-src/parts.py
.venv/bin/python -B post-src/build.py
.venv/bin/python -B post-src/offline.py
```

Raw archived weather/ocean forcing grids (~2.8 GB across 31 start dates) are hosted as release assets under [`v1.0.0`](https://github.com/rohanthmarem/forecasting-floats/releases/tag/v1.0.0) rather than checked into Git. The sealed 50-member `headtohead` ensembles (`headtohead-ensembles.tar.gz`), full search-zone CSVs, and standalone offline article are hosted under [`v1.1.1`](https://github.com/rohanthmarem/forecasting-floats/releases/tag/v1.1.1). Raw 173 MB Opus simulation clouds (`regions/clouds/*.npz`) are also excluded from Git and can be regenerated deterministically with `regions/clouds.py` after unpacking the `v1.0.0` forcing archives.

## Data provenance & license

- **Code & original writing:** Released under the [MIT License](LICENSE).
- **2021 buoy trajectories:** DARPA Forecasting Floats in Turbulence public competition files, with 75 missing day-10 fixes recovered from J. Rabault, K.-F. Dagestad, and G. Hope (2026), [Zenodo DOI 10.5281/zenodo.24084520](https://doi.org/10.5281/zenodo.24084520) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **2023–2026 buoy positions & environmental forcing:** NOAA OSMC ERDDAP (`OSMCV4_DUACS` / drifting buoy feed), NOAA GFS / GEFS / WW3 public archives, and HYCOM GOFS 3.1 / ESPC-D-V02 public archives.
- **Bundled web fonts:** Hanken Grotesk and IBM Plex Sans/Mono under SIL Open Font License 1.1 (see `licenses/`).
