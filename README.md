# myrun

A self-hosted training dashboard for runners who already keep their data in
[statistics-for-strava](https://github.com/robiningelbrecht/statistics-for-strava). It reads
that tool's SQLite database (read-only), adds optional wellness, plan, race and Garmin files,
and answers five questions in a [Streamlit](https://streamlit.io) app. It never contacts
Strava or Garmin, so it needs no API keys and runs entirely on your own machine.

![Dashboard page on the synthetic demo data](docs/screenshot-dashboard.png)

- **Dashboard**: cards for volume (with the share of the plan done), load and fitness
  (with VO2max and the easy share of running time, from the Garmin input), and recovery,
  each against the period before; a consistency row with the run streak and a 12-week
  calendar of training days; the build-up to the next race against the same point
  before the last similar one; weekly load and weekly kilometres against the plan; this week's
  sessions; recent activities.
- **Trends**: aerobic efficiency, volume, best efforts, shoe mileage, races, and running dynamics
  over time when the Garmin input is set.
- **Activity**: heart rate, pace, elevation and cadence over one run, time in zones,
  heart-rate drift, laps, an overlay with another run, and the run's running dynamics
  against your recent runs on the same surface.
- **Explore**: any metric against any other, per run or per kilometre, grouped by
  hour of day, temperature, surface, climb or descent, and more.
- **Analysis**: the route of a run or of any GPX file (a race, a planned loop): profile
  coloured by gradient, climbs and descents, trail type and surface on a map, sections,
  downloads. See [Route analyzer](#route-analyzer).
- **Races**: your race log. Every race run or planned, with official time, ranks (also as
  a share of the field), the watch's own numbers, links and the diploma, in a table you can
  filter and sort; add and edit them on the page. Its **Progress** view shows the personal
  bests, each distance over the years, the same race year by year, your position in the
  field, pacing, hilly races on one effort scale and each result against the expected time.
  See [Race log](#race-log).
- **Race plan**: three goals (A, B, C) for a race ahead, with suggested times, the pace per
  part and the race clock, climbs weighted by the course, and any goal as a Garmin PacePro
  plan. See [Race plan](#race-plan).

Every number comes from a function in the `myrun` Python package, so the same data
is one import away in a notebook.

## What it needs

**Required:** the statistics-for-strava SQLite file (`storage/database/strava.db`). myrun opens
it read-only and checks at start-up that these tables and the columns it reads exist:
`Activity`, `ActivityStream`, `ActivitySplit`, `ActivityLap`, `ActivityBestEffort`. A missing
one stops the app with a message naming it. Shoe mileage also uses the `Gear` table; without
it that panel is just empty. Per-km heart rate and the Activity page need the activity streams
to be imported in statistics-for-strava.

**Optional:** four more inputs. Leave one out and its panels disappear; a broken one shows
an error notice on the pages that use it, and `python -m myrun.report status` lists them all.

| Input | File | Config key |
|---|---|---|
| Wellness | Parquet, one row per day | `inputs.wellness_parquet` |
| Plan | CSV | `inputs.plan_csv` |
| Race log | kept by myrun itself (`races.dir`), or a CSV with your own headers | `races.dir`, or `inputs.race_log_csv` + `race_log_columns` |
| Garmin activities | CSV or Parquet, one row per activity | `inputs.garmin_activities` |

The database, the wellness file and the Garmin file are marked stale when older than
`thresholds.stale_hours` (36 by default). myrun never
writes these files; you produce them however you like (an export script, a spreadsheet).

### Wellness (Parquet)

One row per day. `date` is required, plus at least one metric column.

| Column | Meaning |
|---|---|
| `date` | day (date or timestamp; a timezone is dropped) |
| `readiness`, `body_battery`, `stress` | scores |
| `sleep_hours` | hours slept (or give `sleep_seconds` and map it, see below) |
| `hrv_ms` | overnight HRV in ms |
| `resting_hr` | bpm |
| `sleep_score`, `deep_sleep_seconds`, `rem_sleep_seconds` | optional, shown as detail on the Sleep card |
| `hrv_status` | optional text, shown as detail on the HRV card |

If your file uses other names, map them under `wellness_columns` in the config
(`field: your column`; see `config.example.yaml`). A mapped column that is absent from the
file is an error.

### Plan (CSV)

```csv
date,session,type,distance_km
2026-01-05,Easy run,easy,8
2026-01-06,Rest,rest,
2026-01-10,Long run,long,18
2026-02-01,City 10K,race,10
```

- `date` ISO (`YYYY-MM-DD`), `session` a free-text name, `type` a free-text kind, lower-cased
  on reading. Use `race` for races: the Dashboard's race build-up looks for the next row of
  that type. `rest` and `strength` rows are ignored when matching plan to runs.
- `distance_km` is optional and may be empty.
- Optional extra columns: `surface` (`road`, `mixed` or `trail`) and `elevation_m` (planned
  climb). They only help the race build-up pick a comparable earlier race.
- If no row falls in the current Monday to Sunday week, the plan is shown as "empty"
  (out of date) rather than as current.

### Race log

Set a folder and myrun keeps the race log itself, as `races.db` (SQLite) plus a `diplomas/`
folder in it. This is the one input the dashboard writes, so the folder must be writable:

```yaml
races:
  dir: ~/myrun-races
```

The **Races** page lists every race, planned or run, and edits them. The same from a shell:

```bash
python -m myrun.races add "City 10K" 2026-09-20 distance_km=10 type=road
python -m myrun.races set "city 10k 2026" official_time_s=42:41 rank_all=840 total_all=11390
python -m myrun.races attach "city 10k 2026" ~/Downloads/diploma.pdf
python -m myrun.races list --year 2026        # also: show, bests, progress, fill, sync, export, fields
python -m myrun.races import races.csv --columns columns.yaml --date-format %d/%m/%Y
```

- **What the watch knows is filled in for you.** A race is matched to the run or walk on
  its date whose distance is within 20 % of the race's (the longest one when the log has no
  distance). Its total time, distance, climb and the Strava and Garmin links go into the
  empty `watch_*` and link fields. A value that is already there is never replaced, and each
  field remembers where it came from (typed, watch, plan, import, or whatever `--source` a
  script of yours names).
- **`sync`** is the daily upkeep, for a scheduled job: races ahead in the plan become planned
  races, races that were run get their watch values and the status done, and it lists what
  is still open (a result without official time, rank or diploma; a planned race with no
  run on its day). `sync --json` gives the same as data, so a script of your own can look
  the missing results up and write them back with `set --if-empty --source NAME`.
- **`import`** reads a CSV once: the YAML file maps field names (`python -m myrun.races
  fields`) to your headers. Rows already in the log (same date and name) are skipped.
- **`export`** writes the whole log as one CSV, for a spreadsheet.
- **`progress`** prints what the Progress view shows: bests, the history per distance, races
  run more than once, seasons and hilly races. `--distance 10k` (or `5k`, `half`,
  `marathon`) keeps one distance, `--race "city 10k 2026"` places one race in the log, and
  with `--headline` prints one line only when that race was a personal best or the fastest
  edition (for a scheduled job's message).
  - A personal best is the fastest official time at 5 km, 10 km, the half marathon or the
    marathon on a road, with a little slack on the distance.
  - Editions of one race are found by name, without years and edition numbers, and by
    distance. When the course length changed between years they are compared by pace.
  - Halves come from the split times (`splits`, as `5k 22:47, 10k 46:34`) and only when a
    timing mat stood near halfway.
  - Effort pace counts every 100 m of climb as one more kilometre.
  - The expected time scales your best road race of the year before to the distance
    (Riegel). The weather at the start comes from the run recorded that day.
- The rest of the dashboard (the race build-up, the like-for-like comparison, the route
  analyzer's "races like this route") reads the races that were run from this log.

Back the folder up: unlike `cache_dir`, it holds what you typed.

### Race plan

The **Race plan** page plans a race of the log (or one you add there) with three goals: A if
all goes well, B realistic, C still content.

- **Goal times** start from a suggestion. On the road: your best result of the last year at the
  nearest distance, scaled to this one (Riegel), corrected for a difference in climb (100 m =
  0.2 km, measured on road courses with a learned grade curve), and moved by how your earlier
  races went against that same estimate (25th, 50th and 75th percentile; −1, +1 and +3 % with
  fewer than 5). For a trail or from 15 m/km: the races most like it in distance and climb.
- **Parts** are every km, every 5 km, halves, or your own (`km name` lines). Each goal has a
  pace and a race clock per part. Type a pace to set it yourself: the other parts take up the
  difference, or the total time changes, as you choose.
- **A faster second half** is a steady change of pace over the race, in percent.
- **Course**: pick a saved route analysis (an earlier edition, or a GPX) and climbs get slower
  paces, by your learned grade curve (`python -m myrun.routes learn`) or else by km-effort.
- **Against earlier races**: the last editions of the race (matched by name and distance) and
  your best results at about the distance, or others you pick. Each result is scaled to this
  distance and climb and set against the goals; a chart shows a goal's pace per part next to
  what your watch recorded then. A recording more than 5 % off the official distance or time
  (a warm-up in it, a watch stopped late) is left out of the chart.
- **Garmin PacePro**: any goal becomes a PacePro plan, split per km or by your parts. myrun
  does not log in to Garmin. Without more setup you download the plan as JSON, in the form
  Garmin Connect returns for its own plans (undocumented, and Connect has no import button).
  With `races.pacepro: true` the page writes `<races.dir>/pacepro/<race>-<goal>.request.json`
  (`{"at", "payload"}`) instead, and a job of yours posts the payload to Garmin Connect's
  `/course-service/pacebands` and answers with `<race>-<goal>.result.json`:
  `{"ok": true, "id", "url", "at"}` or `{"ok": false, "error", "at"}`.

Plans are kept in `races.db`. The Races page and `python -m myrun.races show` give the goals.

### Race log from a CSV

Without `races.dir`, a CSV you keep elsewhere works as a read-only race log. Your headers can be anything; the config maps them to myrun's field names. Only `name` and
`date` are required. The left side is the field, the right side the header in your file:

```yaml
race_log_columns:
  name: Race
  date: Date
  type: Surface            # road, trail or mixed
  distance_km: Distance
  official_time: Time      # H:MM:SS
  rank_pct: Rank %         # a trailing % sign is fine
  garmin_url: Garmin
race_log_date_format: "%d/%m/%Y"   # strftime format of the date column
```

Other fields you map are passed through to the races table on the Trends page (`strava_url`,
`diploma_url` and `garmin_url` become links).
A race is matched to the run on its date whose distance is within 20 % of `distance_km`;
that run is then treated as a race, and `type` overrides its surface. Rows whose date does
not match `race_log_date_format` are dropped.

### Garmin activities (CSV or Parquet)

One row per activity, joined to Strava activities by start time (the two share no id).

| Column | Meaning |
|---|---|
| `start` | **required.** Local wall-clock start time, no timezone, as Strava records it. A file with timezone-aware times is rejected. |
| `garmin_activity_id` | numeric id, used to link to Garmin Connect |
| `session_name`, `session_type` | text; `session_type` (for example `easy`, `tempo`) wins over the plan |
| `ground_contact_ms`, `vertical_oscillation_cm`, `vertical_ratio_pct`, `stride_length_m`, `garmin_cadence_spm`, `power_w` | running dynamics |
| `aerobic_te`, `anaerobic_te` | Garmin training effect; drives the easy/steady/hard split |
| `garmin_load` | Garmin's per-activity load |
| `vo2max` | Garmin's estimate |

A Strava activity takes the Garmin row nearest to its start, within
`thresholds.garmin_join_tolerance_s` seconds (120 by default).

## Quick start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

**Try it with synthetic data** (no Strava account needed):

```bash
git clone https://github.com/alexgoldhoorn/myrun.git && cd myrun
uv sync
uv run python examples/make_demo_data.py demo
MYRUN_CONFIG=demo/config.yaml uv run streamlit run app/Dashboard.py
```

Then open <http://localhost:8501>. The generator reuses the test fixture, so run it from a
checkout of this repo. It writes about eight activities, 30 days of wellness, a short plan
and one race, dated relative to today, into `demo/` (git-ignored). That is enough to see
every page work, not enough to look good. Run it again to refresh the dates. The Garmin
input is not part of the demo.

**Against your own statistics-for-strava database:**

```bash
uv sync
mkdir -p ~/.config/myrun && cp config.example.yaml ~/.config/myrun/config.yaml
# edit it: set strava_db to .../statistics-for-strava/storage/database/strava.db
uv run streamlit run app/Dashboard.py
```

Python 3.12 or newer is needed. Streamlit serves on port 8501 and prints the URL.

The database is opened read-only, so you can point at the live file (a WAL database reads
fine). Set the optional `inputs:` in the config as you get the files.

## Configuration

All settings live in one YAML file, documented line by line in `config.example.yaml`. Unknown
keys are an error, so a typo is reported rather than ignored. Only `strava_db` is required.

| Key | Default | Meaning |
|---|---|---|
| `strava_db` | required | path of the statistics-for-strava SQLite file |
| `cache_dir` | `~/.cache/myrun` | derived data (per-km heart rate); safe to delete |
| `inputs.wellness_parquet`, `plan_csv`, `race_log_csv`, `garmin_activities` | unset | the optional inputs above |
| `races.pacepro` | `false` | a job of yours sends PacePro requests to Garmin (see Race plan) |
| `races.dir` | unset | folder of the race log myrun keeps (`races.db`, `diplomas/`); when set, `race_log_csv` is not read |
| `race_log_columns`, `race_log_date_format` | see above | header mapping and date format (`%d/%m/%Y`) of a race log CSV |
| `wellness_columns` | none | map your wellness headers to myrun's field names |
| `links.statistics_for_strava_url` | unset | base URL of your statistics-for-strava site, to link activities |
| `hr.max_hr` | observed | maximum heart rate; default is the highest run max of the last 12 months (all runs if fewer than 5), ignoring spikes more than 10 % above the 90th percentile of run maxima |
| `hr.zone_upper_bounds` | 60/70/80/90 % of max | four upper bpm limits of zones 1 to 4 |
| `hr.easy_band` | 65 to 80 % of max | `[low, high]` average bpm that counts as an easy run |
| `hr.sensors`, `hr.sensors_worn` | none, `all` | heart-rate straps by start date, so a change shows in the by-band report; `hard` means worn on hard runs only |
| `thresholds.mixed_hilliness_m_per_km` | unset | label a `Run` climbing at least this much per km as `mixed` |
| `thresholds.efficiency_max_hilliness_m_per_km` | 20 | flatter than this counts for aerobic efficiency |
| `thresholds.grade_class_m_per_km` | 20 | per-km split is a climb or descent beyond this |
| `thresholds.load_bands` | `[0.8, 1.3, 1.5]` | load ratio limits for low / steady / high / very high |
| `thresholds.stale_hours` | 36 | age after which an input is marked stale |
| `thresholds.garmin_join_tolerance_s` | 120 | start-time tolerance of the Garmin join |
| `devices` | none | second-hand watches, see below |

A bad value (zones that are not four rising numbers, an `easy_band` that is not two, `load_bands`
that are not three rising numbers, a non-numeric `max_hr` or threshold) stops the app with a
one-line config error naming the key.

`devices` is for a watch bought second hand: activities recorded on it before you owned it
sync into your account when you pair it and would count as yours.

```yaml
devices:
  - {name: "Garmin Forerunner 245", owned_from: 2022-03-01}   # name as in Strava's device field
```

Environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `MYRUN_CONFIG` | `~/.config/myrun/config.yaml` | Path of the config file (the app, the notebook API and `python -m myrun.report` all read it) |
| `MYRUN_CACHE_LOG` | unset | Set to `1` to log every result-cache miss and which thread paid for it |
| `MYRUN_DENY_PATTERNS` | `~/.config/myrun/deny-patterns.txt` | Contributors only: the pre-commit guard's list of personal strings (see Development) |

## Docker

```bash
docker build -t myrun .
docker run -p 8501:8501 \
  -e TZ=Europe/Amsterdam \
  -v /path/to/statistics-for-strava/storage/database:/data:ro \
  -v /path/to/your/inputs:/inputs:ro \
  -v /path/to/config.yaml:/config/config.yaml:ro \
  -v myrun-cache:/cache \
  myrun
```

The same as a compose file:

```yaml
services:
  myrun:
    build: .
    ports: ["8501:8501"]
    volumes:
      - /path/to/statistics-for-strava/storage/database:/data:ro
      - /path/to/your/inputs:/inputs:ro
      - ./config.yaml:/config/config.yaml:ro
      - myrun-cache:/cache
    environment:
      TZ: Europe/Amsterdam
    restart: unless-stopped
volumes:
  myrun-cache:
```

`TZ` must be the timezone your activities were recorded in. Containers default to UTC, so
without it "today" and the day a late-evening run falls on can be off by a day (the app logs a
warning at start when it sees this).

Use container paths in that config file: `strava_db: /data/strava.db`, `/inputs/...` for the
optional inputs, `cache_dir: /cache`. Mount the race log folder (`races.dir`) read-write. The image runs as UID 1000, so the mounted files must be
readable by it and the cache volume writable (the container's `HOME` is `/tmp`).

Text reports for scripts or chat tools: `uv run python -m myrun.report fitness|race|dashboard|status`.
`fitness` takes `--months N` and, with `--by-band`, `--from-year YYYY` and `--season 9-10`
(months to include); `race` takes `--weeks N`. Run `python -m myrun.report --help` for the rest.

To have the numbers ready before the first visit, start it through the launcher instead:
`uv run python -m myrun.ui.warm run app/Dashboard.py`. It takes the same arguments as
`streamlit` and keeps the result cache warm from a background thread.

A health check is at `/_stcore/health`. There is no login. Bind it to localhost or put it behind a reverse proxy that
authenticates.

## Use it in a notebook

Everything the app shows comes from `import myrun`. Each function reads the config named by
`MYRUN_CONFIG` (or `~/.config/myrun/config.yaml`) and returns a pandas DataFrame, a `Metric`
or a dict. Pass `cfg=myrun.load_config("other.yaml")` to use a different config.

```python
import myrun
runs = myrun.runs()          # one row per run
splits = myrun.splits()      # one row per kilometre
runs[runs["surface"] == "road"][["date", "distance_km", "pace_min_km", "avg_hr"]].tail()
```

| Function | Returns |
|---|---|
| `runs(since=None)`, `activities(sports=None, since=None)` | one row per run / per activity of any sport; `help(myrun.activities)` lists the columns |
| `splits(since=None)` | one row per km of every run, with heart rate and cadence from the streams (slow the first time, then cached) |
| `activity_streams(id)`, `activity_laps(id)` | second-by-second series and laps of one activity |
| `hr_zones(id)`, `hr_drift(id)` | time in each heart-rate zone; drift in percent |
| `hr_settings(cfg)` | the zones, easy band and maximum heart rate in use, and where they come from |
| `weekly_runs(weeks)`, `weekly_load(weeks)`, `intensity_weekly(weeks)` | per-week tables, Monday start |
| `load_status()` | last 7 days of load against the 28-day weekly average |
| `volume(by)` | distance, time and climb per `"week"`, `"month"` or `"year"` and sport |
| `best_efforts(distances)`, `aerobic_efficiency()`, `vo2max_trend(activities)` | trend tables |
| `plan_vs_actual(week_start)` | planned session beside what was done, per day |
| `headline()` | every dashboard card as `Metric` objects, grouped by row |
| `activity_dynamics(row, runs)`, `dynamics_trend(column)` | running dynamics against your earlier runs |
| `input_status()` | state and age of the database and each optional input |

Functions that take `activities=` accept a frame you already loaded, so a notebook can
load once and reuse it. Less common helpers live in submodules: `myrun.trends.shoes`,
`myrun.bands.band_runs`, `myrun.metrics.race_readiness`, `myrun.report`.

`examples/notebook_example.py` is a runnable script with the same calls; try it on the demo
data with `MYRUN_CONFIG=demo/config.yaml uv run python examples/notebook_example.py`.

## Route analyzer

`python -m myrun.routes` analyzes a route from a GPX file or a recorded activity in the
statistics-for-strava database (phase 1: elevation only; surface type and personal predicted
times come later).

```bash
uv run python -m myrun.routes analyze --gpx race.gpx          # or --activity 20139709284
uv run python -m myrun.routes validate                        # D+ against the race log
```

It resamples the route to a fixed step (10 m), replaces the recorded heights with terrain
heights from Copernicus GLO-30 (downloaded once per 1°×1° tile, ~22 MB, into
`<cache_dir>/dem/`), smooths them, and reports total D+/D- with a 3 m threshold, climbs and
descents with their average and steepest 100 m, the distance in each gradient bin
(<5, 5-10, 10-15, 15-25, >25 %, up and down) and the last 5 km. Outputs go to
`<cache_dir>/routes/<name>/`: `sections.csv`, `route.gpx` (with terrain heights) and
`profile.png`. Copernicus is a surface model: where its D+ is more than 25 % above the
recorded heights (buildings, bridges), the recorded heights are used and the report says so.
`--dem none` uses the recorded heights throughout.

**Trail type and surface (phase 2).** With a [Valhalla](https://github.com/valhalla/valhalla)
server (`routes.valhalla_url`, default `http://127.0.0.1:8002`) and the OSM way tags extracted
once from the same `.osm.pbf` the server was built from
(`python -m myrun.routes osm-tags --pbf cataluna-latest.osm.pbf`), each point is map-matched to
an OSM way and classified as road, paved path, track, singletrack, technical singletrack, steps
or unknown, with a surface group (paved, compacted, gravel, dirt, rocky, unknown) and a
technicality score 0-5 (sac_scale, mtb:scale, trail_visibility, rough surface, steepness).
Descents that are steep and mostly narrow or rough are flagged as technical. The rules are a
table in `myrun/routes/surface_rules.yaml` (override with `routes.surface_rules`). OSM tags are
patchy on small trails: a point with no matching way or tag stays unknown, and the report gives
the share of the route with a known surface. Without the server or the tags file the analysis
runs without this part and says why. Map data © OpenStreetMap contributors (ODbL).

**On the dashboard.** The Analysis page lists every saved analysis (from the page, the command
line or the drop folder) and shows one with an interactive profile, a map coloured by trail
type or gradient, the sections and downloads. A new analysis starts from an activity, an
uploaded GPX, or the drop folder; the Activity page links to its run's analysis
(`Analysis?activity=<id>` runs it when there is none yet).

Three extras on each analysis:

- **What the run did.** A track with timestamps (an activity, or a GPX with times) gets moving
  time, pace, average heart rate and, on climbs, metres up per hour for every section. A stop
  counts as at most walking speed (0.25 m/s), so an aid station does not inflate a section.
- **Your runs and races most like this route.** The closest races from the race log (official
  time) and trail runs (moving time), ranked by distance ratio, climbing per km and age, with
  their pace per km-effort (km + D+/100). The 25th to 75th percentile of that pace times the
  route's km-effort gives a time range at race effort and at training effort. It is an
  estimate from history, not a prediction model.
- **Race plan.** Marks come from the GPX's waypoints (within 500 m of the route) or are typed as
  `km name` lines. Each leg gets distance, D+/D-, its main trail types and, for a target finish
  time, a share of that time by km-effort. The marks show on the profile; the plan downloads as CSV.
  Where your runs know the terrain (below), a leg's share is also weighted by it.
- **What you know of this trail.** Maps miss most of what makes a trail slow: loose stones,
  roots, sand, holes, bushes. Your runs do not. `python -m myrun.routes learn` goes through
  every run with GPS (Run, TrailRun; new ones only, so run it daily) and learns your own grade
  curve (pace per 2 % gradient band, relative to that run's flat pace). Then, per place (the
  OSM way and a ~100 m cell), it measures how much slower you were than that curve and the
  running around it (5 km rolling median) predict, as the median over your runs. An analysis
  then shows how much of its route your runs cover, a "Your runs vs grade" column per
  section and the slow stretches (red on the profile). A place needs 2 runs before it counts.
  The runs show that a stretch is slow, not why: for that there are
- **Trail notes.** Your own note on a stretch ("km 12-14: loose rocks, narrow, overgrown in
  summer"), written on the page, with `note-add` or in chat. The note keeps the place, not the
  km: it shows (blue on the profile) on every route that passes there, in either direction.
  Tags (rocks, roots, sand, mud, narrow, overgrown, sun, shade...) are read from the text in
  English, Spanish, Catalan or Dutch. Notes are kept in `<cache_dir>/routes/_trail/notes.json`:
  they are typed by hand, so include that file in your backups. The learned tables beside it
  can be rebuilt with `learn`.
- **Sun, shade and weather on race day.** Give a race day and start time (the race plan's
  date and time on the page, `--start "2027-03-14 09:00"` on the command line). Each point
  gets its arrival time from the plan, then: trees around it from ESA WorldCover (10 m; a
  ~50 MB tile per 3°x3°, downloaded once to `<cache_dir>/landcover/`), the sun's height and
  direction at that moment and whether a ridge blocks it (the DEM is sampled up to 2 km
  towards the sun), and the weather from Open-Meteo at the route's lowest and highest point,
  the temperature set between them by height. Up to 15 days ahead that is the forecast, for
  a past day the ERA5 reanalysis, further ahead the median of the same week over the last
  five years ("typical", not a forecast). Per leg: share in sun (for a clear sky, with the
  cloud cover beside it), temperature, feels-like, wind and rain chance, and a "hot and
  exposed" flag. For a recorded run, `show` gives the conditions it had. Locations are sent
  to Open-Meteo rounded to 0.01°. Times are the machine's time zone.
- **Rougher ground from OSM.** Besides surface, `sac_scale`, `mtb:scale` and
  `trail_visibility`, the technicality score reads `smoothness` (bad to impassable),
  `informal` (an unofficial path) and `overgrown`; a path with very bad smoothness or worse is
  technical singletrack. Re-run `osm-tags` to pick up `informal` and `overgrown`.

**In chat (MCP).** `route_list`, `route_show` (report, what your runs and notes know of the
trail, runs most like it, race plan with `marks`/`target_time`/`start`), `route_races` (every race in
the race log next to its analysis, with pace per km-effort; analyzes a few missing races per
call) and `route_notes`/`route_note_add`/`route_note_delete` wrap `python -m myrun.routes
list|show|races|notes|note-add|note-delete`. Races are matched to the longest GPS run on the race day.

Each analysis folder also holds
`meta.json` (summary, notes, text report), `points.parquet` (for the page) and, for a GPX,
`source.gpx` (so it can be analyzed again). The same GPX content is the same route: analyzing
it again reuses its folder.

**Drop folder.** Set `routes.inbox_dir` and run `python -m myrun.routes inbox` from a scheduler
(`--json` for a script, `--settle 60` to leave files that are still uploading): every `.gpx`
in the folder is analyzed and moved to `done/`, or to `failed/` with a `<name>.txt` reason. A
failed terrain-height download puts the file back for the next run (for up to 6 hours). Files
are claimed by a rename into `.processing/`, so the scheduler and the page's "Analyze now"
never take the same file.

`validate` matches each race in the race log with an official D+ to the longest run recorded
that day and prints both errors. On the author's 19 races it put 17 within 10 % of the
official value (median error 4 %).

Copernicus DEM GLO-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018,
provided under COPERNICUS by the European Union and ESA. Land cover © ESA WorldCover project
2021 / contains modified Copernicus Sentinel data (2021), CC BY 4.0. Weather data by
Open-Meteo.com, CC BY 4.0.

## Notes

- Per-km heart rate is computed from streams and cached in `cache_dir`. The first
  visit to the per-km view takes a while; delete the cache to rebuild it.
- Load is Strava's relative effort. Activities without it are not counted, and the
  page says how many.
- Surface follows the Strava sport type: `road` for Run, `trail` for Trail Run. A race
  log entry can override it, and you can opt in to a `mixed` label for hilly road runs.
- Heart-rate zones are 60/70/80/90 % of your maximum heart rate, taken from your runs
  of the last 12 months unless you set a maximum or your own zones in the config.
  Each page says which is in use.

## Development

The code is `myrun/` (the library, no Streamlit), `myrun/ui/` (cards, charts, caching) and
`app/` (the pages).

```bash
uv run pytest -q
sh scripts/git-hooks/install.sh
```

The hook needs `uv sync` to have run first, because it calls `.venv/bin/python`. The tests
build a synthetic database (`tests/fixture.py`); no real data is needed or present. The hook
blocks data files (`.db`, `.csv`, `.parquet`, `.fit`, `config.yaml`, ...) and runs the
tests. If you keep a list of personal strings (hostnames, your name, a home path), one regex
per line in `~/.config/myrun/deny-patterns.txt`, it also rejects staged files that match; without
that file the check is skipped with a warning.

## License

MIT, see `LICENSE`. The bundled Inter font is under the SIL Open Font License 1.1
(`app/static/FONT-LICENSE.md`). Dependencies (numpy, pandas, pyarrow, PyYAML, zstandard,
Streamlit, Plotly) are BSD, MIT or Apache-2.0 licensed. This project is not affiliated with
Strava, Garmin or statistics-for-strava.
