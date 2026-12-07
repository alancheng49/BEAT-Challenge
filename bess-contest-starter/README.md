# BESS contest -- starter kit (scenario set)

Everything needed to score a strategy on your own machine, already arranged:

    my_strategy.py            your strategy -- starts as a copy of the official template
    training/                 the training SET: manifest.yaml + one folder per building
    bess_contest/             the exact engine the contest server scores with
    pyproject.toml + uv.lock  the exact environment the sandbox installs

## Run it

**1. Install uv** -- skip this if `uv --version` already answers.

    macOS / Linux   curl -LsSf https://astral.sh/uv/install.sh | sh
    Windows         powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

One command, and it needs no administrator rights. You do not need Python
installed already -- uv brings its own, so whatever is or is not on your machine
does not matter, and it never touches it. Anything else, including how to remove
uv again: https://docs.astral.sh/uv/getting-started/installation/

**2. Score the template on every training building**, from THIS folder:

    uv run python -m bess_contest.runner --strategy my_strategy.py --set ./training --budget-s 60

The first run takes about a minute while uv fetches Python 3.12 and the pinned
packages; after that it starts instantly.

That prints one line per building -- its bill, savings and how long your strategy
took on it -- and the equal-weight mean, which is how the server ranks. The
template is a runnable baseline with price-aware charging and peak protection.
Savings depend on the building and tariff; compare its bill with the no-battery
baseline. Read its docstring next: it is the complete API reference, and the
GOTCHAS section is where the points are.

One building at a time, when you are chasing a single result:

    uv run python -m bess_contest.runner --strategy my_strategy.py --scenario ./training/b01

## What is in training/

    manifest.yaml             which folders belong to the set, each building's role
                              ("training" here) and its public labels: a coarse
                              building type and a climate zone
    b01/, b02/, ...           one ordinary scenario per building: scenario.yaml (its
                              OWN tariff and battery -- read them from `config`,
                              never assume one building's numbers hold on another)
                              and timeseries.parquet (one row per hourly slot)

Every building is one year on an abstract calendar (year 1, real months and
weekdays). Efficiencies and SoC limits are shared, while battery sizes, PV and
tariffs can differ between buildings. Read each building's `config`: US events
publish their own regional energy, demand and fixed-fee tables; Taiwan events
can use a contracted-capacity charge and overage. Contract capacity is zero in
US reference scenarios.
Each building also has its own site sheet and last year's bills in `config` (building
type, climate zone, location, floor-area class, PV size, and twelve months of a prior
year's bill, where the dataset sets them) -- read them from the building you are
scoring, never assume one building's sheet holds on another.

Each timeseries.parquet has the columns slot, year, month, day, hour,
day_of_week, day_type, is_summer, load_kw, pv_kw -- plus temp_c, ghi_wm2 on a
building that carries observed weather (not every building does; obs.temp_history_c
is empty when one doesn't, see the template docstring) -- the runner parses all of
this for you. Not set up to read parquet? Every building's timeseries.csv is on the
Dataset page, same rows and columns as plain text.

The training buildings are all you get. The server scores your upload on hidden
buildings -- different sites, same scoring rules, each with its own tariff and battery
-- so a local score is a guide, not a preview. A building that goes over the
per-building wall clock on the server fails the whole upload: watch --budget-s.

## Going further

Using torch, cvxpy or scikit-learn? They are locked in the same file:

    uv sync --group sandbox

torch has no Intel Mac build, so on an Intel Mac that command fails and installs
nothing at all -- see the Rules page if that is your machine.

If your strategy loads a weights file, note the sandbox mounts your uploaded
weights at /submission/weights.bin -- keep a local fallback path (the template
shows the pattern). You upload ONE file: pack several weights into a single
.npz (or a .zip you open yourself), not one upload each.

## Carbon accounting

When supplied, `carbon_intensity_kg_per_kwh` in timeseries.parquet is the
published grid scenario's coefficient for that slot, in kg CO2e/kWh. The
runner reports annualized carbon alongside the bill, using the same hourly
import-weighted calculation as the server. Electricity bills still determine
the ranking.

`config.carbon_intensity_schedule_kg_per_kwh` is the complete known schedule;
`obs.carbon_intensity_kg_per_kwh` is the current coefficient. Both are public
scenario inputs like the tariff. Future realized load, PV and weather remain
hidden. Empty schedules indicate a dataset using the legacy fixed factor.

Read `carbon_source`, `carbon_reference_year`, `carbon_region`, `carbon_method`
and `carbon_profile_id` from scenario.yaml/config. OGE month-hour profiles
repeat one 24-hour curve daily within each month, in local standard time. The
regional reference is a scenario proxy, and its reference year describes the
grid scenario rather than historical emissions in the building's load year.
The Dataset page shows these same monthly curves and their source.

OGE-derived profiles credit the Open Grid Emissions Initiative / Singularity
Energy: https://singularity.energy/open-grid-emissions (CC BY 4.0).
The contest transforms those hourly factors into month-hour means in local
standard time; source version, year and regional reference are recorded above.


## Published US commercial reference tariffs (when supplied)

If `config.retail_tariff` is present, bills are in USD. `reference_region`,
`reference_id` and `reference_notes` identify a published state reference
scenario shared by buildings in that region. The utility/rate name identifies
the SOURCE table, not the building's actual supplier or customer contract.
The reference is not a statewide average or a quote for current service.
Source URLs, snapshot, SHA256 and effective dates remain in the public profile;
the source dates need not match the load weather year or OGE's reference year.

The full tariff, all rates and all weekday/weekend month-hour tables are known
at Strategy construction. Use `config.price_schedule` / `obs.energy_price` for
energy prices. `obs.period` is a descriptive ordering of energy prices within
the month; legacy `day_type` and `is_summer` fields do not define US pricing.
Current/future realized load, PV and weather stay hidden.

The bill is energy + monthly demand + fixed fees. The all-hours demand charge
uses each month's highest hourly import; every TOU demand component uses its
own monthly maximum within that period. Add all applicable components.
`config.demand_period_schedule` gives each hour's TOU demand period (-1 if
absent). `obs.demand_charge_rate` is the current flat-plus-TOU rate for
information, not a replacement for separately billed monthly peaks.
`retail_tariff.flat_demand_rates`, `demand_rates`, `demand_weekday/weekend` and
the billing-month schedule specify the full demand calculation.

Demand uses hourly maxima, approximating subhourly utility metering. Calendar
patterns use fixed local standard time; holiday/DST exceptions are not
inferred. Model assumptions and source eligibility waivers are explicit in
reference_notes. Unsupported source charges are not silently zeroed.
There is no Taiwan contracted-capacity or 2x/3x overage calculation, and no
export compensation. Monthly/daily fixed fees enter both the strategy and
no-battery baseline bills.

`config.last_year_retail_bills` has twelve rows:
  (month, imported_kWh, maximum_kW, energy_USD, demand_USD, fixed_USD, total_USD)
These use the same reference tariff and physical site under another weather
year. They are simulated reference bills, not a forecast. The legacy Taiwan
`last_year_bills` field is empty on US scenarios.

Each building's savings is (no_battery_bill - strategy_bill) / no_battery_bill.
The score is the equal-weight mean across buildings, never the sum of their
bills. Carbon accounting remains supplementary and cannot change the ranking.
