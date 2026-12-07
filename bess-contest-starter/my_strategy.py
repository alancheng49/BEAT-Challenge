"""Starter template for a BESS contest submission.

Copy this file, edit `Strategy`, upload it. This docstring is the full API
reference: everything you are handed, and everything you may return.

============================================================================
THE CONTRACT
============================================================================
  - Define a class named exactly `Strategy`.
  - __init__(self, config)   setup for one building. `config` is described below.
  - act(self, obs) -> float  called once per slot, in order (this contest
        runs HOURLY slots -- read config.slot_length_h, never assume).
        Return the BESS power you want, in kW:
            > 0  charge        < 0  discharge        0  idle
        The simulator clips your request to what is physically feasible.

THE RULES
  - STRICTLY CAUSAL. You see the last 24 h and the full known price
    schedule, plus the published typical carbon schedule when supplied.
    You NEVER see future load or PV -- and that includes the hour
    you are dispatching right now: its realized average only exists once the
    hour has elapsed, so it arrives as NaN (GOTCHA 4). Nowcasting it is part
    of the game.
  - No network. No filesystem -- with ONE exception: if you uploaded a model
    weights file with your code, it is mounted read-only at
        /submission/weights.bin
    exactly the bytes you uploaded, any format (.npz, .pt, ...). The size
    cap is the one the upload page states -- it has been changed between
    events, so build against that figure, never a number quoted here.
    It is ONE file -- not one array: np.savez holds any number of arrays under
    names, and a torch state_dict holds a whole model. If you need something
    neither can carry, upload a zip and open it here with
    zipfile.ZipFile(PATH). Load it once in __init__:
        import os
        PATH = "/submission/weights.bin"
        if os.path.exists(PATH):                       # local runs: use your own path
            w = np.load(PATH, allow_pickle=False)      # or torch.load(PATH,
                                                       #    map_location="cpu",
                                                       #    weights_only=True)
    Use raw-array formats (npz / torch state_dict). Do NOT ship sklearn
    pickles -- they break across library versions and will fail inside the
    sandbox, costing you an upload.
  - THE SANDBOX ENVIRONMENT IS EXACTLY (Python 3.12):
        numpy==2.5.1   pandas==2.3.3   scipy==1.18.0   scikit-learn==1.9.0
        cvxpy==1.9.2 (solvers: osqp==1.1.3, clarabel==0.11.1, scs==3.2.11)
        PuLP==2.9.0 (bundled CBC)      torch==2.13.0 (CPU-only)
        joblib==1.5.3
    Develop against these versions -- especially for torch: its save format is
    NOT forward-compatible, so weights saved by a NEWER torch than 2.13 may
    fail to load here. numpy .npz files are version-stable and the safest.
    No other solvers: Gurobi/CPLEX/MOSEK are absent (licensed solvers cannot
    run in a no-network sandbox) -- cvxpy defaults or PuLP's CBC cover the
    same ground at this problem size. Single-threaded BLAS/torch.
  - The dataset is split by BUILDING: training buildings are downloadable
    for local practice; hidden public buildings determine the live leaderboard;
    hidden private buildings determine the final standings. Uploads run on the
    public buildings; after the deadline, your final picks run on the private
    buildings. Training buildings are never scored by the server. See the Rules
    and Dataset pages for the current building counts and final-pick rules.
  - Each building runs independently for one year (8,760 hourly slots), with
    a fresh Strategy instance and its own config, battery and initial SoC.
    Each role's score is the equal-weight mean of its buildings' savings
    against running those same buildings with no battery.
  - The organiser sets the wall-clock budget PER BUILDING, covering that
    building's whole run. A crash, timeout or invalid return in any building
    fails the upload or final pick being scored. Read the current cap on the
    Rules page and check local runs with --set ./training --budget-s <cap>.
    A per-slot solve can still time out when repeated across the whole year.

ABOUT THE NUMBERS BELOW
  Types and meanings are fixed. Values shown below are examples for a building.
  Battery, PV and tariff can differ between buildings; the tariff MODE and
  the horizon can also change between datasets. Read what you need from `config`; never
  hardcode these.

  TWO TARIFF MODES. A building with `config.retail_tariff` set is billed on a
  published US commercial tariff (USD) -- every building in the current US
  contest. A building without one is billed on the Taiwan (Taipower) contract
  model from earlier contests. Each section below covers the US mode first;
  the Taiwan-only parts are marked as such and can be skipped in a US contest.

============================================================================
`config` -- passed once to __init__          (36 fields)
============================================================================
Battery
    capacity_kwh          float   e.g. 2000.0   nominal capacity -- usable = (soc_max_frac - soc_min_frac) x this
    power_max_kw          float   e.g. 500.0    |power| ceiling, charge or discharge
    charge_efficiency     float   e.g. 0.95
    discharge_efficiency  float   e.g. 0.95
    soc_min_frac          float   e.g. 0.10     floor, as a fraction of capacity
    soc_max_frac          float   e.g. 1.00     ceiling
    initial_soc_frac      float   e.g. 0.50     SoC at slot 0

Time
    slot_length_h         float   e.g. 1.0      60 minutes
    horizon_slots         int     e.g. 8760     one building's year in this set;
                                                read config for other datasets

US tariff -- applies when config.retail_tariff is supplied
    retail_tariff         immutable public RetailTariff: source utility/rate,
                          source dates, energy_rates and weekday/weekend 12x24
                          schedules, monthly flat/TOU demand and fixed fees.
                          reference_region/id/notes identify the shared state
                          scenario and its declared adaptations. The source
                          utility need not be this building's actual supplier.
    price_schedule        tuple[float, ...]  known USD/kWh for every slot
    period_schedule       tuple[str, ...]    "peak" | "partial_peak" | "offpeak":
                          a DESCRIPTIVE ranking of each month's energy prices
                          (cheapest = offpeak, dearest = peak). The numeric
                          price_schedule is what you are billed on.
    billing_month_schedule tuple[int, ...]  each slot's billing month, as an
                          ordinal: (year-1)*12 + month-1. Demand peaks reset
                          when it changes; `ordinal % 12` indexes the 12-entry
                          retail_tariff.flat_demand_rates.
    demand_period_schedule tuple[int, ...]  known TOU demand period IDs; -1 if absent
    demand_rate_schedule  tuple[float, ...]  current flat + TOU rate (informational)
    contract_capacity_kw  0.0: no Taiwan contract or 2x/3x overage in US mode
    Each all-hours/TOU component bills its OWN monthly maximum hourly import;
    add all demand components, energy and fixed fees. A per-slot demand rate
    does not by itself determine the demand bill. Flat energy/no-demand
    reference profiles are also valid. All prices, profiles and notes are public;
    current/future realized loads, PV and weather remain hidden.

Taiwan tariff (TAIWAN MODE ONLY) -- applies when config.retail_tariff is None
    demand_charge_rate    float   223.60 in summer, 166.90 outside it.
                                  Charged per kW of CONTRACTED capacity, every
                                  month, used or not.
    contract_capacity_kw  float   e.g. 900.0    the grid-import contract (read it;
                                  it is set by the dataset, not by you).
                                  Billed every month at demand_charge_rate,
                                  used or not. If a MONTH'S PEAK import exceeds
                                  it (Taipower 超約用電), the excess kW are
                                  surcharged on the capacity rate: 2x up to +10%
                                  over the contract, 3x beyond. The kWh price is
                                  never affected. Only the month's single highest
                                  slot matters -- one bad hour costs the same as
                                  a whole month over the line.
                                  0.0 means no contract (the month's peak kW is
                                  billed at demand_charge_rate instead).
    price_schedule        tuple[float, ...]  energy price (NT$/kWh) for EVERY slot
    period_schedule       tuple[str, ...]    "peak" | "partial_peak" | "offpeak",
                                  Taipower's own time-of-use periods

Grid
    grid_import_limit_kw  float   e.g. 1e9      effectively unlimited
    grid_export_limit_kw  float   e.g. 0.0      NO EXPORT -- surplus PV is curtailed
    feed_in_price         float   e.g. 0.0

Mode
    reveal_current_slot   bool    False here    see GOTCHA 4 -- this contest
                                                does NOT reveal the current slot

Site -- a real-deployment site sheet (what an engineer commissioning this building
would know). ALL OPTIONAL: None on a dataset that does not supply them -- every
scenario shipped before this contest, and most single-building datasets after it.
Read defensively, e.g. `if config.pv_kwp is not None:` -- never assume these are set.
    building_type         str | None    e.g. "Office"
    climate_zone          str | None    e.g. "3A"            ASHRAE climate zone
    state                 str | None    e.g. "CA"             two-letter code
    floor_area_class      str | None    e.g. "100k-200k"      one of "<25k", "25k-50k",
                                        "50k-100k", "100k-200k", "200k-500k", ">=500k"
                                        (square feet)
    latitude_deg          int | None    e.g. 37               county's position,
    longitude_deg         int | None    e.g. -122             rounded to whole degrees
    pv_kwp                float | None  e.g. 450.0            the PV plant size, 1 kWp

Last year -- the SAME building under a different weather year: a guide, not a
forecast (GOTCHA 7). Exactly one of the two is filled; the other is ().
    last_year_retail_bills tuple of 12 rows, US mode:
                          (month, import_kWh, peak_kW, energy_USD, demand_USD,
                          fixed_USD, total_USD) -- simulated on this building's
                          own reference tariff, kWh net of PV.
    last_year_bills       TAIWAN MODE ONLY -- () in US mode.
                          tuple[tuple[int, float, float, float, float, float], ...]
                          12 rows, one per month 1-12: (month, peak_kwh,
                          partial_peak_kwh, saturday_partial_peak_kwh,
                          offpeak_kwh, max_demand_kw) -- what a Taipower
                          high-voltage bill prints. kWh is net grid import (PV
                          already netted out, never negative); partial_peak_kwh
                          is weekdays only, Saturday's partial-peak hours
                          (priced about half) are their own column.

Carbon -- optional published grid scenario. () / None when a dataset has none.
    carbon_intensity_schedule_kg_per_kwh
                          tuple[float, ...]   kg CO2e/kWh for EVERY slot; known upfront
    carbon_source         str | None          e.g. "OGE v0.8.0"
    carbon_reference_year int | None          e.g. 2019; grid reference year
    carbon_region         str | None          regional reference (e.g. CISO), a
                                              scenario proxy for the site
    carbon_profile_id     str | None          identifies the versioned profile
    carbon_method         str | None          "month_hour" for the typical profile

  A month_hour profile repeats the same 24-hour curve on every day within
  each month, in local STANDARD time. Its source year describes the grid
  scenario; the building's load/weather can come from another year. The
  schedule is a published input, available like the tariff, and conveys no
  future realized load, PV or weather. Carbon is summed from each hour's
  grid imports times that hour's coefficient. Ranking remains based on bills.

  price_schedule and period_schedule are the COMPLETE schedule for the whole
  horizon, handed to you upfront. Time-of-use is known, not forecast. Read
  `energy_price` itself, never infer cost from `period` alone: in US mode the
  label only ranks prices within a month, and a US tariff may have one flat
  price all year (no spread to arbitrage at all). In Taiwan mode, too, summer
  Saturday `partial_peak` (e.g. NT$2.60) is nearly as cheap as offpeak.

============================================================================
`obs` -- passed to act() every slot           (37 fields)
============================================================================
Time (12)
    timestamp             str     abstract calendar, e.g. "Y01-03-15T14:00" --
                                  the dataset carries NO real dates
    slot_index            int     0 .. horizon_slots-1
    slot_of_day           int     0 .. 23 at hourly slots
    hour                  int     0 .. 23
    minute                int
    day                   int
    month                 int
    day_of_week           int     0 = Monday
    is_weekend            bool
    is_summer             bool    Taipower's summer, May 16 - Oct 15 -- a Taiwan
                                  calendar flag; it does NOT define US pricing
    day_type              str     "weekday" | "saturday" | "offpeak_day"
                                  (Taiwan calendar; US weekend rows are Sat + Sun)
    slot_length_h         float

Tariff (6)
    energy_price          float   price for THIS slot
    period                str     "peak" | "partial_peak" | "offpeak"
    demand_charge_rate    float   US: this hour's flat + TOU rate, informational
    contract_capacity_kw  float   Taiwan 超約 line; zero in US reference scenarios
    price_schedule        tuple[float, ...]   the same full schedule as config
    period_schedule       tuple[str, ...]

Battery (2)
    soc_kwh               float
    soc_frac              float

This slot (3) -- ALL NaN when reveal_current_slot is False (it is, here):
the hour's realized averages don't exist until the hour ends. Nowcast from
history (GOTCHA 4).
    load_kw               float
    pv_kw                 float
    net_load_kw           float   load - pv

Last 24 h (6 tuples, oldest first -- ALWAYS covering 24 hours, so 24
entries at hourly slots; the length is 24h / slot_length_h, fixed)
    load_history_kw
    pv_history_kw
    net_load_history_kw
    grid_import_history_kw
    bess_power_history_kw       what was APPLIED, not what you asked for
    soc_history_kwh

Running totals (2)
    running_peak_import_kw  float  THIS BILLING MONTH's all-hours peak so far.
                                   Resets to 0 at every month boundary. In US
                                   mode that is what a flat (all-hours) demand
                                   charge bills; each TOU
                                   demand period has its own monthly peak, which
                                   you track yourself (the shipped policy shows
                                   how). In Taiwan mode the 超約 surcharge reads
                                   each month's final value (GOTCHA 1).
    cumulative_energy_cost  float

Weather (4) -- observed, not forecast. Present only on a building whose dataset
carries it; () / NaN on one that doesn't (most single-building datasets). The two
quantities are one feature, always both present or both absent. Same shape as
load/pv: NaN on the current slot while reveal_current_slot is False, real values in
the 24h history.
    temp_c                 float   NaN while reveal_current_slot is False, or this
                                   dataset has no weather
    ghi_wm2                float   NaN while reveal_current_slot is False, or this
                                   dataset has no weather
    temp_history_c         tuple[float, ...]   () when this dataset has no weather
    ghi_history_wm2        tuple[float, ...]   () when this dataset has no weather

Carbon (2) -- known typical scenario, supplied only when the dataset has it.
    carbon_intensity_kg_per_kwh
                           float   this slot's known kg CO2e/kWh, including when
                                   reveal_current_slot is False; NaN when absent
    carbon_intensity_schedule_kg_per_kwh
                           tuple[float, ...]   same full known schedule as config;
                                               () when absent

============================================================================
GOTCHAS -- these cost points
============================================================================
1. READ THE BILLING MODEL -- it differs by building. In US mode the bill is
   energy + demand + fixed fees, all declared in config.retail_tariff. Each
   demand component (all-hours, and every TOU period) bills its OWN monthly
   maximum hourly import, so ONE bad hour sets that component's charge for the
   whole month -- and a peak already set cannot be undone, only not exceeded.
   Charging at full power overnight can RAISE a month's peak and cost more than
   the arbitrage it chased. Energy may be flat (nothing to arbitrage) or TOU,
   and battery losses eat thin spreads. Fixed fees enter both your bill and
   the idle baseline, so they never move your savings. Compare the demand
   rates (USD/kW) against the energy spread (USD/kWh) building by building:
   which one is worth chasing changes from tariff to tariff.

   In Taiwan mode the capacity charge on the contract
   (config.contract_capacity_kw, e.g. 900 kW) is fixed -- you cannot save it.
   What you CAN move is the 超約 surcharge: every month whose single highest
   hourly import exceeds the contract pays 2x the capacity rate on the excess
   up to +10%, 3x beyond, and only the month's MAXIMUM matters. Shaving a
   peak can save up to 3x the capacity rate per kW, while a kWh of arbitrage
   earns a few NT$. Watch obs.running_peak_import_kw.

2. HISTORY ALWAYS COVERS 24 HOURS (24 entries at hourly slots) -- even at
   slot 0, where it is BACK-FILLED with repeated slot-0 values. You never
   need a length guard, but day-one "history" is synthetic and has zero
   variance, so anything measuring variability misbehaves on the first day.

3. REQUESTED != APPLIED. The simulator clips your request (power, SoC,
   no-export, grid limit). To see what actually happened, read
   obs.bess_power_history_kw[-1] on the NEXT slot. It is the only feedback
   channel you have.

4. THE CURRENT SLOT IS NOT REVEALED. config.reveal_current_slot is False in
   this contest: load_kw / pv_kw / net_load_kw arrive as NaN, because a real
   controller at 14:00 cannot know the 14:00-15:00 average -- that number
   only exists at 15:00. Nowcast it from history: net_load_history_kw[0] is
   the same hour yesterday, [-1] is the previous hour; same-(day_type, hour)
   statistics over several days do better. Your nowcast WILL sometimes be
   badly wrong (regime changes) -- that is what safety margins are for
   (GOTCHA 1). Read the flag in __init__ rather than assuming: local runs on
   other scenarios may have it True, and then obs carries real values.

5. MIDDAY PV SURPLUS IS FREE ENERGY -- IF YOU MAKE ROOM. There is no grid
   export: when PV beats the load (negative net_load_kw, common around noon),
   the surplus is curtailed unless the battery absorbs it. A battery still
   full from overnight charging wastes it. Leaving headroom before sunny
   middays is charge with zero grid-energy cost -- cheaper than an offpeak import.

6. THERE IS NO GPU, AND CPU HALF-PRECISION IS SLOW. The sandbox runs a CPU-only
   torch build with no device attached. Two consequences, both of which cost an
   upload:
     - Weights saved on a GPU carry a CUDA device tag. torch.load them with
       map_location="cpu" (as above) and they load fine -- train wherever you
       like. Without it you get "Attempting to deserialize object on a CUDA
       device", and nothing local reproduces it.
     - Code that hardcodes .cuda() or device="cuda" fails whatever the weights
       did. Write device = "cuda" if torch.cuda.is_available() else "cpu".
   fp16/bf16 weights load, but CPU half-precision arithmetic is slow enough to
   put you into the wall-clock cap -- and that failure reads as a timeout, with
   nothing pointing at the dtype. Cast to float32 for inference.

7. LAST YEAR'S BILLS ARE A GUIDE, NOT A FORECAST. config.last_year_retail_bills
   (US mode; config.last_year_bills in Taiwan mode) is the same building under a
   different weather year (same site, same PV, same tariff) -- a guide to its
   shape, not a forecast of this run's bill. Weather
   moves load and PV from one year to the next; treat it as a sizing sanity check
   (does this month's peak look like last year's?), never as a number to subtract
   from or arbitrage against.

8. THE SCORED BUILDINGS RUN UNDER A DIFFERENT WEATHER YEAR THAN THE TRAINING
   ONES. Every training building is simulated under one weather year and every
   scored building under another, so the weather and solar output you see in
   the training download are not what a scored building will see -- not even
   one in the same climate zone. Learn how a building responds to weather;
   do not memorise the training weather itself. For the same reason a training
   building's last-year bills and a scored building's last-year bills come
   from opposite years: use the training pairs to study how a bill differs
   from its associated simulation year, and allow for weather differences
   when scored.

THE SHIPPED STARTER POLICY
  In US mode this readable heuristic compares the known next 24 hours of
  numeric energy prices after round-trip losses. It tracks each flat/TOU
  monthly demand peak independently, uses prior weather-year peaks as a sizing
  reference, and nowcasts load from observed history. Grid charging is limited
  by past import peaks without counting on forecast PV to keep it below them.
  Flat prices without demand charges can correctly result in no dispatch.
  The Taiwan branch retains the contract-defense example below.

  This is a runnable baseline, not an optimal schedule or a savings guarantee.
  Forecast errors, battery losses and demand peaks can still increase the bill.
  No future/current hidden load, PV or weather is used; carbon is supplementary.
"""


import math


class Strategy:
    def __init__(self, config):
        self.config = config
        self.pmax = config.power_max_kw
        self.contract = config.contract_capacity_kw
        self.tariff = getattr(config, "retail_tariff", None)
        # Nowcast errors are one-sided pain (GOTCHA 1): one underestimate at
        # the wrong hour sets the month's peak. Aim a little BELOW the line.
        self.margin = 0.05 * self.contract
        # Public site history is a reference, never this year's hidden load.
        self.reference_peaks = {row[0]: row[2] for row in getattr(config, "last_year_retail_bills", ())}
        self.peaks = {}  # (billing month, demand component) -> observed import peak
        self.has_demand = bool(self.tariff and (
            any(self.tariff.flat_demand_rates) or any(self.tariff.demand_rates)))

    def _demand_components(self, slot):
        """Flat and TOU demand have separate peaks, even when both apply."""
        cfg = self.config
        tariff = self.tariff
        month = cfg.billing_month_schedule[slot]
        components = []
        if tariff.flat_demand_rates[month % 12] > 0:
            components.append((month, -1))
        period = cfg.demand_period_schedule[slot]
        if period >= 0 and tariff.demand_rates[period] > 0:
            components.append((month, period))
        return components

    def _act_us(self, obs):
        cfg = self.config
        t, dt = obs.slot_index, cfg.slot_length_h
        if t > 0:
            # Only the previous hour's realized import is available now. Keying
            # by billing month also prevents a December peak leaking into January.
            for key in self._demand_components(t - 1):
                self.peaks[key] = max(self.peaks.get(key, 0.), obs.grid_import_history_kw[-1])

        # A deliberately small nowcast: yesterday, the last hour, and its trend.
        # No future/current realized load, PV, weather or carbon signal is read.
        history = obs.net_load_history_kw
        net = obs.net_load_kw
        if math.isnan(net):
            net = max(history[0], history[-1], 2 * history[-1] - history[-2])
        net = max(0., net)
        available = max(0., obs.soc_kwh - cfg.soc_min_frac * cfg.capacity_kwh)
        discharge_limit = min(self.pmax, available * cfg.discharge_efficiency / dt)
        components = self._demand_components(t)
        reference = self.reference_peaks.get(obs.month, max(0., max(history)))
        target = reference - min(.1 * reference, .3 * self.pmax)
        if components:
            # A peak already incurred cannot be undone. Save energy for imports
            # that could set a new peak rather than shaving below that sunk charge.
            line = min(max(target, self.peaks.get(key, 0.)) for key in components)
            if net > line:
                return -min(discharge_limit, net - line)

        # The numeric schedule is public. Labels such as "offpeak" alone say
        # nothing about whether the spread covers battery round-trip losses.
        lookahead = max(1, round(24 / dt))
        prices = cfg.price_schedule[t:t + lookahead]
        low, high = min(prices), max(prices)
        profitable = high * cfg.charge_efficiency * cfg.discharge_efficiency > low + 1e-9
        if profitable and obs.energy_price >= high - 1e-9:
            reserve = .2 * cfg.capacity_kwh if self.has_demand else 0.
            energy = max(0., available - reserve) * cfg.discharge_efficiency
            peak_hours = sum(price >= high - 1e-9 for price in prices)
            return -min(self.pmax, net, energy / (max(1, peak_hours) * dt))

        if obs.energy_price > low + 1e-9 or not (profitable or self.has_demand):
            return 0.
        room = max(0., (.9 * cfg.soc_max_frac * cfg.capacity_kwh - obs.soc_kwh)
                   / (cfg.charge_efficiency * dt))
        charge = min(self.pmax, room)
        # Grid charging must fit below EVERY applicable peak already observed.
        # A large all-hours peak is not headroom in a different TOU component.
        # Do not buy that headroom using forecast solar: a cloud can remove it.
        # Nor on a load that is about to ramp: yesterday's next two hours count
        # too, because a charge that lands on the ramp sets the month's peak.
        load = obs.load_history_kw
        load_estimate = max(*load[:3], load[-1], 2 * load[-1] - load[-2])
        for key in components:
            headroom = .9 * self.peaks.get(key, 0.) - 1.1 * load_estimate
            charge = min(charge, max(0., headroom))
        return charge

    def act(self, obs) -> float:
        if self.tariff is not None:
            return self._act_us(obs)
        # Example: hold this hour's import under the contract, arbitrage with
        # what is left. Deliberately simple -- read GOTCHA 1 before building on
        # it (the charge branch already respects the contract line; a bare
        # `return self.pmax` there would set new monthly peaks all winter).
        net = obs.net_load_kw                      # load - pv, this hour
        if math.isnan(net):                        # GOTCHA 4: nowcast it.
            net = obs.net_load_history_kw[0]       # same hour yesterday
        line = self.contract - self.margin         # defend below the contract
        if self.contract > 0 and net > line and obs.soc_frac > 0.12:
            return -min(self.pmax, net - line)
        if obs.period == "peak" and obs.soc_frac > 0.12:
            return -min(self.pmax, max(0.0, net))
        if obs.period == "offpeak" and obs.soc_frac < 0.98:
            # Charging is the risky direction: import = load - pv + charge, and
            # PV can collapse within the hour, so gate on LOAD alone (pv = 0).
            # Discharge errors are engine-clipped (no export); charge overshoot
            # sets the month's peak. This asymmetry is worth internalizing.
            load_est = max(obs.load_history_kw[-1], obs.load_history_kw[0])
            headroom = (line - load_est) if self.contract > 0 else self.pmax
            return max(0.0, min(self.pmax, headroom))
        return 0.0
