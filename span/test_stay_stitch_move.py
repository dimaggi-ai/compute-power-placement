"""Stay/stitch/move invariants. Every asserted number was measured against the
model, not predicted. Run: python3 test_stay_stitch_move.py"""
import dataclasses
import math

from stay_stitch_move import (Circuit, Hall, SpanJob, allreduce_cut, ledger,
                              pipeline_cut, stitch_tax)

JOB = SpanJob()                       # 405B, 16,384 GPUs, one week at full size
DEADLINED = dataclasses.replace(JOB, deadline_h=200.0)
CIRCUIT = Circuit()                   # 400G, 2 ms metro RTT


def _opt(led, name):
    return next(o for o in led["options"] if o["option"].startswith(name))


def test_the_two_cuts_are_different_regimes():
    """A pipeline cut is a few percent; an all-reduce cut eats most of both
    halls. Same circuit, same halls, same job."""
    tp = stitch_tax(JOB, CIRCUIT, pipeline_cut(JOB))
    ta = stitch_tax(JOB, CIRCUIT, allreduce_cut(JOB))
    assert 0.01 < tp < 0.05, tp                       # measured 0.0165
    assert ta > 0.8, ta                               # measured 0.8663


def test_the_allreduce_tax_is_payload_not_latency():
    """A zero-latency circuit changes nothing: the all-reduce tax is the
    gradient payload against the circuit's bandwidth, so no shorter fibre
    rescues it — only ~10x the bandwidth would even dent it."""
    ta = stitch_tax(JOB, CIRCUIT, allreduce_cut(JOB))
    ta_zero_rtt = stitch_tax(JOB, Circuit(rtt_ms=0.0), allreduce_cut(JOB))
    assert abs(ta - ta_zero_rtt) < 0.001, (ta, ta_zero_rtt)
    ta_10x = stitch_tax(JOB, Circuit(gbps=4000.0), allreduce_cut(JOB))
    assert 0.3 < ta_10x < 0.5, ta_10x                 # measured 0.393 — still ruinous


def test_a_job_that_fits_no_hall_stitches_or_escalates_on_the_cut():
    """The scale-across case: neither hall alone can host the job. With a
    pipeline cut the stitch is the only feasible option; with an all-reduce
    cut nothing is feasible and the ledger says escalate — the named cut
    decides whether scale-across exists at all."""
    home, away = Hall("A", free_gpus=8192), Hall("B", free_gpus=10000)
    led = ledger(DEADLINED, home, away, CIRCUIT, pipeline_cut(DEADLINED))
    assert led["decision"] == "stitch"
    assert not _opt(led, "stay")["feasible"] and not _opt(led, "move")["feasible"]
    led2 = ledger(DEADLINED, home, away, CIRCUIT, allreduce_cut(DEADLINED))
    assert led2["decision"] == "escalate"


def test_a_pipeline_stitch_costs_percent_an_allreduce_stitch_costs_multiples():
    """Per useful GPU-hour against the buy reference: the pipeline stitch is a
    ~2% premium; the all-reduce stitch is ~7.5x. This is W2's dollar ledger —
    'rent a circuit' and 'buy in-hall' as comparable numbers."""
    home, away = Hall("A", free_gpus=8192), Hall("B", free_gpus=10000)
    led = ledger(JOB, home, away, CIRCUIT, pipeline_cut(JOB))
    ref = _opt(led, "buy")["dollars_per_useful_gpu_h"]
    pipe = _opt(led, "stitch")["dollars_per_useful_gpu_h"]
    assert 1.0 < pipe / ref < 1.05, pipe / ref        # measured 1.021
    led2 = ledger(JOB, home, away, CIRCUIT, allreduce_cut(JOB))
    ar = _opt(led2, "stitch")["dollars_per_useful_gpu_h"]
    assert ar / ref > 5, ar / ref                     # measured 7.49


def test_stitching_for_cheaper_power_is_dominated():
    """The ../calc echo, one level up: with no capacity shortage, a stitch to
    reach cheaper power loses to BOTH staying and moving — it pays the tax and
    the circuit without escaping the expensive hall."""
    home = Hall("A", free_gpus=20000, price_mwh=60)
    away = Hall("B", free_gpus=20000, price_mwh=30)
    led = ledger(JOB, home, away, CIRCUIT, pipeline_cut(JOB))
    stitch = _opt(led, "stitch")["dollars"]
    assert stitch > _opt(led, "stay")["dollars"]
    assert stitch > _opt(led, "move")["dollars"]
    assert led["decision"] != "stitch"


def test_a_home_spike_favors_move_over_stitch_over_stay():
    """Power scarcity at home: the stitch's home half keeps paying spike
    prices for the whole run, so a full move wins whenever the away hall can
    host the job; staying at full size is worst of all."""
    home = Hall("A", free_gpus=20000, spike_price_mwh=5000, spike_hours_per_week=12)
    away = Hall("B", free_gpus=20000)
    led = ledger(DEADLINED, home, away, CIRCUIT, pipeline_cut(DEADLINED))
    assert led["decision"] == "move"
    m, st, sy = (_opt(led, n)["dollars"] for n in ("move", "stitch", "stay"))
    assert m < st < sy, (m, st, sy)


def test_without_a_deadline_shrinking_wins_on_dollars():
    """Under perfect scaling (which flatters it, and the note says so), the
    shrunk job spends the same GPU-hours and merely takes twice the calendar:
    it is the cheapest option in dollars. The case for the stitch is the
    calendar, not the meter."""
    home, away = Hall("A", free_gpus=8192), Hall("B", free_gpus=20000)
    led = ledger(JOB, home, away, CIRCUIT, pipeline_cut(JOB))
    assert led["decision"] == "stay"
    stay = _opt(led, "stay")
    assert stay["duration_h"] == 2 * JOB.hours_at_full + JOB.reload_h
    # with the deadline the same scenario flips to move (away CAN host here)
    led2 = ledger(DEADLINED, home, away, CIRCUIT, pipeline_cut(DEADLINED))
    assert led2["decision"] == "move"


def test_every_option_delivers_the_same_useful_work():
    """The ledger's unit is the useful GPU-hour: dollars_per_useful_gpu_h x
    useful work reproduces each option's total, so no option quietly delivers
    less than the job."""
    home, away = Hall("A", free_gpus=8192), Hall("B", free_gpus=10000)
    led = ledger(JOB, home, away, CIRCUIT, pipeline_cut(JOB))
    for o in led["options"]:
        if o["feasible"]:
            assert math.isclose(o["dollars_per_useful_gpu_h"] * JOB.useful_gpu_hours,
                                o["dollars"], rel_tol=1e-3), o


def test_the_buy_reference_is_never_the_decision():
    """buy-in-hall is the floor the options are judged against, not a verdict:
    the scarce hall by definition cannot sell the hour."""
    home, away = Hall("A", free_gpus=8192), Hall("B", free_gpus=10000)
    for cut in (pipeline_cut(JOB), allreduce_cut(JOB)):
        led = ledger(JOB, home, away, CIRCUIT, cut)
        assert not led["decision"].startswith("buy")


def test_migration_mechanics_match_the_calc_model():
    """One repo, one migration: the span job's downtime and cost reproduce
    ../calc/move_vs_stay.py for the same inputs (0.644 h, ~$26.5k)."""
    assert math.isclose(JOB.migration_downtime_h, 0.644, abs_tol=1e-3)
    assert math.isclose(JOB.migration_cost_dollars, 26508, rel_tol=1e-3)


def test_a_destination_that_fits_the_job_makes_move_swallow_the_stitch():
    """Checked over a 3x3 sample (deficit 0, 25, 50%; spikes 0, 12, 24 h/wk):
    when the away hall can host the ENTIRE job, the stitch never
    wins a single cell — a one-off migration beats a recurring tax every time.
    The stitch is what you do when no hall is big enough, not a discount move."""
    away = Hall("B", free_gpus=20000)
    for spike in (0.0, 12.0, 24.0):
        for d in (0.0, 0.25, 0.5):
            h = Hall("A", free_gpus=int(DEADLINED.gpus_needed * (1 - d)),
                     spike_price_mwh=5000.0, spike_hours_per_week=spike)
            led = ledger(DEADLINED, h, away, CIRCUIT, pipeline_cut(DEADLINED))
            assert led["decision"] != "stitch", (spike, d, led["decision"])


def test_decision_grid_has_no_stitch_when_destination_fits_the_whole_job():
    """Exercise all 625 cells of run.py's decision grid, not just nine samples.

    numpy.linspace(0, stop, 25) uses these steps and fixes the final endpoint;
    spelling them out keeps this standalone model test free of plotting imports.
    The 60%-capacity control is the actual plotted scenario and must contain a
    stitch, so the comparison does not pass merely because stitch disappeared.
    """
    job = SpanJob(deadline_h=200.0)
    deficits = [i * (0.6 / 24) for i in range(24)] + [0.6]
    spikes = [i * (24.0 / 24) for i in range(24)] + [24.0]
    whole = Hall("B", free_gpus=job.gpus_needed)
    plotted = Hall("B", free_gpus=int(job.gpus_needed * 0.6))
    count = plotted_stitches = 0
    for spike in spikes:
        for deficit in deficits:
            home = Hall("A", free_gpus=int(job.gpus_needed * (1 - deficit)),
                        spike_price_mwh=5000.0, spike_hours_per_week=spike)
            actual = ledger(job, home, whole, CIRCUIT, pipeline_cut(job))
            assert actual["decision"] != "stitch", (spike, deficit, actual)
            control = ledger(job, home, plotted, CIRCUIT, pipeline_cut(job))
            plotted_stitches += control["decision"] == "stitch"
            count += 1
    assert count == 625
    assert plotted_stitches > 0


def test_when_no_hall_can_sum_to_the_job_the_ledger_escalates():
    """The knife edge the decision map shows at its far right: two halls that
    together are ONE GPU short of the job leave nothing feasible under the
    deadline, and the ledger says escalate rather than rounding the job down."""
    home = Hall("A", free_gpus=6553)
    away = Hall("B", free_gpus=int(DEADLINED.gpus_needed * 0.6))   # 9830
    assert home.free_gpus + away.free_gpus == DEADLINED.gpus_needed - 1
    led = ledger(DEADLINED, home, away, CIRCUIT, pipeline_cut(DEADLINED))
    assert led["decision"] == "escalate"


def test_stitch_transition_can_miss_a_deadline_that_compute_alone_meets():
    job = dataclasses.replace(JOB, deadline_h=171.0)
    led = ledger(job, Hall("home", 8192), Hall("away", 10000), CIRCUIT, pipeline_cut(job))
    assert not _opt(led, "stitch")["feasible"], led
    assert led["decision"] == "escalate", led
    recovered = ledger(dataclasses.replace(job, deadline_h=171.47), Hall("home", 8192),
                       Hall("away", 10000), CIRCUIT, pipeline_cut(job))
    assert recovered["decision"] == "stitch", recovered
    assert _opt(recovered, "stitch")["duration_h"] == 171.5


def test_shrunk_stay_reload_can_miss_a_deadline_and_recover():
    job = dataclasses.replace(JOB, deadline_h=336.2)
    led = ledger(job, Hall("home", 8192), Hall("away", 0), CIRCUIT, pipeline_cut(job))
    assert not _opt(led, "stay")["feasible"], led
    assert led["decision"] == "escalate", led
    recovered = ledger(dataclasses.replace(job, deadline_h=336.5), Hall("home", 8192),
                       Hall("away", 0), CIRCUIT, pipeline_cut(job))
    assert recovered["decision"] == "stay", recovered
    assert _opt(recovered, "stay")["duration_h"] == 336.5


def test_move_cannot_round_elapsed_down_to_meet_a_deadline():
    job = dataclasses.replace(JOB, deadline_h=168.62)
    led = ledger(job, Hall("home", 0), Hall("away", JOB.gpus_needed), CIRCUIT, pipeline_cut(job))
    assert not _opt(led, "move")["feasible"], led
    assert "elapsed duration 168.644h" in _opt(led, "move")["note"], led
    assert led["decision"] == "escalate", led
    recovered = ledger(dataclasses.replace(job, deadline_h=168.65), Hall("home", 0),
                       Hall("away", JOB.gpus_needed), CIRCUIT, pipeline_cut(job))
    assert recovered["decision"] == "move", recovered
    assert _opt(recovered, "move")["duration_h"] == 168.6


def test_full_size_stay_cannot_round_elapsed_up_to_refuse_a_deadline():
    job = dataclasses.replace(JOB, hours_at_full=168.06, deadline_h=168.08, reload_h=50.0)
    led = ledger(job, Hall("home", JOB.gpus_needed), Hall("away", 0), CIRCUIT, pipeline_cut(job))
    assert _opt(led, "stay")["feasible"], led
    assert led["decision"] == "stay", led
    assert _opt(led, "stay")["duration_h"] == 168.1  # display only, no reload at full size


def test_exact_elapsed_threshold_and_adjacent_floats_for_each_option():
    # Binary-exact fixture: four hours of work, a 0.5 h reload, no WAN state,
    # and a pipeline cut with 0.25 s overhead per 1 s step (five compute hours).
    job = SpanJob(params_b=0.0, gpus_needed=4, hours_at_full=4.0, step_time_s=1.0)
    circuit = Circuit(rtt_ms=0.0, gbps=8.0)
    cut = pipeline_cut(job, activation_gb_per_step=0.25)
    for option, home_count, elapsed in (("stay", 2, 8.5), ("stay", 4, 4.0),
                                        ("stitch", 2, 5.5), ("move", 0, 4.5)):
        for deadline, feasible in ((math.nextafter(elapsed, -math.inf), False),
                                   (elapsed, True), (math.nextafter(elapsed, math.inf), True)):
            led = ledger(dataclasses.replace(job, deadline_h=deadline), Hall("home", home_count),
                         Hall("away", 4), circuit, cut)
            row = _opt(led, option)
            assert row["feasible"] is feasible, (option, elapsed, deadline, led)
            if not feasible:
                assert all(row[key] is None for key in ("dollars", "duration_h", "dollars_per_useful_gpu_h")), row
                assert f"elapsed duration {elapsed}h" in row["note"], row
            assert _opt(led, "buy")["feasible"]  # the reference is not scheduled
        # Preserve the historical zero sentinel alongside the default None.
        zero = ledger(dataclasses.replace(job, deadline_h=0.0), Hall("home", home_count),
                      Hall("away", 4), circuit, cut)
        unbounded = ledger(job, Hall("home", home_count), Hall("away", 4), circuit, cut)
        assert zero == unbounded, (zero, unbounded)


def test_zero_transition_and_insufficient_capacity_do_not_invent_time_or_capacity():
    job = SpanJob(params_b=0.0, gpus_needed=4, hours_at_full=4.0, reload_h=0.0)
    circuit = Circuit(rtt_ms=0.0)
    cut = pipeline_cut(job, activation_gb_per_step=0.0)
    led = ledger(job, Hall("home", 2), Hall("away", 4), circuit, cut)
    assert [_opt(led, option)["duration_h"] for option in ("stay", "stitch", "move")] == [8.0, 4.0, 4.0]
    for home, away in ((0, 0), (0, 3), (2, 1)):
        refused = ledger(dataclasses.replace(job, deadline_h=4.0), Hall("home", home),
                         Hall("away", away), circuit, cut)
        assert refused["decision"] == "escalate", refused
        assert not any(o["feasible"] for o in refused["options"][:3]), refused


def test_elapsed_correction_preserves_existing_compute_and_transition_dollar_charges():
    # Frozen synthetic baseline: adding calendar transition time must not charge
    # another compute, power or circuit interval on top of existing transition costs.
    led = ledger(JOB, Hall("home", 8192), Hall("away", 20000), CIRCUIT, pipeline_cut(JOB))
    assert list(led) == ["decision", "stitch_tax", "cut", "capacity_deficit_gpus", "options"]
    assert [row["option"] for row in led["options"]] == ["stay", "stitch", "move", "buy-in-hall (reference)"]
    for row in led["options"]:
        assert list(row) == ["option", "feasible", "dollars", "duration_h", "dollars_per_useful_gpu_h", "note"]
    expected = {"stay": (7122731.0, 2.5877), "stitch": (7261051.0, 2.6380),
                "move": (7138999.0, 2.5936), "buy": (7112491.0, 2.5840)}
    for option, (dollars, per_useful) in expected.items():
        row = _opt(led, option)
        assert row["dollars"] == dollars, row
        assert row["dollars_per_useful_gpu_h"] == per_useful, row
    assert [_opt(led, option)["duration_h"] for option in ("stay", "stitch", "move")] == [336.5, 171.5, 168.6]



def _refuses(call, field):
    try:
        call()
    except ValueError as exc:
        assert field in str(exc), str(exc)
    else:
        raise AssertionError('expected ValueError for ' + field)


def test_price_refusal_and_recovery():
    for field in ('price_mwh', 'spike_price_mwh'):
        for value in (float('nan'), float('inf'), -float('inf'), True, '60', None, 10**1000):
            kwargs = {field:value}
            bad = Hall('bad', 20000, **kwargs)
            _refuses(lambda: bad.expected_price_mwh(), field)
            _refuses(lambda: ledger(JOB, bad, Hall('away', 20000), CIRCUIT, pipeline_cut(JOB)), field)
            _refuses(lambda: ledger(JOB, Hall('home', 20000), bad, CIRCUIT, pipeline_cut(JOB)), field)
    assert Hall('negative', 20000, -20, -10, 84).expected_price_mwh() == -15
    assert ledger(JOB, Hall('home', 20000, -10), Hall('away', 20000, 0), CIRCUIT, pipeline_cut(JOB))['decision'] == 'stay'


def test_horizon_refusal_keeps_deadline_sentinels():
    for value in (-1, float('nan'), float('inf'), True, '24'):
        _refuses(lambda: Hall('h', 20000, spike_hours_per_week=value).expected_price_mwh(), 'spike_hours_per_week')
        for field in ('hours_at_full', 'deadline_h'):
            job = dataclasses.replace(JOB, **{field:value})
            _refuses(lambda: ledger(job, Hall('h', 20000), Hall('a', 20000), CIRCUIT, pipeline_cut(job)), field)
    a = ledger(JOB, Hall('h', 20000), Hall('a', 20000), CIRCUIT, pipeline_cut(JOB))
    b = ledger(dataclasses.replace(JOB, deadline_h=0), Hall('h', 20000), Hall('a', 20000), CIRCUIT, pipeline_cut(JOB))
    assert a == b


def test_nonfinite_price_cost_refused_before_verdict():
    _refuses(lambda: ledger(JOB, Hall('h', 20000, 1e308), Hall('a', 20000), CIRCUIT, pipeline_cut(JOB)), 'finite')


def test_numpy_spike_horizons_used_by_published_plot_are_preserved():
    import numpy as np
    for price in (np.float64(-20), np.int64(0), np.float32(60)):
        assert Hall('h', 20000, price).expected_price_mwh() == float(price)
    for price in (np.float64('nan'), np.float64('inf'), np.bool_(True)):
        _refuses(lambda: Hall('h', 20000, price).expected_price_mwh(), 'price_mwh')
    _refuses(lambda: ledger(JOB, Hall('h', 20000, np.float64(1e308)), Hall('a', 20000), CIRCUIT, pipeline_cut(JOB)), 'finite')
    for h in np.linspace(0, 24, 25):
        actual = Hall('h', 20000, spike_price_mwh=5000, spike_hours_per_week=h).expected_price_mwh()
        expected = Hall('h', 20000, spike_price_mwh=5000, spike_hours_per_week=float(h)).expected_price_mwh()
        assert actual == expected
    _refuses(lambda: Hall('h', 20000, spike_hours_per_week=np.bool_(True)).expected_price_mwh(), 'spike_hours_per_week')


def test_unavailable_hall_price_still_refused_and_corrected():
    home = Hall('home-test', 20000)
    away = Hall('away-test', 0, price_mwh=float('nan'))
    _refuses(lambda: ledger(JOB, home, away, CIRCUIT, pipeline_cut(JOB)), 'away.price_mwh')
    repaired = dataclasses.replace(away, price_mwh=30)
    result = ledger(JOB, home, repaired, CIRCUIT, pipeline_cut(JOB))
    assert result['decision'] == 'stay'
    assert math.isfinite(_opt(result, 'stay')['dollars'])
    bad_home = dataclasses.replace(home, price_mwh=float('nan'))
    _refuses(lambda: ledger(JOB, bad_home, repaired, CIRCUIT, pipeline_cut(JOB)), 'home.price_mwh')
    for role in ('home', 'away'):
        bad = dataclasses.replace(home if role == 'home' else repaired, spike_price_mwh=float('nan'))
        args = (bad, repaired) if role == 'home' else (home, bad)
        _refuses(lambda: ledger(JOB, *args, CIRCUIT, pipeline_cut(JOB)), role + '.spike_price_mwh')


def test_nonprice_nan_cannot_become_a_ledger_verdict():
    bad_job = dataclasses.replace(JOB, kw_per_gpu=float('nan'))
    _refuses(lambda: ledger(bad_job, Hall('home', 20000), Hall('away', 20000), CIRCUIT, pipeline_cut(bad_job)), 'finite')


def test_distinct_inventories_required_before_pricing():
    job = SpanJob(deadline_h=180)
    home = Hall("A", 8192)
    for away in (home, Hall("A", 9000), Hall(" A ", 8192), Hall("", 8192), Hall(None, 8192)):
        _refuses(lambda: ledger(job, home, away, CIRCUIT, pipeline_cut(job)), "hall_id")
    short = ledger(job, home, Hall("B", 8191), CIRCUIT, pipeline_cut(job))
    assert short["decision"] == "escalate"
    valid = ledger(job, home, Hall("B", 8192), CIRCUIT, pipeline_cut(job))
    assert valid["decision"] == "stitch" and valid["stitch_tax"] == 0.0165


def test_aliased_inventories_cannot_supply_a_stitch():
    job = SpanJob(deadline_h=180)
    cut = pipeline_cut(job)

    def decide(a, b):
        return ledger(job, Hall(a, 8192), Hall(b, 8192), CIRCUIT, cut)

    for a, b in (("A", "a"), ("Hall-1", "HALL-1"), ("hall-1", "hall-1\u200b"),
                 ("A", "\uff21"), ("rack-1", "r\u0430ck-1")):
        _refuses(lambda: decide(a, b), "hall_id")
        _refuses(lambda: decide(b, a), "hall_id")
    for bad in (" B", "B ", "B\n", "B C", "\x00", "B\u200b", "B\u00a0", True):
        _refuses(lambda: decide("A", bad), "away.hall_id")
        _refuses(lambda: decide(bad, "A"), "home.hall_id")
    recovered = decide("Hall-1.a_2", "hall-2.a_2")
    assert recovered["decision"] == "stitch" and recovered["stitch_tax"] == 0.0165


def test_bad_counts_and_transfer_rates_refused():
    home, away = Hall("A", 8192), Hall("B", 8192)
    cut = pipeline_cut(JOB)
    for value in (-1, True, 0.5, float("inf")):
        _refuses(lambda: ledger(JOB, home, Hall("B", value), CIRCUIT, cut), "free_gpus")
        bad = dataclasses.replace(JOB, gpus_needed=value)
        _refuses(lambda: ledger(bad, home, away, CIRCUIT, cut), "gpus_needed")
    for field in ("wan_gbps", "step_time_s", "hours_at_full", "gpus_needed"):
        bad = dataclasses.replace(JOB, **{field: 0})
        _refuses(lambda: ledger(bad, home, away, CIRCUIT, cut), field)


def test_cut_cannot_create_negative_or_infinite_overhead():
    home, away = Hall("A", 8192), Hall("B", 8192)
    cut = pipeline_cut(JOB)
    for value in (-400, 0, True, "400", math.inf, math.nan, 10**400):
        bad = Circuit(gbps=value)
        _refuses(lambda: stitch_tax(JOB, bad, cut), "gbps")
        _refuses(lambda: ledger(JOB, home, away, bad, cut), "gbps")
    _refuses(lambda: stitch_tax(JOB, Circuit(rtt_ms=-1), cut), "rtt_ms")
    _refuses(lambda: stitch_tax(JOB, CIRCUIT, pipeline_cut(JOB, -1)), "gb_over_cut_per_step")
    _refuses(lambda: stitch_tax(JOB, CIRCUIT, dataclasses.replace(cut, crossings_per_step=-1)),
             "crossings_per_step")
    _refuses(lambda: stitch_tax(JOB, CIRCUIT, pipeline_cut(JOB, 1e308)), "finite")
    assert stitch_tax(JOB, Circuit(rtt_ms=0), pipeline_cut(JOB, 0)) == 0


def test_stitch_requires_gpus_in_both_halls():
    for home in range(3):
        for away in range(3):
            job = SpanJob(gpus_needed=1)
            row = ledger(job, Hall("A", home), Hall("B", away), CIRCUIT, pipeline_cut(job))
            assert _opt(row, "stay")["feasible"] == (home > 0)
            assert _opt(row, "move")["feasible"] == (away > 0)
            assert not _opt(row, "stitch")["feasible"], row
            assert _opt(row, "stitch")["dollars"] is None
    for needed, home, away in [(2, 1, 1), (3, 3, 1), (3, 1, 2)]:
        job = SpanJob(gpus_needed=needed)
        row = ledger(job, Hall("A", home), Hall("B", away), CIRCUIT, pipeline_cut(job))
        assert _opt(row, "stitch")["feasible"], row
        assert f"{needed-away} GPUs home + {away} away" in _opt(row, "stitch")["note"]


def test_power_and_cost_inputs_checked_even_when_option_unavailable():
    home, away = Hall("A", 20000, price_mwh=-20), Hall("B", 0)
    cut = pipeline_cut(JOB)
    for bad in (-1, True, "1", math.nan, math.inf, 10**400):
        for field in ("kw_per_gpu", "dollars_per_gpu_h", "egress_per_gb"):
            job = dataclasses.replace(JOB, **{field: bad})
            _refuses(lambda: ledger(job, home, away, CIRCUIT, cut), field)
        circuit = Circuit(hold_dollars_per_h=bad)
        _refuses(lambda: ledger(JOB, home, away, circuit, cut), "hold_dollars_per_h")
    job = SpanJob(kw_per_gpu=0, dollars_per_gpu_h=0, egress_per_gb=0)
    valid = ledger(job, home, away, Circuit(hold_dollars_per_h=0), cut)
    assert valid["decision"] == "stay" and _opt(valid, "stay")["dollars"] == 0


if __name__ == "__main__":
    for fn in sorted(k for k in dir() if k.startswith("test_")):
        globals()[fn]()
        print(f"ok {fn}")
    print("all stay/stitch/move tests passed")
