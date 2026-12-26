# Energized-Shell Readiness & BTM Microgrid Bridging (`readiness/`)

**What it is:** A coherent-cluster-gated electrical delivery model quantifying utility interconnection queues, Large Power Transformer (LPT) and MV/LV switchgear lead times, stranded-silicon financing carry cost, behind-the-meter (BTM) microgrid bridging break-even, and useful accelerator-hours per energized facility MW.

**Who uses it:** AI infrastructure capacity planners, energy managers, and compute finance teams qualifying energized-shell commitments before signing hardware tranches.

## Run in 60 seconds (clean clone, stdlib Python 3.11+)

```bash
python3 -m readiness.cli demo
python3 -m unittest discover -s readiness -p 'test_*.py' -v
```

## Evidence Labels & Limits
- **`ASSUMPTION`:** Utility queue (156–338 wk), LPT (120–168 wk), switchgear (40–84 wk), and BTM microgrid (52–104 wk) ranges are dated public-study assumptions.
- **`SIMULATED`:** All stranded-silicon costs, BTM break-even numbers, and gate verdicts (`PASS_GRID` / `CONDITIONAL_BTM_BRIDGE` / `REFUSE_STRANDED`) are deterministic offline models.
- Coherent-cluster rule: multi-site pooling, undated parameters, future dates, and accelerator counts exceeding `max_accelerators_per_fabric` are refused fail-closed.
