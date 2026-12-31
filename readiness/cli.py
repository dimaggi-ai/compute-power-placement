"""CLI for Energized-Shell Delivery Readiness & BTM Microgrid Bridging Engine."""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from typing import Optional, Sequence

from readiness.energized_shell import (
    BtmBridgeSpec,
    DatedMetric,
    FabricEnvelope,
    GridMepSchedule,
    evaluate_energized_shell,
)


def default_campus_envelope(accelerators: int = 16384) -> FabricEnvelope:
    return FabricEnvelope(
        fabric_id="site-west-coherent-16k",
        single_coherent_site=True,
        accelerators=accelerators,
        max_accelerators_per_fabric=DatedMetric(32768, "Single-site 3-tier coherent fabric limit", "2026-06-01"),
        scale_up_domain_size=DatedMetric(72, "Rack-scale NVLink-72 domain datasheet", "2026-01-15", "EXTERNAL"),
        scale_up_bw_gbps_unidir=DatedMetric(
            7200.0,
            "Rack-scale NVLink unidirectional per-accelerator bandwidth (900 GB/s = 7200 Gbit/s)",
            "2026-01-15",
            "EXTERNAL",
        ),
        scale_out_bw_gbps=DatedMetric(400.0, "400G scale-out NIC spec", "2026-01-15", "EXTERNAL"),
        scale_out_oversubscription=DatedMetric(1.0, "Non-blocking rail-optimized fabric", "2026-06-01"),
        checkpoint_bw_gbps=DatedMetric(
            3200.0,
            "Cluster parallel-filesystem / NVMe checkpoint fabric aggregate bandwidth (400 GB/s = 3200 Gbit/s)",
            "2026-06-01",
            "ASSUMPTION",
        ),
        it_kw_per_accelerator=DatedMetric(1.4, "Rack-scale accelerator + host TDP envelope", "2026-06-01"),
        pue=DatedMetric(1.20, "Direct-to-chip liquid cooling target PUE", "2026-06-01"),
        network_storage_overhead_fraction=DatedMetric(0.14, "Leaf/spine switches + NVMe storage power share", "2026-06-01"),
        failure_domains=("substation-a", "substation-b", "power-hall-1", "power-hall-2"),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="energized-shell", description="Grid-to-cluster energized-shell readiness gate")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="Evaluate reference coherent campus under grid-only vs BTM microgrid bridge")

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        env = default_campus_envelope()
        ref = datetime.date(2026, 12, 26)
        sched = GridMepSchedule(
            silicon_delivery_weeks=70.0,
            utility_interconnection_weeks=208.0,
            lpt_transformer_weeks=140.0,
            mv_lv_switchgear_weeks=64.0,
        )
        res = evaluate_energized_shell(env, sched, BtmBridgeSpec(enabled=True), reference_date=ref)
        print(json.dumps(res.to_dict(), indent=2, allow_nan=False))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
