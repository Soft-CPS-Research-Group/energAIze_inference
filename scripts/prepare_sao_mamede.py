"""One-minute comparison for the one mapped outlet of the legacy controlled group.

The two M1123089 connectors are measured only. Neither transformer headroom
nor battery dispatch can be inferred from the three available measurements.
"""

import argparse
import json
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SOURCE = EXAMPLES / "icharging_sao_mamede_without_virtual_battery"
VARIANTS = {"without_virtual_battery": "icharging_breaker", "breaker_only": "breaker_only"}
OUTLET = "BB000SMI_1"


def prepare(variant: str, destination: Path) -> Path:
    strategy = VARIANTS[variant]
    manifest = json.loads((SOURCE / "artifact_manifest.json").read_text())
    (artifact,) = manifest["agent"]["artifacts"]
    cfg = artifact["config"]
    device = cfg["chargers"]["BB000SMI"]
    if (
        cfg["strategy"] != "icharging_breaker"
        or cfg["session_merge_map"] != {"BB000SMI": [OUTLET, "BB000SMI_2"]}
        or device["max_kw"] != 50 or device["min_kw"] != 8
        or set(cfg["unmanaged_session_groups"]) != {"M1123089-5", "M1123089-6"}
    ):
        raise ValueError("Review São Mamede charger grouping and technical limits")
    for key in ("site_meter_import_key", "site_meter_export_key", "session_merge_map",
                "emit_session_source_actions", "unmanaged_session_groups"):
        del cfg[key]
    # The historical 50 kW is an observation envelope, never a site limit.
    cfg.update(
        strategy=strategy, board_limit_scope="charger_setpoints", control_interval_minutes=1,
        max_board_kw=device["max_kw"], min_connected_kw=device["min_kw"],
        chargers={OUTLET: dict(device, line="allocation")},
        line_limits={"allocation": {"limit_kw": device["max_kw"], "chargers": [OUTLET]}},
        action_order=[OUTLET],
    )
    manifest["environment"].update(
        action_names=[OUTLET], action_bounds=[[{"low": [0.0], "high": [device["max_kw"]]}]]
    )
    name = f"icharging_sao_mamede_{variant}_60s"
    manifest["metadata"].update(
        run_name=name, bundle_version="sao-mamede-observation-60s-v1",
        alias_mapping_path="aliases.json", description="Observer only. BB000SMI_1 allocation.",
    )
    output = destination / name
    output.mkdir(parents=True, exist_ok=False)
    for filename, data in (
        ("artifact_manifest.json", manifest),
        ("policy_agent_0.json", {"rules": [], "default_actions": {OUTLET: 0.0}}),
        ("aliases.json", json.loads((SOURCE / "aliases.json").read_text())),
    ):
        (output / filename).write_text(json.dumps(data, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    for variant in VARIANTS:
        print(prepare(variant, args.destination))
