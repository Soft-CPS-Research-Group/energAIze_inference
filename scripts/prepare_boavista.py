"""Build separate one-minute Boavista candidates from the historical examples."""

import argparse
import json
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
VARIANTS = ("with_flex", "with_flex_community", "without_flex")


def prepare(variant: str, destination: Path) -> Path:
    if variant not in VARIANTS:
        raise ValueError("Unknown Boavista variant")
    name = f"icharging_boavista_{variant}"
    source = EXAMPLES / name
    manifest = json.loads((source / "artifact_manifest.json").read_text())
    (artifact,) = manifest["agent"]["artifacts"]
    cfg = artifact["config"]
    env = manifest["environment"]
    chargers = cfg["chargers"]
    names = [cid for cid in env["action_names"] if cid in chargers]
    if (
        len(names) != 19 or set(names) != set(chargers)
        or set(env["action_names"]) - set(names) != {"b_1", "b_2"}
        or cfg["max_board_kw"] != 55
        or set(cfg["line_limits"]) != {"L1", "L2", "L3"}
        or any(line["limit_kw"] != 18.333 for line in cfg["line_limits"].values())
    ):
        raise ValueError("Review the Boavista outlet inventory and allocation limits")
    cfg.update(board_limit_scope="charger_setpoints", control_interval_minutes=1, action_order=names)
    env["action_names"] = names
    # Rebuild by outlet name. Legacy battery columns differ between variants.
    env["action_bounds"] = [[{
        "low": [0.0] * len(names),
        "high": [chargers[cid]["max_kw"] for cid in names],
    }]]
    manifest["metadata"].update(
        run_name=f"{name}_60s", bundle_version="boavista-60s-v1", alias_mapping_path="aliases.json"
    )
    policy = json.loads((source / "policy_agent_0.json").read_text())
    if policy["rules"] or any(policy["default_actions"].values()):
        raise ValueError("Review modified fallback actions before building the candidates")
    policy["default_actions"] = dict.fromkeys(names, 0.0)
    output = destination / (name + "_60s")
    output.mkdir(parents=True, exist_ok=False)
    for filename, data in (
        ("artifact_manifest.json", manifest),
        ("policy_agent_0.json", policy),
        ("aliases.json", json.loads((source / "aliases.json").read_text())),
    ):
        (output / filename).write_text(json.dumps(data, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    for variant in VARIANTS:
        print(prepare(variant, args.destination))
