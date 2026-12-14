"""Reproduce the two observation pairs with the inputs available at each site."""

import json
import math
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.rbc import icharging
from app.settings import Settings
from scripts import prepare_boavista as hq
from scripts import prepare_sao_mamede as sm
from tests.bundles._icharging_shared import LINE_GROUPS, TRI_PHASE, post_inference


def session(name, row):
    # The observer supplies occupancy without identities or preference records.
    kw = row["power"]
    assert math.isfinite(kw) and kw >= 0
    known = str(row.get("electric_vehicle")).strip().lower() not in ("", "none", "null", "nan", "0", "0.0")
    return {"power": kw, "electric_vehicle": name if known or kw > 0 else ""}


def test_boavista_archives_without_preferences(tmp_path, monkeypatch):
    quiet = SimpleNamespace(debug=lambda *a, **k: None, info=lambda *a, **k: None)
    monkeypatch.setattr(icharging, "get_logger", lambda: quiet)
    models = []
    for name in ("without_flex", "with_flex"):
        path = hq.prepare(name, tmp_path) / "artifact_manifest.json"
        cfg = json.loads(path.read_text())["agent"]["artifacts"][0]["config"]
        if cfg["strategy"] == "breaker_only":
            models.append(icharging.BreakerOnlyRuntime(icharging.BreakerOnlyConfig.from_dict(cfg)))
        else:
            models.append(icharging.IchargingBreakerRuntime(icharging.IchargingRuntimeConfig.from_dict(cfg)))
    outlets = set().union(*LINE_GROUPS.values())
    compared = skipped = occupied = 0
    peak = 0
    for source in (hq.EXAMPLES / "icharging_boavista_with_flex" / "datasets").glob("*.json"):
        for record in json.loads(source.read_text()):
            sessions = record["charging_sessions"]
            if set(sessions) != outlets:
                skipped += 1
                continue
            payload = {"timestamp": record["timestamp"]["$date"], "solar_generation": record["solar_generation"]}
            count = 0
            for name, row in sessions.items():
                values = session(name, row)
                count += bool(values["electric_vehicle"])
                for key, value in values.items():
                    payload[f"charging_sessions.{name}.{key}"] = value
            main, shadow = (model.allocate(payload) for model in models)
            assert main == shadow and set(main) == outlets
            total = math.fsum(main.values())
            assert total <= 55
            for group in LINE_GROUPS.values():
                assert math.fsum(main[cid] / TRI_PHASE.get(cid, 1) for cid in group) <= 18.333
            for cid, value in main.items():
                low, high = (8, 10) if cid in TRI_PHASE else (1.6, 4.6)
                assert low <= value <= high
            compared += 1
            occupied += count > 0
            peak = max(peak, total)
    assert (compared, skipped, occupied, peak) == (5391, 4322, 822, 53)


def test_factory_recordings_only_mapped_outlet(tmp_path):
    records = json.loads((sm.EXAMPLES / "exemplos_mensagem_SaoMamede_2303.json").read_text())
    assert len(records) == 10
    mapped = {sm.OUTLET, "M1123089-5_1", "M1123089-6_1"}
    for variant in sm.VARIANTS:
        path = sm.prepare(variant, tmp_path) / "artifact_manifest.json"
        settings = Settings(_env_file=None, manifest_path=path, allowed_bundle_root=tmp_path)
        with TestClient(create_app(config=settings, gpu_probe=lambda: False)) as client:
            for record in records:
                source = record["observations"]
                rows = source["charging_sessions"]
                assert all(row["power"] == 0 for key, row in rows.items() if key not in mapped)
                features = {
                    "charging_sessions": {key: session(key, rows[key]) for key in mapped},
                    "solar_generation": source["solar_generation"],
                    "electric_vehicles": {},
                }
                actions = post_inference(client, {"timestamp": record["timestamp"], "observations": features})
                assert set(actions) == {sm.OUTLET}
                assert 8 <= actions[sm.OUTLET] <= 50
