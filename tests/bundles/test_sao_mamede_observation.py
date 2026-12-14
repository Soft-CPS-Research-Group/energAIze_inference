import json

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import Settings
from scripts.prepare_sao_mamede import OUTLET, VARIANTS, prepare
from tests.bundles._icharging_shared import post_inference


@pytest.mark.parametrize("variant", VARIANTS)
def test_factory_one_minute(variant, tmp_path):
    directory = prepare(variant, tmp_path)
    path = directory / "artifact_manifest.json"
    cfg = json.loads(path.read_text())["agent"]["artifacts"][0]["config"]
    assert cfg["control_interval_minutes"] == 1
    assert cfg["board_limit_scope"] == "charger_setpoints"
    assert not any(key.startswith("site_meter") for key in cfg)
    with pytest.raises(FileExistsError):
        prepare(variant, tmp_path)
    config = Settings(_env_file=None, manifest_path=path, allowed_bundle_root=tmp_path)
    with TestClient(create_app(config=config, gpu_probe=lambda: False)) as client:
        for occupied in (False, True):
            inputs = {"solar_generation": 1.0, "charging_sessions": {
                OUTLET: {"power": 15 if occupied else 0, "electric_vehicle": "x" if occupied else ""},
                "M1123089-5_1": {"power": 10, "electric_vehicle": "y"},
                "M1123089-6_1": {"power": 0, "electric_vehicle": ""},
            }, "electric_vehicles": {}}
            frame = {"timestamp": "2026-12-14T10:00:00Z", "observations": inputs}
            actions = post_inference(client, frame)
            assert set(actions) == {OUTLET}
            assert 8 <= actions[OUTLET] <= 50
            if not occupied:
                assert actions[OUTLET] == 8
            inputs["solar_generation"] = 100
            assert post_inference(client, frame) == actions
