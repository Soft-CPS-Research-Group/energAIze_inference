"""Bundle device requirements are immutable and fail before activation."""

import json

import pytest
from fastapi.testclient import TestClient

from app.adapters.tensorrt_session import _single_sample_shape
from app.main import create_app
from tests.test_preparation import setup, store_and_prepare, codes
from tests.test_execution import bound_setup, onnx_identity, run


@pytest.mark.parametrize("shape", [(1, 4), (-1, 4)])
def test_tensorrt_executes_one_sample_for_fixed_and_symbolic_batches(shape):
    assert _single_sample_shape(shape) == (1, 4)


@pytest.mark.parametrize("shape", [(2, 4), (0, 4), (1, -1), (-1, -1), (1, 0), (4,), (1, 4, 1)])
def test_tensorrt_rejects_shapes_without_a_fixed_single_sample_width(shape):
    with pytest.raises(ValueError, match="fixed positive width"):
        _single_sample_shape(shape)


@pytest.mark.parametrize("device,expected", [
    ("cpu", None), ("gpu", "provider_unavailable"),
    ("auto", "execution_device_unsupported"), (None, "execution_device_unsupported"),
])
def test_bundle_device_is_enforced_during_preparation(bound_setup, device, expected):
    settings, config, request, manifest, _, write = bound_setup
    onnx_identity(bound_setup)
    manifest["agent"]["artifacts"][0]["config"]["execution_device"] = device
    write()
    # An explicit CPU bundle takes precedence over deployment defaults.
    settings.onnx_execution_providers = ["UnavailableDefault"]
    with TestClient(create_app(config=settings)) as client:
        candidate = store_and_prepare(client, config, request)
        if expected:
            assert candidate["state"] == "rejected"
            assert expected in codes(candidate), candidate
        else:
            assert candidate["state"] == "ready", candidate
            assert candidate["requested_onnx_providers"] == ["CPUExecutionProvider"]
            assert candidate["validated_providers"] == ["CPUExecutionProvider"]
            # Changing the source bundle cannot change the prepared snapshot.
            manifest["agent"]["artifacts"][0]["config"]["execution_device"] = "gpu"
            write()
            result = run(client, candidate, {"observations": {"non_shiftable_load": 2}})
            assert result.status_code == 200, result.text
            assert result.json()["providers"] == ["CPUExecutionProvider"]


def test_gpu_flag_does_not_claim_missing_native_runtime(bound_setup, monkeypatch):
    from app.adapters.tensorrt_session import TensorRTSession
    settings, config, request, manifest, _, write = bound_setup
    onnx_identity(bound_setup)
    settings.tensorrt_enabled = True
    manifest["agent"]["artifacts"][0]["config"]["execution_device"] = "gpu"
    write()
    def missing():
        raise RuntimeError("CUDA device unavailable")
    monkeypatch.setattr(TensorRTSession, "probe", missing)
    with TestClient(create_app(config=settings)) as client:
        candidate = store_and_prepare(client, config, request)
        assert candidate["state"] == "rejected"
        assert "provider_unavailable" in codes(candidate)
        assert candidate["validated_providers"] == []


def test_device_cannot_be_hidden_in_external_config(bound_setup):
    settings, config, request, manifest, bundle, write = bound_setup
    onnx_identity(bound_setup)
    manifest["agent"]["artifacts"][0]["config"]["config_path"] = "runtime.json"
    (bundle / "runtime.json").write_text(json.dumps({"execution_device": "gpu"}))
    write()
    with TestClient(create_app(config=settings)) as client:
        candidate = store_and_prepare(client, config, request)
        assert "device_override_unsupported" in codes(candidate)


def test_jetpack_tensorrt_and_server_torch_cuda_are_independent(setup, monkeypatch):
    from types import SimpleNamespace
    from app.adapters import hardware
    from tests.test_preparation import AUTH

    monkeypatch.setenv("ALGORITHMS_RUNTIME_PYTHON", "/opt/algorithms/bin/python")
    monkeypatch.setattr(hardware, "_tensorrt_available", lambda: True)
    calls = []

    def cuda_probe(args, **kwargs):
        calls.append(args[0])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(hardware.subprocess, "run", cuda_probe)
    monkeypatch.setenv("ALGORITHMS_TORCH_BACKEND", "cpu")
    settings = setup[0]
    settings.tensorrt_enabled = True
    endpoint = "/admin/v1/status?policy_devices=true"
    with TestClient(create_app(config=settings, gpu_probe=lambda: False)) as client:
        assert client.get(endpoint).status_code == 401
        assert client.get(endpoint, headers=AUTH).json()["policy_accelerators"] == {
            "torch_cuda": False, "onnx_gpu": True,
        }
        assert calls == []
        monkeypatch.setenv("ALGORITHMS_TORCH_BACKEND", "cu124")
        settings.tensorrt_enabled = False
        assert client.get(endpoint, headers=AUTH).json()["policy_accelerators"] == {
            "torch_cuda": True, "onnx_gpu": False,
        }
        assert calls == ["/opt/algorithms/bin/python"]
