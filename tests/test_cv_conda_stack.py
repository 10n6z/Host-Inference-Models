"""The no-Docker Computer Vision stack: host registry rendering and the gpu003 GPU policy."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import yaml

ROOT = Path(__file__).parents[1]


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


render_registry = _load("render_host_registry", "scripts/render-host-registry.py")
gpu_ownership = _load("gpu_ownership_gpu003", "scripts/check-gpu-ownership.py")

POLICY = ROOT / "config/gpu-policy.gpu003.yaml"
CARD_0 = "GPU-f81c76bf-74e1-b8a6-e281-5b50b2040658"
CARD_1 = "GPU-43bac1d8-d523-5b94-23ab-70f14f377a6d"
CARD_2 = "GPU-af7ce623-40e3-2e5d-6078-9c609a67a3a6"
CARD_3 = "GPU-0279c0e8-8327-de05-c0f7-2ae0e9d2b21d"
ALL_CARDS = [CARD_0, CARD_1, CARD_2, CARD_3]
STACK_SERVICES = [
    "vision-planner",
    "vision-ocr",
    "vision-detection",
    "vision-grounding-dino",
    "vision-yolox",
    "vision-video",
]
DETECTOR_CARD_SERVICES = ("vision-detection", "vision-grounding-dino", "vision-yolox", "vision-video")
DETECTOR_REQUIREMENTS = [
    ROOT / "services" / name / "requirements.txt"
    for name in ("vision-detection", "vision-grounding-dino", "vision-yolox")
]


PLANNER_SOCK = "/gpt-lab/long/computer-vision/run/vision-planner.sock"  # docs/computer-vision/gpu003-conda.md


def _expected_ports() -> dict[str, int]:
    """Vision ports from the gateway registry; the rasterizer's from the gateway's
    DOCUMENT_RASTERIZER_URL default (8130); the gateway's from the README (9000).
    The planner has no port: it listens on PLANNER_SOCK."""
    services = yaml.safe_load((ROOT / "model-gateway/registry.yaml").read_text())["services"]
    ports = {name: urlsplit(services[name]["base_url"]).port for name in STACK_SERVICES if name != "vision-planner"}
    return {**ports, "document-rasterizer": 8130, "model-gateway": 9000}


def _stub(path: Path, body: str) -> None:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)


def test_status_reports_every_service_on_its_localhost_port(tmp_path):
    # tmux knows cv-vision-ocr and cv-model-gateway; vision-ocr answers /health on
    # its port and the planner only through its socket.
    _stub(tmp_path / "tmux", 'case "$3" in =cv-vision-ocr|=cv-model-gateway) exit 0 ;; esac\nexit 1\n')
    _stub(tmp_path / "curl", f"""case "$*" in
  *"--unix-socket {PLANNER_SOCK} http://localhost/health") exit 0 ;;
esac
for a; do url="$a"; done
[ "$url" = http://127.0.0.1:8120/health ]
""")
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/cv-conda-stack.sh"), "status"],
        capture_output=True, text=True, env=env, check=True,
    )
    rows = {name: (state, url) for name, state, url in (line.split() for line in result.stdout.splitlines())}
    assert rows.pop("vision-planner") == ("healthy", PLANNER_SOCK)
    assert {name: urlsplit(url).port for name, (_, url) in rows.items()} == _expected_ports()
    assert all(urlsplit(url).hostname == "127.0.0.1" for _, url in rows.values())
    states = {name: state for name, (state, _) in rows.items()}
    assert states.pop("vision-ocr") == "healthy"
    assert states.pop("model-gateway") == "session"
    assert set(states.values()) == {"down"}


def test_render_points_vision_models_at_localhost():
    registry = yaml.safe_load((ROOT / "model-gateway/registry.yaml").read_text())
    rendered = render_registry.render(registry, STACK_SERVICES)

    assert set(rendered["services"]) == set(STACK_SERVICES)
    # vision-video serves gateway routes, not registry models.
    assert {entry["service"] for entry in rendered["models"].values()} == set(STACK_SERVICES) - {"vision-video"}
    assert rendered["services"]["vision-video"]["base_url"] == "http://127.0.0.1:8128"
    for required in ("pp-ocr-v4", "rtdetr-r50vd", "yolox-s", "grounding-dino", "vision-planner"):
        assert required in rendered["models"]
    assert rendered["models"]["pp-ocr-v4"]["endpoint"] == "http://127.0.0.1:8120/generate/ocr/paddle"
    assert (
        rendered["models"]["vision-planner"]["endpoint"]
        == "http://127.0.0.1:8126/v1/chat/completions"
    )
    assert rendered["services"]["vision-planner"]["base_url"] == "http://127.0.0.1:8126"
    # Everything but the URLs is carried over untouched.
    assert rendered["models"]["rtdetr-r50vd"]["fields"] == registry["models"]["rtdetr-r50vd"]["fields"]


def test_render_rejects_unknown_service():
    with pytest.raises(ValueError, match="not in registry"):
        render_registry.render({"services": {}, "models": {}}, ["vision-ocr"])


def test_render_cli_writes_file(tmp_path):
    dest = tmp_path / "registry.yaml"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/render-host-registry.py"),
            "--services",
            "vision-ocr",
            str(ROOT / "model-gateway/registry.yaml"),
            str(dest),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "wrote" in result.stdout
    assert set(yaml.safe_load(dest.read_text())["models"]) == {"pp-ocr-v4"}


def test_gpu003_policy_keeps_stack_on_cards_2_and_3():
    _, workloads = gpu_ownership.load_policy(POLICY)
    for name in STACK_SERVICES:
        assert set(workloads[name].allowed_gpu_uuids) <= {CARD_2, CARD_3}, name
    assert workloads["vision-planner"].allowed_gpu_uuids == workloads["vision-ocr"].allowed_gpu_uuids == (CARD_2,)
    for name in DETECTOR_CARD_SERVICES:
        assert workloads[name].allowed_gpu_uuids == (CARD_3,)


@pytest.mark.parametrize("service", STACK_SERVICES)
def test_gpu003_policy_accepts_every_visible_card(service):
    report = gpu_ownership.check_gpu_ownership(POLICY, [], service, ALL_CARDS)
    assert report.violations == ()


def test_gpu003_planner_and_ocr_share_card_2():
    rows = [
        gpu_ownership.GpuProcess(CARD_2, 11, "VLLM::EngineCore", 20000),
        gpu_ownership.GpuProcess(CARD_2, 12, "/gpt-lab/long/computer-vision/envs/vision-ocr/bin/python", 2000),
        gpu_ownership.GpuProcess(CARD_0, 13, "/gpt-lab/long/selfdistill/.venv-vllm/bin/python", 40000),
    ]
    for target in (None, "vision-planner", "vision-ocr"):
        report = gpu_ownership.check_gpu_ownership(POLICY, rows, target, ALL_CARDS)
        assert report.blocking_pids == (), target


def test_gpu003_detectors_share_card_3():
    rows = [gpu_ownership.GpuProcess(CARD_3, 21, "/gpt-lab/long/computer-vision/envs/vision-detection/bin/python", 3000)]
    for target in DETECTOR_CARD_SERVICES:
        report = gpu_ownership.check_gpu_ownership(POLICY, rows, target, ALL_CARDS)
        assert report.blocking_pids == (), target


def test_gpu003_foreign_process_on_stack_card_blocks_start():
    rows = [gpu_ownership.GpuProcess(CARD_3, 31, "/gpt-lab/long/rl8b/.venv/bin/python", 30000)]
    report = gpu_ownership.check_gpu_ownership(POLICY, rows, "vision-detection", ALL_CARDS)
    assert report.blocking_pids == (31,)
    # ...and an OCR process wandering onto the detector card is foreign there too.
    rows = [gpu_ownership.GpuProcess(CARD_3, 32, "/gpt-lab/long/computer-vision/envs/vision-ocr/bin/python", 2000)]
    report = gpu_ownership.check_gpu_ownership(POLICY, rows, "vision-yolox", ALL_CARDS)
    assert report.blocking_pids == (32,)


def _pins(path: Path) -> dict[str, str]:
    lines = (line.split("#")[0].strip() for line in path.read_text().splitlines())
    pins = {}
    for line in filter(None, lines):
        name = line.split("=")[0].split(">")[0].split("<")[0].strip().lower()
        pins[name] = line[len(name):]
    return pins


@pytest.mark.parametrize("requirements", DETECTOR_REQUIREMENTS, ids=lambda p: p.parent.name)
def test_detector_requirements_match_the_env_y0_upgraded(requirements):
    # The vision-detection env runs vision-video too: trackers 2.7.2 needs numpy>=2.0.2,
    # and `setup` must not put numpy back to 1.26.4 under it.
    pins = _pins(requirements)
    assert pins["numpy"] == "==2.2.6"
    assert pins["supervision"] == "==0.34.3"
    assert pins["av"] == "==18.1.1"
    assert pins["rich"] == ">=13.0.0"
    assert pins["jsonargparse"] == ">=4.48.0,<5"
    assert pins["docstring-parser"] == ">=0.17"
    # trackers is installed --no-deps by setup: as a requirement it would pull
    # opencv-python in beside opencv-python-headless.
    assert "trackers" not in pins


def test_setup_installs_trackers_without_its_dependencies():
    script = (ROOT / "scripts/cv-conda-stack.sh").read_text()
    assert '"$ENVS/vision-detection/bin/python" -m pip install --no-deps "trackers==2.7.2"' in script


def test_gateway_accepts_100_mb_video_assets():
    # Video uploads go through POST /assets; the design bounds them at 100 MB.
    script = (ROOT / "scripts/cv-conda-stack.sh").read_text()
    assert f"GATEWAY_MAX_ASSET_BYTES={100 * 1024 * 1024}" in script
