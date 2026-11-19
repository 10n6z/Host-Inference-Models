from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "servers"))

import config  # noqa: E402


class _ListsItsFiles:
    def __init__(self, model_path: Path, files: list[Path]):
        self.model_path = str(model_path)
        self._files = files

    def weight_files(self) -> list[str]:
        return [str(f) for f in self._files]


def test_listed_weight_files_replace_the_folder_total(tmp_path):
    for name, size in {"used.safetensors": 300, "other_variant.safetensors": 5000}.items():
        (tmp_path / name).write_bytes(b"\0" * size)

    owner = _ListsItsFiles(tmp_path, [tmp_path / "used.safetensors", tmp_path / "missing.safetensors"])

    assert config._model_weight_bytes(owner) == 300


class _FakePipeline:
    def __init__(self):
        self.components = {}


class _RunnerWithSecondPipeline:
    def __init__(self):
        self.pipe = _FakePipeline()
        self.img2img = _FakePipeline()  # shares the pipe's weights, like SDXL-Lightning

    def load(self):
        return self.pipe


def test_eviction_drops_every_pipeline_a_runner_holds(monkeypatch):
    import types

    runner = _RunnerWithSecondPipeline()
    module = types.ModuleType("routes.fake_eviction")
    module.runner = runner
    monkeypatch.setitem(sys.modules, "routes.fake_eviction", module)

    config._free_all_cached_pipelines()

    assert runner.img2img is None
