# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Qwen4Exp's plans match their reviewed snapshots.

The modules are plain data and are loaded by path, so this runs without vLLM.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType

_MODEL_DIR = Path(__file__).resolve().parents[3] / "src/vllm_torchtpu/models/qwen4_exp"
_SNAPSHOT_DIR = _MODEL_DIR / "validation/plan_snapshots"


def _load(rel_path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"qwen4_exp_{rel_path.replace('/', '_')[:-3]}", _MODEL_DIR / rel_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PLANS = _load("plans.py").PLANS
VARIANTS = _load("variants.py").VARIANTS
EXPERIMENTAL_VARIANTS = _load("experimental/variants.py").EXPERIMENTAL_VARIANTS
PROFILES = _load("experimental/profiles.py").PROFILES


@pytest.mark.parametrize("name", sorted(PLANS))
def test_plan_equals_its_snapshot(name: str) -> None:
    path = _SNAPSHOT_DIR / f"{name}.json"
    assert path.is_file(), f"commit validation/plan_snapshots/{name}.json"
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    assert snapshot.pop("plan") == name
    assert snapshot == PLANS[name]


def test_every_snapshot_has_a_plan() -> None:
    assert {p.stem for p in _SNAPSHOT_DIR.glob("*.json")} == set(PLANS)


@pytest.mark.parametrize("name", sorted(PLANS))
def test_plan_serves_a_supported_variant(name: str) -> None:
    assert PLANS[name]["variant"] in VARIANTS


def test_supported_and_experimental_variants_are_disjoint() -> None:
    assert not set(VARIANTS) & set(EXPERIMENTAL_VARIANTS)


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_profile_names_a_known_variant(name: str) -> None:
    assert PROFILES[name]["variant"] in set(VARIANTS) | set(EXPERIMENTAL_VARIANTS)
