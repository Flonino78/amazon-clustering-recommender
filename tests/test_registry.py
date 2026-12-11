"""The registry, the config files and FROZEN_CONFIGS.md must describe the same runs.

No data is read: these checks only look at configs/.
"""

import json
import os
from pathlib import Path

from scripts.run_all import load_registry

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def registry():
    cwd = os.getcwd()
    os.chdir(ROOT)  # registry paths are relative to the repository root
    try:
        return load_registry(CONFIGS / "registry.csv")
    finally:
        os.chdir(cwd)


def test_every_config_file_is_registered_once():
    files = {f"configs/{p.parent.name}/{p.name}" for p in CONFIGS.glob("*/*.json")}
    table = registry()
    assert files == set(table["config"])
    assert table["name"].is_unique


def test_config_files_hold_a_json_object():
    for path in CONFIGS.glob("*/*.json"):
        assert isinstance(json.loads(path.read_text(encoding="utf-8")), dict), path


def test_at_most_one_frozen_configuration_per_model_class():
    table = registry()
    counts = table[table["frozen"]].groupby("model").size()
    assert (counts == 1).all(), counts[counts != 1]


def test_frozen_runs_are_listed_in_frozen_configs():
    text = (CONFIGS / "FROZEN_CONFIGS.md").read_text(encoding="utf-8")
    table = registry()
    for name in table.loc[table["frozen"], "name"]:
        assert f"`{name}`" in text, name


def test_popularity_reference_is_registered():
    table = registry()
    assert "popularity" in set(table["name"])
