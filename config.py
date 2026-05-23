"""Central path resolution for the pipeline.

All scripts import PATHS from this module to obtain file and directory
locations. Paths are defined in paths.yaml and ${data_root} references
are resolved at load time.

Usage
-----
    from config import PATHS
    df = pd.read_csv(PATHS["lung_nodules_csv"])
"""

from pathlib import Path
import yaml


_CONFIG_PATH = Path(__file__).resolve().parent / "paths.yaml"


def _resolve(raw: dict) -> dict:
    data_root = raw.get("data_root", "")
    resolved = {}
    for key, value in raw.items():
        if isinstance(value, str):
            resolved[key] = value.replace("${data_root}", data_root)
        else:
            resolved[key] = value
    return resolved


def load_paths(config_path: Path = _CONFIG_PATH) -> dict:
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)
    return _resolve(raw)


PATHS = load_paths()
