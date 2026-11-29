"""Load and sanity-check the YAML configuration files."""
from pathlib import Path
import yaml

# src/mia_recsys/config.py -> project root is two levels above this folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_config(name: str) -> dict:
    """Load configs/<name>.yaml, e.g. load_config('data')."""
    path = CONFIG_DIR / f"{name}.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(relative: str) -> Path:
    """Turn a path from a config (relative to the project root) into an absolute path."""
    return PROJECT_ROOT / relative


def _check_numeric(values, label: str) -> None:
    # PyYAML reads '1e-5' (no dot) as text instead of a number; catch that early.
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(
                f"{label}: expected numbers, got {v!r}. "
                "Write 1.0e-5 instead of 1e-5."
            )


def load_all() -> dict:
    """Load all four configs into one dictionary: cfg['data'], cfg['models'], ..."""
    cfg = {name: load_config(name) for name in ("data", "models", "defences", "experiment")}

    d = cfg["defences"]
    _check_numeric(d["l2"]["lambda_grid"], "defences.l2.lambda_grid")
    _check_numeric(d["output_perturbation"]["sigma_grid"], "defences.output_perturbation.sigma_grid")
    _check_numeric(d["popularity_smoothing"]["gamma_grid"], "defences.popularity_smoothing.gamma_grid")
    _check_numeric(cfg["experiment"]["attack"]["alpha"], "experiment.attack.alpha")
    _check_numeric([cfg["models"]["training"]["learning_rate"]], "models.training.learning_rate")

    s = cfg["data"]["split"]
    if abs(s["train"] + s["val"] + s["test"] - 1.0) > 1e-9:
        raise ValueError("data.split: train + val + test must sum to 1.")

    return cfg