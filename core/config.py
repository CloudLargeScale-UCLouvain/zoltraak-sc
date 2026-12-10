"""
Configuration management for Zoltraak-sc.

Reads from conf/config.ini, provides typed accessors.
"""

import configparser
import os
from pathlib import Path
from typing import List, Optional


# Project root (zoltraak-sc/)
PROJECT_ROOT = Path(__file__).parent.parent


class Config:
    """Central configuration loaded from config.ini."""

    _parser: Optional[configparser.ConfigParser] = None

    @classmethod
    def _load(cls):
        if cls._parser is not None:
            return
        cls._parser = configparser.ConfigParser()
        config_path = PROJECT_ROOT / "conf" / "config.ini"
        if config_path.exists():
            cls._parser.read(config_path)

    @classmethod
    def get(cls, section: str, key: str, fallback: str = "") -> str:
        cls._load()
        return cls._parser.get(section, key, fallback=fallback)

    @classmethod
    def getint(cls, section: str, key: str, fallback: int = 0) -> int:
        cls._load()
        return cls._parser.getint(section, key, fallback=fallback)

    @classmethod
    def getfloat(cls, section: str, key: str, fallback: float = 0.0) -> float:
        cls._load()
        return cls._parser.getfloat(section, key, fallback=fallback)

    # --- Convenience properties ---

    @classmethod
    def classifier_name(cls) -> str:
        return cls.get("CLASSIFIER", "name", "opcode_histogram")

    @classmethod
    def classifier_threshold(cls) -> float:
        return cls.getfloat("CLASSIFIER", "threshold", 0.5)

    @classmethod
    def agent_type(cls) -> str:
        return cls.get("AGENT", "type", "random")

    @classmethod
    def max_steps(cls) -> int:
        return cls.getint("AGENT", "max_steps", 50)

    @classmethod
    def datasets_dir(cls) -> Path:
        return PROJECT_ROOT / cls.get("DATASET", "dir", "datasets")

    @classmethod
    def models_dir(cls) -> Path:
        return PROJECT_ROOT / cls.get("OUTPUT", "models_dir", "models")

    @classmethod
    def results_dir(cls) -> Path:
        """Output root. ZSC_RESULTS_DIR overrides conf/config.ini.

        The env override lets an experiment (e.g. the ablation) write to a
        separate tree without editing config.ini. Give each machine its own
        root when several write the same classifier: make_run_dir() numbers by
        len(existing), so two machines both start at run_000.
        """
        env = os.environ.get("ZSC_RESULTS_DIR")
        if env:
            p = Path(env)
            return p if p.is_absolute() else PROJECT_ROOT / p
        return PROJECT_ROOT / cls.get("OUTPUT", "results_dir", "results")

    @classmethod
    def active_transforms(cls) -> Optional[List[str]]:
        """Return list of active transform names, or None for all."""
        raw = cls.get("TRANSFORMS", "active", "").strip()
        if not raw:
            return None
        return [t.strip() for t in raw.split(",") if t.strip()]

    @classmethod
    def ensure_dirs(cls):
        """Create output directories if they don't exist."""
        cls.models_dir().mkdir(parents=True, exist_ok=True)
        cls.results_dir().mkdir(parents=True, exist_ok=True)

    @classmethod
    def make_run_dir(cls, classifier_name: str, agent_name: str = None,
                     hard_label: bool = False, dataset: str = None) -> Path:
        """Create a new numbered run directory."""
        if dataset:
            base = cls.results_dir() / dataset / classifier_name
        else:
            base = cls.results_dir() / classifier_name
        base.mkdir(parents=True, exist_ok=True)
        existing = [d for d in base.iterdir() if d.is_dir() and d.name.startswith("run_")]
        run_num = len(existing)
        suffix = f"_{agent_name}" if agent_name else ""
        suffix += "_hard" if hard_label else "_soft"
        run_dir = base / f"run_{run_num:03d}{suffix}"
        run_dir.mkdir()
        return run_dir
