# -*- coding: utf-8 -*-
"""Load the repository training configuration."""
from pathlib import Path
import importlib.util

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "training_config.py"
spec = importlib.util.spec_from_file_location("soybean_training_config", CONFIG_PATH)
CFG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CFG)

