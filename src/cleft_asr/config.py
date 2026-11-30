"""YAML configuration loading and path resolution."""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(config_path=None):
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    return config


def resolve_path(config, relative_path):
    return PROJECT_ROOT / Path(relative_path)


def generation_kwargs(config):
    generation = config["generation"]
    return {
        "no_repeat_ngram_size": generation["no_repeat_ngram_size"],
        "repetition_penalty": generation["repetition_penalty"],
        "max_new_tokens": generation["max_new_tokens"],
    }
