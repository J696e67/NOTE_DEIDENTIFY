"""Load and validate config.yaml."""

import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field

from src.models import DeidMode


class ConfidenceThresholds(BaseModel):
    """Thresholds for routing detections to auto-redact vs human review."""
    auto_redact: float = 0.9
    flag_for_qa: float = 0.7
    human_review: float = 0.0


class OllamaConfig(BaseModel):
    """Ollama local LLM configuration."""
    base_url: str = "http://localhost:11434"
    model: str = "llama3.1:8b"
    temperature: float = 0.0
    num_ctx: int = 8192
    timeout: int = 120


class Config(BaseModel):
    """Top-level pipeline configuration."""
    deid_mode: DeidMode = DeidMode.LIMITED_DATASET
    mrn_patterns: list[str] = Field(default_factory=lambda: [
        r'\b\d{7,10}\b',
        r'\bMRN[:\s]?\d{6,}\b',
    ])
    provider_names_are_phi: bool = True
    confidence_thresholds: ConfidenceThresholds = Field(default_factory=ConfidenceThresholds)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from YAML file.

    Args:
        config_path: Path to config.yaml. If None, looks in the project root.

    Returns:
        Validated Config object.
    """
    if config_path is None:
        # Look for config.yaml in the project root (relative to this file)
        config_path = os.path.join(
            Path(__file__).resolve().parent.parent, "config.yaml"
        )

    config_path = Path(config_path)
    if not config_path.exists():
        # Return defaults if no config file
        return Config()

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    if raw is None:
        return Config()

    return Config(**raw)
