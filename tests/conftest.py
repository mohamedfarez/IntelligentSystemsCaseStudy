"""Shared fixtures: a small simulated data set (normal operation, 1 Feb - 10 Mar 2020)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.synthetic import SCENARIOS, SimConfig, simulate  # noqa: E402


@pytest.fixture(scope="session")
def normal_df():
    """Simulated normal operation, long enough for training, validation and one test week."""
    return simulate(SCENARIOS[0], SimConfig(end="2020-03-10"))
