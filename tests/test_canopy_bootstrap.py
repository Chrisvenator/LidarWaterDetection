"""The canopy stage's elevation-free bootstrap option."""

import numpy as np
import pandas as pd
import pytest

from lidarwater._stages import canopy
from lidarwater.config import (
    CANOPY_BOOTSTRAP_STRUCTURE,
    CANOPY_BOOTSTRAP_ZONES,
    CanopyConfig,
    PipelineConfig,
)

SITE_SHIFT_M = 120.5   # Inn sits this far above Pielach


def _frame(z: np.ndarray, height_above_ref: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"z": z, "height_above_ref": height_above_ref})


def test_default_canopy_bootstrap_is_zones():
    assert PipelineConfig().canopy.bootstrap == CANOPY_BOOTSTRAP_ZONES


def test_canopy_config_rejects_unknown_bootstrap():
    with pytest.raises(ValueError, match="canopy bootstrap must be one of"):
        CanopyConfig(bootstrap="elevation")


def test_structure_labels_by_height_above_reference():
    config = CanopyConfig(bootstrap=CANOPY_BOOTSTRAP_STRUCTURE)
    height = np.array([5.0, 3.01, 3.0, 1.0, 0.0, -0.15, -0.16, -2.0])
    labels = canopy._seed_labels(_frame(np.full(len(height), 261.0), height), config)
    np.testing.assert_array_equal(labels, [1, 1, -1, -1, -1, -1, 0, 0])


def test_structure_labels_ignore_absolute_elevation():
    config = CanopyConfig(bootstrap=CANOPY_BOOTSTRAP_STRUCTURE)
    rng = np.random.default_rng(0)
    z = rng.uniform(258.0, 268.0, 500)
    height = rng.uniform(-2.0, 10.0, 500)
    here = canopy._seed_labels(_frame(z, height), config)
    shifted = canopy._seed_labels(_frame(z + SITE_SHIFT_M, height), config)
    np.testing.assert_array_equal(here, shifted)


def test_zones_labels_unchanged():
    config = CanopyConfig()
    z = np.array([264.0, 263.283, 262.0, 260.1, 259.0])
    labels = canopy._seed_labels(_frame(z, np.zeros(len(z))), config)
    np.testing.assert_array_equal(labels, [1, -1, -1, 0, 0])


@pytest.mark.parametrize("bootstrap", sorted({CANOPY_BOOTSTRAP_ZONES, CANOPY_BOOTSTRAP_STRUCTURE}))
def test_presence_gate_does_not_depend_on_bootstrap(bootstrap):
    # The presence probe runs before any labels are made: a bare site stays
    # canopy-free whichever bootstrap is configured.
    config = CanopyConfig(bootstrap=bootstrap)
    bare = _frame(np.full(1000, 380.8), np.r_[np.full(999, 0.2), 4.0])
    present, frac = canopy._canopy_present(bare, config)
    assert not present and frac == pytest.approx(0.001)
