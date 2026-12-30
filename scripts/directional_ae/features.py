"""Change only the encoding of the three signed shoulder measurements."""

import numpy as np

from scripts.predictive_ae.protocol import check
from scripts.shoulder_input_ae.features import validate_array

FIELDS = ("left_down6", "right_down6", "midpoint_down_v3", "common_down6")


def directional(signed):
    """Positive screen-y motion, before train-only scaling. No missing-value imputation."""
    validate_array(signed)
    values = signed.copy()
    motion = values[:, 612:].reshape(len(values), 24, 4)
    # Signed velocity is that of the midpoint, not the mean of two rectified speeds.
    np.maximum(motion[:, :, :3], 0, out=motion[:, :, :3])
    validate_direction(values)
    return values


def validate_direction(x):
    validate_array(x)
    h = x[:, 612:].reshape(len(x), 24, 4)
    check(not (h < 0).any(), "Signed shoulder input in directional cache")
    check(
        np.array_equal(h[:, :, 3], np.minimum(h[:, :, 0], h[:, :, 1]), equal_nan=True),
        "Joint descent drift",
    )
