"""The only new feature transform. Keep the directional cache immutable."""

import numpy as np

from scripts.directional_ae.features import FIELDS as ORIGINAL
from scripts.directional_ae.features import validate_direction
from scripts.predictive_ae.protocol import check
from scripts.shoulder_input_ae.features import WIDTH, validate_array

COMMON = slice(615, WIDTH, 4)
KEEP = np.delete(np.arange(WIDTH), np.arange(WIDTH)[COMMON])
FIELDS = (*ORIGINAL[:3], "common_down6_squared")


def validate_squared(x):
    validate_array(x)
    tail = x[:, 612:].reshape(len(x), 24, 4)
    check(not (tail < 0).any(), "Negative shoulder input")
    d = np.minimum(tail[:, :, 0], tail[:, :, 1])
    with np.errstate(over="ignore"):
        expected = d * d
    check(np.array_equal(x[:, COMMON], expected, equal_nan=True), "Unexpected squared amplitude")


def squared(direction):
    """Square the measured values before scaling. No threshold or decision here."""
    validate_direction(direction)
    x = direction.copy()
    d = x[:, COMMON]
    with np.errstate(over="ignore"):
        np.square(d, out=d, where=np.isfinite(d))
    validate_squared(x)
    check(
        np.array_equal(x[:, KEEP], direction[:, KEEP], equal_nan=True)
        and np.array_equal(np.isfinite(x), np.isfinite(direction)),
        "Unpaired transformation",
    )
    return x
