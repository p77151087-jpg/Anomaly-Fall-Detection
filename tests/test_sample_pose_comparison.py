"""Pure controls. Do not open any recorded video or run a detector."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fall_detect.io_utils import ContractError
from scripts.sample_pose.inference import expanded, parity, raw_xy, transform
from scripts.sample_pose.protocol import ARMS, IDS, inputs, save, scoped


def test_unpad_pixel_centers():
    xy = np.array([[0, 0], [392.978, 368.071], [639, 479]])
    padded = (xy + 0.5) * 0.6 - 0.5 + [0, 48]
    np.testing.assert_allclose(raw_xy(padded, 640, 480), xy, atol=3e-5)
    assert raw_xy([[30.0, 20.0]], 640, 480)[0, 1] < 0
    assert raw_xy([[30.0, 360.0]], 640, 480)[0, 1] >= 480
    np.testing.assert_allclose(transform(481, 640)[0], [288 / 481, 0.6])
    np.testing.assert_array_equal(transform(481, 640)[1], [48, 0])


def test_detector_expansion_no_mutation():
    boxes = torch.tensor([[5.0, 20.0, 190.0, 380.0, 0.8, 1.0, 0.0]])
    old = boxes.clone()
    torch.testing.assert_close(expanded(boxes, 10)[0, :4], torch.tensor([0.0, 10.0, 200.0, 384.0]))
    torch.testing.assert_close(expanded(boxes, 3)[0, :4], torch.tensor([2.0, 17.0, 193.0, 383.0]))
    torch.testing.assert_close(boxes, old)
    assert expanded(None, 10).shape == (0, 7)


def test_frame_identity_and_pose_control():
    f = SimpleNamespace(
        source_frame_id=47, sample_index=0, timestamp_ms=1534, timestamp_estimated=False
    )
    p = np.ones((1, 13, 3))
    meta = {
        "frames": [
            {
                "source_frame_id": 47,
                "timestamp_ms": 1534,
                "timestamp_estimated": False,
                "pose_indices": [0],
            }
        ],
        "poses": [{"track_id": 1, "quality": "valid"}],
    }
    actual = [{"id": 1, "quality": "valid", "points": p[0].tolist()}]
    assert parity(f, actual, meta, p) == (0.0, 0.0)
    with pytest.raises(ContractError):
        parity(f, [], meta, p)
    with pytest.raises(ContractError):
        parity(f, actual, meta, p + 1)
    f.source_frame_id = 48
    with pytest.raises(ContractError):
        parity(f, actual, meta, p)


@pytest.mark.parametrize("sid", ["fall-01", "../fall-19", "adl-01", "FALL-19", ""])
def test_selection_closed(sid):
    with pytest.raises(ContractError):
        inputs({}, sid)


def test_split_and_scope():
    idx = scoped()
    assert len(IDS) == 6 and len(set(ARMS.values())) == 5
    for sid in IDS:
        assert inputs(idx, sid)[0].name == sid
    for row in idx["split_manifest"]["sequences"]:
        if row["sequence_id"] == IDS[0]:
            row["split"] = "test"
    with pytest.raises(ContractError):
        inputs(idx, IDS[0])


def test_no_overwrite(tmp_path):
    name = tmp_path / "x.json"
    save(name, {"count": 1})
    with pytest.raises(FileExistsError):
        save(name, {})
    assert '"count": 1' in name.read_text()
