from types import SimpleNamespace

from scripts.adaptive_crop.capture import Retry, ScaleReplay
from scripts.adaptive_crop.execute import resume


class Net:
    def reset(self):
        self.tracker = SimpleNamespace(max_iou_dist=0.7, n_init=3, tracks=[])


def test_accepted_retry_expires_before_next_frame():
    alt = Retry(Net(), True)
    alt.refs[1] = (13, 64, 96)
    alt.model.tracker.state.tracks.append(17)
    alt.area = [1, 2, 4, 8]
    alt.fid = 13
    fresh = resume(alt)
    assert type(fresh) is ScaleReplay and not hasattr(fresh, "area")
    assert fresh.model.crop.__func__ is ScaleReplay.crop
    assert fresh.model.crop.__self__ is fresh and fresh.model.tracker.mode == "associate"
    assert fresh.refs == alt.refs and fresh.model.tracker.tracks == [17]
    fresh.model.tracker.tracks.append(23)
    fresh.refs.clear()
    assert alt.refs[1] == (13, 64, 96) and alt.model.tracker.tracks == [17]
