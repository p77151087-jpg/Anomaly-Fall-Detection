"""Synthetic checks on the course-only independent scorer. No project data required."""
import unittest
from .score import measures,replay

def fixture():
    d={'windows':[],'display':[],'events':[],'sequences':[]}
    for i in range(23):
        sid=f'fall-{i+1:02}' if i<15 else f'adl-{i-14:02}'
        # Equal to threshold for one complete triplet, then gap/reset. A time gap at tick 7 also resets the chain.
        pattern=[(.5,None),(.6,None),(.7,.5),(None,None),(.9,None),(.8,None),(.6,None)]
        for tick,(v,k) in zip([0,1,2,3,4,5,7],pattern):
            state='unknown' if v is None else 'warming_up' if k is None else 'normal'
            d['windows'].append(dict(sequence_id=sid,track_id='1',sample_index=tick,available_at_ms=10*tick,raw_score='' if v is None else v,event_score='' if k is None else k,state=state))
            d['display'].append(dict(sequence_id=sid,sample_index=tick,ms=tick*10,active_tracks='',visible_tracks=''))
        d['sequences'].append(dict(sequence_id=sid,n_scheduled_endpoints=7,n_valid_endpoints=6,n_k3_endpoints=1,sequence_score=.5,label=int(i<15),prediction=0,outcome='FN' if i<15 else 'TN',events=0,first_alarm_ms='',first_visible_ms='',visible_ticks=0))
    return d

class TestCourseScoring(unittest.TestCase):
    def test_equal_gap_and_invalid(self):
        got=replay(fixture(),.5)
        self.assertTrue(all(not v['events'] and v['peak']==.5 for v in got.values()))

    def test_reject_cross_track(self):
        t=fixture()
        t['windows'][1]['track_id']='2'
        with self.assertRaises(AssertionError):replay(t,.5)

    def test_reject_unjustified_red(self):
        t=fixture()
        t['display'][2]['visible_tracks']='1'
        with self.assertRaises(AssertionError):replay(t,.5)

    def test_unknown_counts_in_overall_accuracy(self):
        s=measures([dict(outcome=k,label=int(k!='TN')) for k in ['TP','TN','FN','unknown']])
        self.assertEqual((s['accuracy'],s['binary_accuracy'],s['recall'],s['overall_recall']),(.5,2/3,.5,1/3))
if __name__=='__main__':unittest.main()
