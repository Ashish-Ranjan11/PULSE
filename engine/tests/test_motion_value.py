import math
import unittest

from pulse_netcode.common import HZ
from pulse_netcode.replication import ReplicationConfig
from pulse_netcode.validate import run, trace
from validation.correction_value import correction_value, DEFAULT_DELAY
from validation.coupled_workload import formation
from validation.motion_value import (
    acceleration, forecast, history_acceleration, motion_value, MotionSession,
    ProbeSession, evaluate_probe, Candidate, label,
)


class MotionValueTests(unittest.TestCase):
    def test_acceleration_bound(self):
        self.assertAlmostEqual(math.hypot(*acceleration((0,0,100,100),(0,0,0,0),1)),30.)
        self.assertEqual(acceleration((0,0,1,0),None,9),(0.,0.))
        self.assertEqual(acceleration((0,0,1,0),(0,0,0,0),0),(0.,0.))

    def test_forecast_persistence(self):
        self.assertAlmostEqual(forecast((0,0,2,0),(10,0),18)[0],.25)
        self.assertAlmostEqual(forecast((0,0,2,0),(10,0),36)[0],.55)

    def test_zero_accel_matches_fixed(self):
        for state,old,tick in [((1,0,1,0),(0,0,0,0),12),((.2,.1,3,4),(.8,1.,2.,.2),60)]:
            self.assertAlmostEqual(motion_value(state,old,0,tick,(0.,0.)),
                                   correction_value(state,old,0,tick,(DEFAULT_DELAY,)))

    def test_lifecycle_history_guard(self):
        s=MotionSession([100],ReplicationConfig())
        for k in range(10):
            w={} if k==8 else {1:(0,0,float(k),0)}
            s.step(w,lambda i,p:len(p))
        self.assertEqual(history_acceleration(s,1,s.world[1]),(0.,0.))

    def test_label_uses_future_only_after_capture(self):
        c=Candidate(1,(1.,0.,0.,0.),(0.,0.,0.,0.),0,(0.,0.),(2,-1.,-1,1),0.)
        worlds=[{1:(1.,0.,0.,0.)} for _ in range(50)]
        self.assertAlmostEqual(label(c,0,worlds),5/6)
        changed=[{1:(0.,0.,0.,0.)} for _ in range(50)]
        self.assertAlmostEqual(label(c,0,changed),-5/6)
        self.assertAlmostEqual(motion_value(c.state,c.old,0,0,c.acceleration),5/6)
        self.assertEqual(evaluate_probe([(14,100,1,(c,))],worlds)['groups'],0)

    def test_coupled_motion_is_repeatable_and_bounded(self):
        a=formation(42,240,9)
        self.assertEqual(a,formation(42,240,9))
        self.assertNotEqual(a,formation(43,240,9))
        self.assertTrue(all(len(w)==9 and all(math.hypot(*v[2:])<=9+1e-10 for v in w.values()) for w in a))

    def test_probe_does_not_change_adaptive_schedule(self):
        ids=(100,101)
        worlds=formation(7,3*HZ,24)
        network=trace(7,len(worlds),ids)
        a=run(worlds,network,ids,'adaptive',180)
        ss=[]
        def factory(ids,cfg):
            ss.append(ProbeSession(ids,cfg));return ss[-1]
        b=run(worlds,network,ids,'adaptive',180,session_factory=factory)
        a.pop('wall_seconds');b.pop('wall_seconds')
        self.assertEqual(a,b)
        self.assertGreater(len(ss[0].groups),0)
        p=evaluate_probe(ss[0].groups,worlds)
        self.assertGreater(p['slots'],0)
        self.assertTrue(all(v>=0 for v in p['regret_cm'].values()))

    def test_motion_session_preserves_lifecycle_and_budget(self):
        cfg=ReplicationConfig(budget_kbps=1000)
        s=MotionSession([100],cfg)
        s.step({1:(0,0,0,0)},lambda i,p:len(p))
        self.assertTrue(s.acknowledge(100,0))
        s.step({},lambda i,p:len(p))
        # lifecycle version 1 bypasses retry delay
        self.assertTrue(s.acknowledge(100,1))
        self.assertIsNone(s.peers[100].known[1][1])
        self.assertTrue(s.check())


if __name__=='__main__':
    unittest.main()
