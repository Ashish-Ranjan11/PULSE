import unittest
from validation.correction_value import correction_value, AnalyticalSession
from validation.independent_workload import stop_go, asymmetric_trace
from pulse_netcode.replication import ReplicationConfig

class CorrectionValueTests(unittest.TestCase):
    def test_stationary_match(self):
        self.assertEqual(correction_value((0,0,0,0),(0,0,0,0),0,10,(1,)),0)
    def test_late_delivery(self):
        args=((1,0,0,0),(0,0,0,0),0,10)
        self.assertAlmostEqual(correction_value(*args,(1,)),1)
        self.assertEqual(correction_value(*args,(37,)),0)
        self.assertAlmostEqual(correction_value(*args,(1,37)),.5)
    def test_receiver_cap(self):
        self.assertGreater(correction_value((.2,0,1,0),(0,0,1,0),0,36,(1,)),0)
    def test_ack_observation(self):
        s=AnalyticalSession([100],ReplicationConfig(budget_kbps=1000))
        s.step({1:(0,0,0,0)},lambda i,p:len(p)); self.assertTrue(s.acknowledge(100,0))
        self.assertEqual(len(s.delays[100]),1); self.assertFalse(s.acknowledge(100,0)); self.assertEqual(len(s.delays[100]),1)
    def test_determinism(self):
        self.assertEqual(stop_go(2,100,8),stop_go(2,100,8))
        self.assertEqual(asymmetric_trace(2,100,(100,101)),asymmetric_trace(2,100,(100,101)))
