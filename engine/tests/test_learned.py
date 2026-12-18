import math
import unittest
from pulse_netcode.learned import LearnedRanker, features
from pulse_netcode.replication import ReplicationConfig, ReplicationSession, ReplicationReceiver, decode_patch

class LearnedTests(unittest.TestCase):
    def test_finite_prediction(self):
        ranker=LearnedRanker()
        self.assertTrue(math.isfinite(ranker(features((2.,1.,3.,0.),(1.8,1.,2.,0.),(0.,1.,0.,0.),0,18))))
    def test_live_ranking_lifecycle_and_budget(self):
        session=ReplicationSession([1,2],ReplicationConfig(budget_kbps=150,policy='learned'))
        rec={i:ReplicationReceiver() for i in (1,2)}
        for k in range(180):
            world={j:(j+math.sin(k/30+j),0.,6*math.cos(k/30+j),0.) for j in range(1,12)}
            if k>=70: world.pop(11)
            out=[]
            session.step(world,lambda i,b:out.append((i,b)))
            for i,b in out: session.acknowledge(i,rec[i].receive(b,k))
        self.assertTrue(session.check())
        self.assertTrue(all(set(r.world)==set(world) for r in rec.values()))
    def test_invalid_policy(self):
        with self.assertRaises(ValueError): ReplicationConfig(policy='invalid')
