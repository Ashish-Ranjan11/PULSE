import unittest
from validation.run_factorial import delay_scores, DelayDiagnostic
from pulse_netcode.replication import ReplicationConfig
from validation.correction_value import AnalyticalSession

class FactorialTests(unittest.TestCase):
    def test_exact_delay(self):
        self.assertEqual(delay_scores((9,),9),(0.,0.))
    def test_uncertainty(self):
        self.assertAlmostEqual(delay_scores((3,39),9)[1],.25)
    def test_diagnostics_do_not_change_decision(self):
        ids=(100,101); cfg=ReplicationConfig(budget_kbps=360)
        a=AnalyticalSession(ids,cfg); b=DelayDiagnostic(ids,cfg,{(k,i):(7,False) for k in range(80) for i in ids})
        for k in range(80):
            world={j:(j+k*.01,0.,1.8,0.) for j in range(1,5)}
            x=[];y=[]
            a.step(world,lambda i,p:x.append((i,p)) or len(p))
            b.step(world,lambda i,p:y.append((i,p)) or len(p))
            self.assertEqual(x,y)
            for i,p in x:
                self.assertEqual(a.acknowledge(i,k),b.acknowledge(i,k))
        self.assertEqual(a.serialized,b.serialized)
        self.assertEqual(sum(d['delivered'] for d in b.diagnostics()),sum(p.packets for p in a.peers.values()))
