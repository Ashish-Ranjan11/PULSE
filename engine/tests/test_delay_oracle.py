import unittest
from pulse_netcode.replication import ReplicationConfig
from validation.correction_value import AnalyticalSession
from validation.delay_oracle import OracleDelaySession


class DelayOracleTests(unittest.TestCase):
    def test_fixed_delay_equivalence_with_fixed_trace(self):
        ids=(100,101)
        cfg=ReplicationConfig(budget_kbps=360)
        fixed=AnalyticalSession(ids,cfg,feedback=False)
        oracle=OracleDelaySession(ids,cfg,{(k,i):(9,True) for k in range(100) for i in ids})
        for k in range(100):
            world={j:(j+k*.01*(j%3),0.,1.8*(j%3),0.) for j in range(1,12)}
            output=[]; reference=[]
            fixed.step(world,lambda i,p:reference.append((i,p)) or len(p))
            oracle.step(world,lambda i,p:output.append((i,p)) or len(p))
            self.assertEqual(reference,output)
            for i,_ in output:
                self.assertEqual(fixed.acknowledge(i,k),oracle.acknowledge(i,k))
        self.assertEqual(fixed.serialized,oracle.serialized)

    def test_does_not_use_drop_flag(self):
        ids=(100,101)
        cfg=ReplicationConfig()
        a=OracleDelaySession(ids,cfg,{(0,i):(i-95,False) for i in ids})
        b=OracleDelaySession(ids,cfg,{(0,i):(i-95,True) for i in ids})
        a.tick=b.tick=0
        for i in ids:
            self.assertEqual(a._rank_delays(a.peers[i]),b._rank_delays(b.peers[i]))
            self.assertEqual(a._rank_delays(a.peers[i]),(i-95,))

    def test_oracle_preserves_lifecycle_priority(self):
        cfg=ReplicationConfig()
        s=OracleDelaySession([100],cfg,{(0,100):(12,False)})
        sent=[]
        s.step({1:(0.,0.,0.,0.)},lambda i,p:sent.append(p) or len(p))
        self.assertEqual(len(sent),1)
        self.assertTrue(s.acknowledge(100,0))
        self.assertTrue(s.check())


if __name__=='__main__':
    unittest.main()
