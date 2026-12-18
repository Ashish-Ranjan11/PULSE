import unittest
from pulse_netcode.replication import *

S=(1.,2.,0.,0.)

class ReplicationTests(unittest.TestCase):
    def test_codec(self):
        c={100:(S,4),200:None}
        self.assertEqual(decode_patch(encode_patch(7,c)),(7,c))
        self.assertEqual(decode_ack(encode_ack(7)),7)
        with self.assertRaises(ValueError): decode_patch(encode_patch(7,c)[:-1])
        with self.assertRaises(ValueError): encode_patch(1,{0:(S,0)})
    def test_reorder_independent_entities(self):
        r=ReplicationReceiver()
        r.receive(encode_patch(3,{1:(S,0)}))
        r.receive(encode_patch(2,{1:None,2:(S,0)}))
        self.assertEqual(set(r.world),{1,2})
        r.receive(encode_patch(4,{1:None}))
        r.receive(encode_patch(3,{1:(S,0)}))
        self.assertNotIn(1,r.world)
        r.receive(encode_patch(5,{1:(S,0)}))
        self.assertIn(1,r.world)
    def test_ack_reorder(self):
        s=ReplicationSession([1],ReplicationConfig(retry_ticks=1)); out=[]
        for k in range(2): s.step({1:(float(k),0.,0.,0.)},lambda i,b:out.append(b))
        self.assertFalse(s.acknowledge(1,99))
        self.assertTrue(s.acknowledge(1,1)); self.assertTrue(s.acknowledge(1,0))
        self.assertEqual(s.peers[1].known[1][0],1); self.assertTrue(s.check())
    def test_stationary_suppression_and_velocity(self):
        s=ReplicationSession([1]); out=[]
        def step(w):
            out.clear(); s.step(w,lambda i,b:out.append(b));
            for b in out: s.acknowledge(1,decode_patch(b)[0])
        step({1:S,2:S})
        for _ in range(19): step({1:S,2:S}); self.assertFalse(out)
        step({1:(1.,2.,3.,0.),2:S})
        self.assertEqual(set(decode_patch(out[0])[1]),{1})
    def test_loss_and_lifecycle(self):
        s=ReplicationSession([1],ReplicationConfig(retry_ticks=2)); r=ReplicationReceiver(); out=[]
        for k in range(30):
            out.clear(); s.step({1:S} if k<10 or k>=20 else {},lambda i,b:out.append(b))
            for b in out:
                if k in (0,10,20): continue
                t=r.receive(b,k)
                if k not in (2,12): s.acknowledge(1,t)
            if k==19: self.assertNotIn(1,r.world)
        self.assertIn(1,r.world); self.assertTrue(s.check())
    def test_respawn_before_tombstone_ack(self):
        s=ReplicationSession([1]); r=ReplicationReceiver(); out=[]
        for w in ({1:S},{},{1:S}):
            s.step(w,lambda i,b:out.append(b))
            if s.tick==0: s.acknowledge(1,r.receive(out[-1]))
        self.assertEqual(len(out),3)
        r.receive(out[2]); r.receive(out[1]); self.assertIn(1,r.world)
    def test_budget_and_fairness(self):
        s=ReplicationSession([10,20,30]); w={i:S for i in range(1,101)}; out=[]
        for _ in range(10): s.step(w,lambda i,b:out.append((i,b)),budget_bytes=0)
        self.assertFalse(out)
        for _ in range(100):
            out.clear(); s.step(w,lambda i,b:out.append((i,b)),budget_bytes=100)
            for i,b in out: s.acknowledge(i,decode_patch(b)[0])
        self.assertTrue(s.check()); self.assertLessEqual(s.serialized,10000)
        self.assertTrue(all(p.packets>0 for p in s.peers.values()))
        self.assertLessEqual(s.max_payload,1200)
    def test_backpressure(self):
        s=ReplicationSession([1]);
        def block(i,b): raise BlockingIOError()
        s.step({1:S},block)
        self.assertEqual(s.serialized,0); self.assertFalse(s.acknowledge(1,0))
        s.step({1:S},lambda i,b:None); self.assertTrue(s.acknowledge(1,1)); self.assertTrue(s.check())
    def test_bounded_ack_history(self):
        s=ReplicationSession([1],ReplicationConfig(retry_ticks=1));
        for k in range(HISTORY+10): s.step({1:S},lambda i,b:None)
        self.assertEqual(len(s.peers[1].inflight),HISTORY); self.assertFalse(s.acknowledge(1,0)); self.assertTrue(s.check())
    def test_refresh(self):
        s=ReplicationSession([1],ReplicationConfig(refresh_ticks=10,retry_ticks=2)); out=[]
        for k in range(11):
            s.step({1:S},lambda i,b:out.append(b))
            for b in out: s.acknowledge(1,decode_patch(b)[0])
        self.assertEqual([decode_patch(b)[0] for b in out],[0,10])
if __name__=='__main__': unittest.main()
