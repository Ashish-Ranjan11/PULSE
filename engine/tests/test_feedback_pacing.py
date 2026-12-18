import unittest
from pulse_netcode.pacing import *
from pulse_netcode.replication import ReplicationReceiver

W={j:(float(j),0.,0.,0.) for j in range(1,101)}

class PacingTests(unittest.TestCase):
    def test_batch_codec(self):
        self.assertEqual(decode_ack_batch(encode_ack_batch([4,1,8])),(4,1,8))
        for bad in (b'',encode_ack_batch([4])[:-1],b'PLA4\x02'+b'\x00'*8):
            with self.assertRaises(ValueError): decode_ack_batch(bad)
        with self.assertRaises(ValueError): encode_ack_batch([1,1])
    def test_batch_delay_and_backpressure(self):
        b=AckBatcher(); b.note(4,0.); b.note(2,.01); b.note(4,.015); out=[]
        self.assertFalse(b.flush(out.append,.02))
        def blocked(packet): raise BlockingIOError()
        self.assertFalse(b.flush(blocked,.03)); self.assertEqual(len(b.pending),2)
        self.assertTrue(b.flush(out.append,.04)); self.assertEqual(decode_ack_batch(out[0]),(4,2)); self.assertLess(b.wire_bytes,72)
    def test_batch_bound(self):
        b=AckBatcher()
        for k in range(150): b.note(k,0.)
        self.assertEqual(len(b.pending),128); self.assertEqual(b.evicted,22)
    def test_ack_only_submitted(self):
        s=FeedbackSession([1]); out=[]; s.step(W,lambda i,b:out.append(b),now=0.)
        self.assertTrue(out); self.assertEqual(s.acknowledge(1,encode_ack_batch([0,123]),.03),1)
        self.assertEqual(s.acknowledge(1,encode_ack_batch([0]),.04),0); self.assertEqual(s.ignored_acks,2); self.assertTrue(s.check())
    def test_timeouts_reduce_rate(self):
        s=FeedbackSession([1]); start=s.rate_kbps
        for k in range(150): s.step(W,lambda i,b:None,now=k/180)
        self.assertLess(s.rate_kbps,start); self.assertGreater(s.decreases,0); self.assertTrue(s.check())
    def test_no_idle_growth(self):
        s=FeedbackSession([1]); start=s.rate_kbps
        for k in range(180): s.step({},lambda i,b:None,now=k/180)
        self.assertEqual(s.rate_kbps,start); self.assertTrue(s.check())
    def test_increase_under_load(self):
        s=FeedbackSession([1],PacingConfig(initial_kbps=200)); r=ReplicationReceiver(); out=[]
        for k in range(120):
            now=k/180
            for b in out: s.acknowledge(1,encode_ack_batch([r.receive(b)]),now)
            out.clear(); w={j:(float(j+k),0.,0.,0.) for j in W}; s.step(w,lambda i,b:out.append(b),now=now)
        self.assertGreater(s.rate_kbps,200); self.assertTrue(s.check())
    def test_late_ack(self):
        s=FeedbackSession([1]); s.step(W,lambda i,b:None,now=0.); s.step(W,lambda i,b:None,now=.4)
        self.assertEqual(s.acknowledge(1,encode_ack_batch([0]),.41),1); self.assertEqual(s.late_acks,1); self.assertTrue(s.check())
    def test_clock_and_stall_credit(self):
        s=FeedbackSession([1]); s.step({},lambda i,b:None,now=0.); s.step({},lambda i,b:None,now=5.)
        self.assertLess(s.engine.available,600*1000/8*.06)
        with self.assertRaises(ValueError): s.step({},lambda i,b:None,now=4.)
    def test_backpressure_no_flight(self):
        s=FeedbackSession([1]);
        def blocked(i,b): raise BlockingIOError()
        s.step(W,blocked,now=0.); self.assertEqual(len(s.timing[1].outstanding),0); self.assertTrue(s.check())

if __name__=='__main__': unittest.main()
