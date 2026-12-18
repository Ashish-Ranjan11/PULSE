"""Feedback-driven pacing preview for PLE3 sparse replication.
Trusted endpoints; one shared AIMD controller; no link capacity oracle.
All time values are local monotonic seconds (never a remote timestamp).
"""
from collections import OrderedDict
from dataclasses import dataclass
import math
import struct
import time

from .replication import ReplicationSession, ReplicationConfig, decode_patch, OVERHEAD, _tick
from .common import HZ

ACK_HEADER = struct.Struct('!4sB')
ACK_ITEM = struct.Struct('!I')
MAX_ACKS = 32


def encode_ack_batch(ticks):
    ticks = tuple(ticks)
    if not 1 <= len(ticks) <= MAX_ACKS or not all(_tick(t) for t in ticks) or len(set(ticks)) != len(ticks):
        raise ValueError('Invalid ACK batch')
    return ACK_HEADER.pack(b'PLA4', len(ticks)) + b''.join(ACK_ITEM.pack(t) for t in ticks)


def decode_ack_batch(packet):
    if len(packet) < ACK_HEADER.size:
        raise ValueError('Truncated ACK batch')
    magic, n = ACK_HEADER.unpack_from(packet)
    if magic != b'PLA4' or not 1 <= n <= MAX_ACKS or len(packet) != ACK_HEADER.size + n * ACK_ITEM.size:
        raise ValueError('Invalid ACK batch')
    ticks = tuple(t for t, in ACK_ITEM.iter_unpack(packet[ACK_HEADER.size:]))
    if len(set(ticks)) != n:
        raise ValueError('Duplicate ACK tick')
    return ticks


class AckBatcher:
    """ACK actual received packet ticks only; bounded pending set, retry on backpressure."""
    def __init__(self, interval=.025):
        if not math.isfinite(interval) or not 0 < interval <= .1:
            raise ValueError('Invalid ACK interval')
        self.interval = interval
        self.pending = OrderedDict()
        self.clock = None
        self.sent_batches = self.sent_ticks = self.wire_bytes = self.evicted = 0

    def _clock(self, now):
        if not math.isfinite(now) or (self.clock is not None and now < self.clock):
            raise ValueError('Nonmonotonic ACK clock')
        self.clock = now

    def note(self, tick, now):
        if not _tick(tick): raise ValueError('Invalid ACK tick')
        self._clock(now)
        self.pending.setdefault(tick, now)
        if len(self.pending) > MAX_ACKS * 4:
            self.pending.popitem(last=False)
            self.evicted += 1

    def flush(self, send, now, force=False):
        self._clock(now)
        if not self.pending: return False
        if not force and len(self.pending) < MAX_ACKS and now-next(iter(self.pending.values())) < self.interval:
            return False
        ticks = tuple(self.pending)[:MAX_ACKS]
        packet = encode_ack_batch(ticks)
        try:
            n = send(packet)
            if n is not None and n != len(packet): raise RuntimeError('Partial ACK datagram')
        except BlockingIOError:
            return False
        for t in ticks: del self.pending[t]
        self.sent_batches += 1
        self.sent_ticks += len(ticks)
        self.wire_bytes += len(packet)+OVERHEAD
        return True


@dataclass(frozen=True)
class PacingConfig:
    initial_kbps: float = 600.
    min_kbps: float = 40.
    max_kbps: float = 1500.
    interval: float = .1
    delay_threshold: float = .035
    timeout_floor: float = .25
    increase_kbps: float = 30.
    decrease_factor: float = .75
    def __post_init__(self):
        vals=(self.initial_kbps,self.min_kbps,self.max_kbps,self.interval,self.delay_threshold,self.timeout_floor,self.increase_kbps,self.decrease_factor)
        if not all(math.isfinite(x) and x>0 for x in vals) or not self.min_kbps <= self.initial_kbps <= self.max_kbps or not .05 <= self.interval <= 1 or self.timeout_floor < .15 or not .1 <= self.decrease_factor < 1:
            raise ValueError('Invalid pacing configuration')


@dataclass
class _Timing:
    outstanding: OrderedDict
    srtt: float = 0.
    rttvar: float = 0.
    min_rtt: float = math.inf
    acked: int = 0
    timed_out: int = 0


class FeedbackSession:
    """Application-facing sparse replication session with a shared feedback controller.
    step() uses real elapsed time, caps credit after scheduler stalls, and never
    receives path capacity. ACKs must arrive via authenticated/application-bound peers.
    This experimental controller is not a standardized congestion control protocol.
    """
    def __init__(self, receivers, config=None, replication=None):
        self.config = config or PacingConfig()
        self.engine = ReplicationSession(receivers, replication or ReplicationConfig())
        self.timing = {i:_Timing(OrderedDict()) for i in self.engine.players}
        self.rate_kbps = self.config.initial_kbps
        self.clock = self.last_step = self.window_start = None
        self.window_sent = self.window_acked = self.window_lost = 0
        self.window_delays = {}
        self.increases = self.decreases = self.holds = 0
        self.ignored_acks = self.late_acks = self.ack_batches = self.ack_wire_bytes = 0
        self.history = []

    def _now(self, now):
        now = time.monotonic() if now is None else now
        if not math.isfinite(now) or (self.clock is not None and now < self.clock): raise ValueError('Nonmonotonic pacing clock')
        self.clock = now
        return now

    def _timeout(self, p):
        return max(self.config.timeout_floor, p.srtt+4*p.rttvar)

    def _expire(self, now):
        for p in self.timing.values():
            limit = self._timeout(p)
            while p.outstanding:
                tick, (sent, wire) = next(iter(p.outstanding.items()))
                if now-sent < limit: break
                p.outstanding.pop(tick)
                p.timed_out += 1; self.window_lost += 1

    def _adjust(self, now):
        if self.window_start is None: self.window_start=now; return
        elapsed=now-self.window_start
        if elapsed < self.config.interval: return
        cfg=self.config
        # Mean excess RTT per observed peer, max across peers to protect slow paths.
        delay=max((s/n for s,n in self.window_delays.values()),default=0.)
        losses=self.window_lost
        samples=self.window_acked+losses
        ratio=losses/max(1,samples)
        utilization=self.window_sent/max(1.,self.rate_kbps*1000/8*elapsed)
        old=self.rate_kbps
        if losses and ratio >= .10 or delay >= cfg.delay_threshold:
            self.rate_kbps=max(cfg.min_kbps,old*cfg.decrease_factor)
            reason='timeout' if losses and ratio>=.10 else 'delay'
        elif self.window_acked and not losses and utilization>=.75 and delay < cfg.delay_threshold*.9:
            self.rate_kbps=min(cfg.max_kbps,old+cfg.increase_kbps)
            reason='increase'
        else: reason='hold'
        if self.rate_kbps>old: self.increases+=1
        elif self.rate_kbps<old: self.decreases+=1
        else: self.holds+=1
        self.history.append({'time_s':round(now,6),'rate_kbps':self.rate_kbps,'reason':reason,'acked':self.window_acked,'timeouts':losses,'excess_rtt_ms':1000*delay,'utilization':utilization})
        if len(self.history)>1000: del self.history[0]
        self.window_start=now; self.window_sent=self.window_acked=self.window_lost=0; self.window_delays.clear()

    def acknowledge(self, receiver, packet, now=None):
        ticks=decode_ack_batch(packet)
        if receiver not in self.timing: return 0
        now=self._now(now); p=self.timing[receiver]
        self._expire(now)
        self.ack_batches+=1; self.ack_wire_bytes+=len(packet)+OVERHEAD
        count=0
        for tick in ticks:
            if not self.engine.acknowledge(receiver,tick): self.ignored_acks+=1; continue
            count+=1
            record=p.outstanding.pop(tick,None)
            if record is None: self.late_acks+=1; continue
            sent,wire=record; rtt=max(1e-6,now-sent)
            p.min_rtt=min(p.min_rtt,rtt)
            if not p.srtt: p.srtt=rtt; p.rttvar=rtt/2
            else:
                p.rttvar=.75*p.rttvar+.25*abs(p.srtt-rtt)
                p.srtt=.875*p.srtt+.125*rtt
            p.acked+=1; self.window_acked+=1
            s,n=self.window_delays.get(receiver,(0.,0))
            self.window_delays[receiver]=(s+max(0.,rtt-p.min_rtt),n+1)
        return count

    def step(self, world, send, *, now=None, acks=None):
        now=self._now(now); self._expire(now); self._adjust(now)
        dt=1/HZ if self.last_step is None else min(.05,now-self.last_step)
        self.last_step=now
        budget=self.rate_kbps*1000/8*dt
        def submit(i,packet):
            n=send(i,packet)
            if n is not None and n!=len(packet): raise RuntimeError('Partial datagram')
            tick,_=decode_patch(packet)
            p=self.timing[i]; wire=len(packet)+OVERHEAD
            p.outstanding[tick]=(now,wire); self.window_sent+=wire
            # Keep timing history bounded independently of replication history.
            if len(p.outstanding)>256:
                p.outstanding.popitem(last=False); p.timed_out+=1; self.window_lost+=1
            return n
        return self.engine.step(world,submit,acks=acks,budget_bytes=budget)

    def check(self):
        assert self.config.min_kbps <= self.rate_kbps <= self.config.max_kbps
        assert all(len(p.outstanding)<=256 for p in self.timing.values())
        assert all(self.engine.peers[i].packets == p.acked+p.timed_out+len(p.outstanding) for i,p in self.timing.items())
        return self.engine.check()

    def metrics(self):
        return {'rate_kbps':self.rate_kbps,'increases':self.increases,'decreases':self.decreases,'holds':self.holds,
                'ack_batches':self.ack_batches,'ack_wire_bytes':self.ack_wire_bytes,'ignored_acks':self.ignored_acks,'late_acks':self.late_acks,
                'timing':{i:{'srtt_ms':p.srtt*1000,'min_rtt_ms':None if math.isinf(p.min_rtt) else p.min_rtt*1000,'acked':p.acked,'timeouts':p.timed_out,'outstanding':len(p.outstanding)} for i,p in self.timing.items()},
                'history':list(self.history),'replication':self.engine.metrics()}
