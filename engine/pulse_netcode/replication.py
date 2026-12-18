"""PULSE sparse, ACK-driven entity replication (wire PLE3).

Application owns clock, connection identity and UDP I/O. One packet per receiver
per tick, shared token bucket, absolute entity states (not byte deltas).
"""
from collections import OrderedDict, deque
from dataclasses import dataclass, field
import math
import struct

from .common import predict_position, _id
from .common import HZ

MAGIC = b'PLE3'
HEADER = struct.Struct('!4sIH')
RECORD = struct.Struct('!IBffffi')
ACK = struct.Struct('!4sI')
MAX_PAYLOAD = 1200
OVERHEAD = 28
MAX_RECORDS = (MAX_PAYLOAD - HEADER.size) // RECORD.size
MAX_ACTIVE = 256
MAX_IDS = 4096
HISTORY = 256
MIN_WIRE = HEADER.size + RECORD.size + OVERHEAD


def _tick(t):
    return type(t) is int and 0 <= t <= 0xffffffff


def _state(s):
    if len(s) != 4 or not all(math.isfinite(v) for v in s):
        raise ValueError('Expected finite x,y,vx,vy')
    if max(abs(s[0]), abs(s[1])) > 1e6 or max(abs(s[2]), abs(s[3])) > 1e4:
        raise ValueError('State outside supported range')
    return tuple(s)


def encode_patch(tick, changes):
    """changes: entity -> (state, input_ack), or None for a tombstone."""
    if not _tick(tick) or not 1 <= len(changes) <= MAX_RECORDS:
        raise ValueError('Invalid patch tick or count')
    result = bytearray(HEADER.pack(MAGIC, tick, len(changes)))
    for i, change in changes.items():
        if not _id(i): raise ValueError('Invalid entity ID')
        if change is None:
            result.extend(RECORD.pack(i, 0, 0., 0., 0., 0., -1))
        else:
            s, ack = change
            if type(ack) is not int or not -1 <= ack <= 0x7fffffff: raise ValueError('Invalid input ACK')
            result.extend(RECORD.pack(i, 1, *_state(s), ack))
    return bytes(result)


def decode_patch(packet):
    if not HEADER.size <= len(packet) <= MAX_PAYLOAD: raise ValueError('Invalid payload size')
    magic, tick, count = HEADER.unpack_from(packet)
    if magic != MAGIC or not 1 <= count <= MAX_RECORDS or len(packet) != HEADER.size + count*RECORD.size:
        raise ValueError('Invalid sparse patch')
    changes = {}
    for i, op, x, y, vx, vy, ack in RECORD.iter_unpack(packet[HEADER.size:]):
        if not _id(i) or i in changes: raise ValueError('Invalid or duplicate ID')
        if op == 0 and (x,y,vx,vy,ack) == (0.,0.,0.,0.,-1): changes[i] = None
        elif op == 1 and ack >= -1: changes[i] = (_state((x,y,vx,vy)),ack)
        else: raise ValueError('Invalid record')
    return tick, changes


def encode_ack(tick):
    if not _tick(tick): raise ValueError('Invalid ACK tick')
    return ACK.pack(b'PLA3',tick)


def decode_ack(packet):
    if len(packet) != ACK.size: raise ValueError('Invalid ACK length')
    magic,tick = ACK.unpack(packet)
    if magic != b'PLA3': raise ValueError('Invalid ACK magic')
    return tick


class ReplicationReceiver:
    def __init__(self):
        self.world, self.input_acks, self.versions = {}, {}, {}
        self.applied = self.stale = self.packets = 0
    def receive(self, packet, now_tick=None):
        """Return packet tick for ACK, even when some records were superseded."""
        tick, changes = decode_patch(packet)
        if now_tick is not None and tick > now_tick: raise ValueError('Future packet')
        if len(self.versions.keys() | changes.keys()) > MAX_IDS: raise ValueError('Entity ID lifetime limit')
        for i, change in changes.items():
            if tick <= self.versions.get(i,-1):
                self.stale += 1
                continue
            self.versions[i] = tick
            if change is None:
                self.world.pop(i,None); self.input_acks.pop(i,None)
            else:
                state, ack = change
                self.world[i] = state
                if ack >= 0: self.input_acks[i] = ack
                else: self.input_acks.pop(i,None)
            self.applied += 1
        self.packets += 1
        return tick
    def position(self, entity, now_tick):
        return predict_position(self.world[entity],self.versions[entity],now_tick)


@dataclass(frozen=True)
class ReplicationConfig:
    budget_kbps: float = 1500.
    error_m: float = .08
    velocity_mps: float = .30
    refresh_ticks: int = 90
    retry_ticks: int = 9
    policy: str = "adaptive"
    def __post_init__(self):
        if self.policy not in ('age','adaptive','learned'): raise ValueError('Invalid policy')
        if not all(math.isfinite(x) and x > 0 for x in (self.budget_kbps,self.error_m,self.velocity_mps)):
            raise ValueError('Invalid budget or thresholds')
        if type(self.retry_ticks) is not int or type(self.refresh_ticks) is not int or not 1 <= self.retry_ticks <= self.refresh_ticks <= HZ*10:
            raise ValueError('Invalid retry/refresh interval')


@dataclass
class _Peer:
    known: dict = field(default_factory=dict) # entity -> (acked packet tick, record)
    last: dict = field(default_factory=dict) # entity -> last submitted packet tick
    inflight: OrderedDict = field(default_factory=OrderedDict)
    packets: int = 0
    records: int = 0
    tombstones: int = 0
    acks: int = 0
    expired: int = 0
    blocked: int = 0
    wire: int = 0


class ReplicationSession:
    def __init__(self, receivers, config=None):
        ids = tuple(receivers)
        if not 1 <= len(ids) <= 64 or len(set(ids)) != len(ids) or not all(_id(i) for i in ids):
            raise ValueError('Invalid fixed receiver roster')
        self.config = config if config is not None else ReplicationConfig()
        if not isinstance(self.config,ReplicationConfig): raise TypeError('Expected ReplicationConfig')
        self.players = tuple(sorted(ids))
        self.peers = {i:_Peer() for i in self.players}
        self.tick = -1
        self.world = {}
        self.revision = {}
        self.tokens = self.available = self.discarded = 0.
        self.serialized = 0
        self.cursor = 0
        self.max_payload = 0
        self.failed = False
        self.motion_history = deque(maxlen=10)
        self.ranker = None
        if self.config.policy == "learned":
            from .learned import LearnedRanker
            self.ranker = LearnedRanker()

    def acknowledge(self, receiver, tick):
        """Only an actually submitted packet can advance receiver knowledge."""
        if receiver not in self.peers or not _tick(tick): return False
        peer = self.peers[receiver]
        records = peer.inflight.pop(tick,None)
        if records is None: return False
        for i, change in records.items():
            if tick > peer.known.get(i,(-1,None))[0]: peer.known[i] = (tick,change)
        peer.acks += 1
        return True

    def _candidates(self, peer, acks):
        k,cfg = self.tick,self.config
        result = []
        # Include removed entities only if this receiver may know them.
        for i in self.world.keys() | peer.last.keys():
            state = self.world.get(i)
            version, old = peer.known.get(i,(-1,None))
            last = peer.last.get(i,-1)
            revision = self.revision[i]
            lifecycle = version < revision
            if state is None and not lifecycle and old is None: continue
            if last >= revision and k-last < cfg.retry_ticks: continue
            change = None if state is None else (state,acks.get(i,-1))
            if lifecycle or old is None or state is None:
                # Oldest service first, including never-sent entities.
                priority = (0,last,i)
            else:
                previous, old_ack = old
                age = k-version
                x,y = predict_position(previous,version,k)
                error = math.hypot(state[0]-x,state[1]-y)
                velocity = math.hypot(state[2]-previous[2],state[3]-previous[3])
                if age >= cfg.refresh_ticks:
                    priority = (1,last,i)
                elif cfg.policy == 'age':
                    priority = (2,version,last,i)
                elif error >= cfg.error_m or velocity >= cfg.velocity_mps or change[1] != old_ack:
                    score = error/cfg.error_m + velocity/cfg.velocity_mps + age/cfg.refresh_ticks + (change[1]!=old_ack)
                    if self.ranker is not None:
                        from .learned import features
                        previous_state = self.motion_history[0].get(i,state)
                        # Input ACK changes are not part of the position model.
                        score = self.ranker(features(state,previous_state,previous,version,k)) + .03*age/cfg.refresh_ticks + .08*(change[1]!=old_ack)
                    priority = (2,-score,last,i)
                else: continue
            result.append((priority,i,change))
        result.sort(key=lambda row:row[0])
        return result

    def step(self, world, send, *, acks=None, budget_bytes=None):
        if self.failed: raise RuntimeError('Session failed; create a new one')
        if not callable(send): raise ValueError('Expected send callback')
        k = self.tick+1
        if not _tick(k): raise OverflowError('Tick exhausted')
        if len(world)>MAX_ACTIVE or not all(_id(i) for i in world): raise ValueError('Invalid active entity roster')
        current = {i:_state(s) for i,s in world.items()}
        acks = dict(acks or {})
        if any(i not in current or type(a) is not int or not -1<=a<=0x7fffffff for i,a in acks.items()): raise ValueError('Invalid input ACKs')
        if len(self.revision.keys() | current.keys()) > MAX_IDS: raise ValueError('Entity ID lifetime limit')
        if budget_bytes is None: budget_bytes=self.config.budget_kbps*1000/8/HZ
        if not math.isfinite(budget_bytes) or budget_bytes<0: raise ValueError('Invalid byte budget')
        for i in self.world.keys() ^ current.keys(): self.revision[i] = k
        self.world,self.tick = current,k
        self.motion_history.append(current)
        self.available += budget_bytes
        # Cap burst to one MTU or one tick's supplied budget, whichever larger.
        cap = max(MAX_PAYLOAD+OVERHEAD,budget_bytes)
        total = self.tokens+budget_bytes
        self.tokens = min(total,cap)
        self.discarded += total-self.tokens
        # At most one packet per peer per step. Cursor advances after each send.
        start = self.cursor
        for offset in range(len(self.players)):
            if self.tokens + 1e-9 < MIN_WIRE: break
            slot=(start+offset)%len(self.players); i=self.players[slot]; peer=self.peers[i]
            candidates=self._candidates(peer,acks)
            if not candidates: continue
            count=min(MAX_RECORDS,int((self.tokens+1e-9-OVERHEAD-HEADER.size)//RECORD.size))
            changes={entity:change for _,entity,change in candidates[:count]}
            packet=encode_patch(k,changes); wire=len(packet)+OVERHEAD
            try:
                result=send(i,packet)
                if result is not None and result != len(packet): raise RuntimeError('Datagram was not fully submitted')
            except BlockingIOError:
                peer.blocked += 1
                continue
            except Exception:
                self.failed=True
                raise
            self.tokens=max(0.,self.tokens-wire); self.serialized+=wire
            self.cursor=(slot+1)%len(self.players)
            # Store wire-rounded values, not unquantized original states.
            _,canonical=decode_patch(packet)
            peer.inflight[k]=canonical
            while len(peer.inflight)>HISTORY:
                peer.inflight.popitem(last=False); peer.expired+=1
            for entity in changes: peer.last[entity]=k
            peer.packets+=1; peer.records+=len(changes); peer.wire+=wire
            peer.tombstones+=sum(v is None for v in changes.values())
            self.max_payload=max(self.max_payload,len(packet))
        return k

    def check(self):
        assert self.serialized <= self.available+1e-6
        assert math.isclose(self.available,self.serialized+self.tokens+self.discarded,rel_tol=1e-10,abs_tol=1e-6)
        assert self.serialized == sum(p.wire for p in self.peers.values())
        assert len(self.revision)<=MAX_IDS
        for p in self.peers.values():
            assert len(p.inflight)<=HISTORY and len(p.known)<=MAX_IDS and len(p.last)<=MAX_IDS
            assert p.packets == p.acks+p.expired+len(p.inflight)
        return True

    def metrics(self):
        return {'tick':self.tick,'active_entities':len(self.world),'serialized_bytes':self.serialized,
                'available_bytes':self.available,'discarded_budget_bytes':self.discarded,'token_bytes':self.tokens,
                'max_udp_payload_bytes':self.max_payload,'receivers':{i:{'packets':p.packets,'entity_records':p.records,
                'tombstones':p.tombstones,'acked_packets':p.acks,'unacked_packets':len(p.inflight),'expired_ack_history':p.expired,
                'host_backpressure':p.blocked,'wire_bytes':p.wire} for i,p in self.peers.items()}}
