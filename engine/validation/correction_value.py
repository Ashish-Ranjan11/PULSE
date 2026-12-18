"""Experimental ranker; no production changes or fitted parameters."""
from collections import deque
from math import hypot
from pulse_netcode.common import HZ, predict_position
from pulse_netcode.replication import ReplicationSession

OFFSETS = (6, 12, 18, 24, 30, 36)
DEFAULT_DELAY = 9  # 50 ms, not ground-truth path information


def correction_value(state, old, version, tick, delays):
    """Conditional expected gain under a constant-velocity forecast.
    Delays are estimated forward delays in ticks, not one-way measurements.
    """
    gain = 0.
    for h in OFFSETS:
        delivered = sum(d <= h for d in delays) / len(delays)
        if not delivered:
            continue
        truth = (state[0] + state[2]*h/HZ, state[1] + state[3]*h/HZ)
        before = predict_position(old, version, tick+h)
        after = predict_position(state, tick, tick+h)
        gain += delivered * (hypot(truth[0]-before[0],truth[1]-before[1])
                             - hypot(truth[0]-after[0],truth[1]-after[1]))
    return gain / len(OFFSETS)


class AnalyticalSession(ReplicationSession):
    def __init__(self, receivers, config, *, feedback=True):
        super().__init__(receivers, config)
        self.feedback = feedback
        self.delays = {i: deque(maxlen=16) for i in self.players}
        self.peer_ids = {id(peer): i for i, peer in self.peers.items()}

    def acknowledge(self, receiver, tick):
        accepted = super().acknowledge(receiver, tick)
        if accepted:
            # Evaluation delivers ACKs before step(); RTT includes ACK batching.
            self.delays[receiver].append(max(1., (self.tick+1-tick)/2))
        return accepted

    def _rank_delays(self, peer):
        delays = tuple(self.delays[self.peer_ids[id(peer)]]) if self.feedback else ()
        return delays or (DEFAULT_DELAY,)

    def _candidates(self, peer, acks):
        rows = super()._candidates(peer, acks)
        delays = self._rank_delays(peer)
        ranked = []
        for priority, entity, change in rows:
            if priority[0] == 2:
                version, (old, old_ack) = peer.known[entity]
                score = correction_value(change[0], old, version, self.tick, delays)
                score += .03*(self.tick-version)/self.config.refresh_ticks + .08*(change[1]!=old_ack)
                priority = (2, -score, peer.last.get(entity,-1), entity)
            ranked.append((priority, entity, change))
        return sorted(ranked, key=lambda row: row[0])
