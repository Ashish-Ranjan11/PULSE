"""Causal motion-aware correction ranking and isolated offline labels.

This module is experimental. It does not change the wire protocol,
admission, deadlines, receiver extrapolator, or production default.
"""
from dataclasses import dataclass
from math import hypot

from pulse_netcode.common import HZ, predict_position
from pulse_netcode.replication import (
    HEADER, MAX_RECORDS, OVERHEAD, RECORD, ReplicationSession,
)
from validation.correction_value import DEFAULT_DELAY, OFFSETS, correction_value

MAX_ACCEL = 30.0  # m/s^2; deliberately fixed before evaluation
HISTORY_TICKS = 9  # 50 ms
PERSISTENCE_S = 0.10  # acceleration acts for 100 ms, then velocity is held


def acceleration(state, prior, elapsed_ticks):
    """Estimate total acceleration vector with a magnitude bound."""
    if prior is None or elapsed_ticks <= 0:
        return (0., 0.)
    ax = (state[2] - prior[2]) * HZ / elapsed_ticks
    ay = (state[3] - prior[3]) * HZ / elapsed_ticks
    scale = min(1., MAX_ACCEL / max(hypot(ax, ay), 1e-12))
    return ax * scale, ay * scale


def forecast(state, a, offset):
    """Constant acceleration for min(h, 100ms), then constant velocity."""
    dt = offset / HZ
    active = min(dt, PERSISTENCE_S)
    weight = active * (dt - .5 * active)
    return (state[0] + state[2] * dt + a[0] * weight,
            state[1] + state[3] * dt + a[1] * weight)


def error_gain(old, version, state, tick, future, offset):
    before = predict_position(old, version, tick + offset)
    after = predict_position(state, tick, tick + offset)
    return hypot(future[0] - before[0], future[1] - before[1]) - hypot(
        future[0] - after[0], future[1] - after[1])


def motion_value(state, old, version, tick, a):
    """Expected position-error reduction given the same fixed 50ms arrival."""
    return sum(error_gain(old, version, state, tick, forecast(state, a, h), h)
               for h in OFFSETS if h >= DEFAULT_DELAY) / len(OFFSETS)


def history_acceleration(session, entity, state):
    # step() stored current world as the last item. Reject history predating
    # the most recent lifecycle revision (entity ID may have been reused).
    elapsed = min(HISTORY_TICKS, len(session.motion_history) - 1)
    if elapsed <= 0 or session.tick - elapsed < session.revision[entity]:
        return (0., 0.)
    prior = session.motion_history[-1-elapsed].get(entity)
    return acceleration(state, prior, elapsed)


def bonus(session, version, old_ack, new_ack):
    return .03 * (session.tick-version)/session.config.refresh_ticks + .08*(old_ack != new_ack)


class MotionSession(ReplicationSession):
    """Change only ordinary candidate ranking; no future states or path oracle."""
    def _candidates(self, peer, acks):
        rows = super()._candidates(peer, acks)
        ranked = []
        for priority, entity, change in rows:
            if priority[0] == 2:
                version, (old, old_ack) = peer.known[entity]
                a = history_acceleration(self, entity, change[0])
                score = motion_value(change[0], old, version, self.tick, a)
                score += bonus(self, version, old_ack, change[1])
                priority = (2, -score, peer.last.get(entity,-1), entity)
            ranked.append((priority, entity, change))
        return sorted(ranked, key=lambda row: row[0])


@dataclass(frozen=True)
class Candidate:
    entity: int
    state: tuple
    old: tuple
    version: int
    acceleration: tuple
    adaptive_priority: tuple
    bonus: float


class ProbeSession(ReplicationSession):
    """Record contended Adaptive decisions, never read future worlds.

    Log a group at most every 18 ticks per peer. Groups include every ordinary
    candidate competing for actual remaining packet slots; no sampling on labels.
    """
    def __init__(self, ids, config):
        super().__init__(ids, config)
        self._peer_id = {id(p): i for i,p in self.peers.items()}
        self._last_probe = {}
        self.groups = []

    def _candidates(self, peer, acks):
        rows = super()._candidates(peer, acks)
        i = self._peer_id[id(peer)]
        if self.tick < 2 * HZ or self.tick - self._last_probe.get(i,-HZ) < 18:
            return rows
        ordinary = [row for row in rows if row[0][0] == 2]
        slots = min(MAX_RECORDS, int((self.tokens + 1e-9 - OVERHEAD - HEADER.size)//RECORD.size))
        slots -= len(rows) - len(ordinary)
        if not 0 < slots < len(ordinary):
            return rows
        group = []
        for priority, entity, (state, new_ack) in ordinary:
            version, (old, old_ack) = peer.known[entity]
            group.append(Candidate(entity, state, old, version,
                history_acceleration(self, entity, state), priority,
                bonus(self, version, old_ack, new_ack)))
        self.groups.append((self.tick, i, slots, tuple(group)))
        self._last_probe[i] = self.tick
        return rows


def label(candidate, tick, worlds):
    """Isolated conditional label: one successful correction vs no correction.

    Hold known and new snapshots fixed; no intervening packets or loss; use
    actual future positions only here, after the sender's run has finished.
    """
    return sum(error_gain(candidate.old, candidate.version, candidate.state, tick,
                          worlds[tick+h][candidate.entity], h)
               for h in OFFSETS if h >= DEFAULT_DELAY) / len(OFFSETS)


def evaluate_probe(groups, worlds):
    """Top-k regret (cm per slot) relative to a conditional-label oracle."""
    totals = dict(adaptive=0., analytic_fixed=0., motion=0.)
    abs_errors = dict(analytic_fixed=0., motion=0.)
    nslots = nrows = ngroups = 0
    for tick, _, slots, candidates in groups:
        if tick + max(OFFSETS) >= len(worlds):
            continue
        if any(c.entity not in worlds[tick+h] for c in candidates for h in OFFSETS):
            continue
        values = [label(c, tick, worlds) for c in candidates]
        cv = [correction_value(c.state,c.old,c.version,tick,(DEFAULT_DELAY,)) for c in candidates]
        ca = [motion_value(c.state,c.old,c.version,tick,c.acceleration) for c in candidates]
        oracle = sum(sorted(values, reverse=True)[:slots])
        def pick(scores):
            return sorted(range(len(candidates)),
                          key=lambda j:(-(scores[j]+candidates[j].bonus),
                                         candidates[j].adaptive_priority[-2], candidates[j].entity))[:slots]
        chosen = dict(adaptive=sorted(range(len(candidates)),
                         key=lambda j:candidates[j].adaptive_priority)[:slots],
                      analytic_fixed=pick(cv),motion=pick(ca))
        for name, indices in chosen.items():
            totals[name] += max(0., oracle-sum(values[j] for j in indices))
        for name, scores in (('analytic_fixed',cv),('motion',ca)):
            abs_errors[name] += sum(abs(x-y) for x,y in zip(scores,values))
        ngroups += 1; nslots += slots; nrows += len(candidates)
    if not nslots:
        return dict(groups=0,slots=0,candidates=0,regret_cm=None,label_mae_cm=None)
    return dict(groups=ngroups,slots=nslots,candidates=nrows,
                regret_cm={k:100*v/nslots for k,v in totals.items()},
                label_mae_cm={k:100*v/nrows for k,v in abs_errors.items()})
