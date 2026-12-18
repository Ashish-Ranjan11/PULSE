"""Diagnostic only: perfect conditional forward delay, not a deployable policy.

The oracle cannot see future motion or the loss flag when ranking; only the
synthetic delay assigned to a packet submitted at the current tick.
"""
from validation.correction_value import AnalyticalSession


class OracleDelaySession(AnalyticalSession):
    def __init__(self, receivers, config, data):
        super().__init__(receivers, config, feedback=False)
        self._oracle_data = data

    def _rank_delays(self, peer):
        delay, _ = self._oracle_data[self.tick, self.peer_ids[id(peer)]]
        return (delay,)
