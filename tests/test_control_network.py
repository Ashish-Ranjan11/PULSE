import unittest

from src.control_network import (
    Network,
    make_trace,
    RATES,
    HORIZON,
    QUEUE_LIMIT,
)


class ControlNetworkTests(unittest.TestCase):

    def test_trace_reproducibility(self):

        self.assertEqual(
            make_trace(5, 42),
            make_trace(5, 42)
        )

        self.assertNotEqual(
            make_trace(5, 42),
            make_trace(5, 43)
        )

    def test_branch_isolation(self):

        net = Network(make_trace(5, 42))

        net.advance(60, 450)

        features = net.features()

        before = (
            net.t,
            net.sent,
            net.queue_bytes,
            list(net.flight),
            list(net.queue),
            list(net.reports)
        )

        outcomes = {
            r: net.outcome(r)
            for r in RATES
        }

        self.assertEqual(
            before,
            (
                net.t,
                net.sent,
                net.queue_bytes,
                list(net.flight),
                list(net.queue),
                list(net.reports)
            )
        )

        self.assertEqual(
            features,
            net.features()
        )

        self.assertEqual(
            outcomes,
            {
                r: net.outcome(r)
                for r in reversed(RATES)
            }
        )

    def test_packet_conservation(self):

        net = Network(make_trace(20, 42))

        for rate in RATES:

            net.advance(rate, HORIZON)

            self.assertEqual(
                net.sent,
                net.received
                + net.queue_drops
                + net.channel_drops
                + len(net.queue)
                + len(net.flight)
            )

            self.assertLessEqual(
                net.queue_bytes,
                QUEUE_LIMIT+1e-6
            )

    def test_rate_accounting(self):

        for rate in RATES:

            net = Network(
                ((10000, 0, False),)*180
            )

            net.advance(rate, 180)

            self.assertEqual(net.sent, rate)

            self.assertEqual(net.received, rate)

            self.assertEqual(
                net.queue_drops
                + net.channel_drops,
                0
            )

    def test_future_trace_cannot_change_features(self):

        trace = make_trace(5, 42)

        a = Network(trace)

        b = Network(
            trace[:450]
            + ((0, 0, True),)*(len(trace)-450)
        )

        a.advance(60, 450)
        b.advance(60, 450)

        self.assertEqual(
            a.features(),
            b.features()
        )

        self.assertNotEqual(
            a.outcome(60),
            b.outcome(60)
        )

    def test_delayed_feedback(self):

        net = Network(make_trace(5, 42))

        net.advance(60, 450)

        before = net.features()

        last = net.reports[-1]

        net.reports[-1] = (
            last[0],
            999999,
            last[2],
            last[3],
            last[4]
        )

        self.assertEqual(
            before,
            net.features()
        )


if __name__ == "__main__":
    unittest.main()
