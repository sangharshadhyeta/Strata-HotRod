"""A client that vanishes without closing is cancelled; a slow or idle one is not."""
import unittest

from serve.server import CLIENT_DEAD_S, DeadPeer, client_dead_s


class DeadClient(unittest.TestCase):
    def test_unacknowledged_and_silent_long_enough(self):
        p = DeadPeer(60)
        self.assertFalse(p.update(0, 3, 0.0))
        self.assertFalse(p.update(59, 3, 59.0))
        self.assertTrue(p.update(60, 3, 60.0))

    def test_a_slow_reader_is_kept(self):
        p = DeadPeer(60)
        for now in range(0, 700, 10):
            self.assertFalse(p.update(now, 0, 500.0))      # a full window: nothing unacknowledged
        for now in range(0, 700, 10):
            self.assertFalse(p.update(now, 2, 0.2))        # data in flight, ACKs arriving

    def test_old_last_ack_alone_is_not_enough(self):
        p = DeadPeer(60)
        self.assertFalse(p.update(100, 1, 300.0))          # idle for minutes, then data just sent
        self.assertFalse(p.update(101, 0, 0.0))
        self.assertFalse(p.update(200, 1, 90.0))

    def test_config(self):
        self.assertEqual(client_dead_s({}), CLIENT_DEAD_S)
        self.assertEqual(client_dead_s({"client_dead_s": 0}), 0.0)
        for bad in (-1, True, "60"):
            self.assertRaises(ValueError, client_dead_s, {"client_dead_s": bad})


if __name__ == "__main__":
    unittest.main()
