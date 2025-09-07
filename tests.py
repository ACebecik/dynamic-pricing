import unittest
from duopoly import p, State, RingBuffer, RLS2

class TestStructures(unittest.TestCase):
    def test_ringbuffer_rollover(self):
        rb = RingBuffer.create(3)
        rb.push(1, 10)
        rb.push(2, 20)
        rb.push(3, 30)
        rb.push(4, 40)  # should overwrite the oldest

        # Use direct arrays instead of .values()
        count = rb.count()
        self.assertEqual(count, 3)
        # oldest should have been overwritten
        self.assertIn(2.0, rb.prices)
        self.assertIn(20.0, rb.qty)

    def test_rls_update(self):
        rls = RLS2.create()
        rls.update(1.0, 2.0)
        rls.update(2.0, 4.0)
        a, b = rls.theta
        # should be close to y = 2x
        self.assertAlmostEqual(b, 2.0, delta=0.5)

class TestPricing(unittest.TestCase):
    def test_p_function_runs(self):
        # cold start call
        price, state = p(min_price=1.0, max_price=10.0)
        self.assertTrue(1.0 <= price <= 10.0)
        # feed in one observation with kwargs style
        obs = dict(min_price=1.0, max_price=10.0, last_price=5.0, last_quantity=8.0)
        price, state = p(information_dump=state, **obs)
        self.assertTrue(1.0 <= price <= 10.0)

if __name__ == "__main__":
    unittest.main()
