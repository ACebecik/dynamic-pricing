import unittest
import numpy as np
from duopoly import RingBuffer, RLS2, State, p

class TestRingBuffer(unittest.TestCase):
    def test_push_and_count(self):
        rb = RingBuffer.create(3)
        rb.push(10, 100)
        rb.push(20, 200)
        self.assertEqual(rb.count(), 2)
        rb.push(30, 300)
        self.assertEqual(rb.count(), 3)
        # Rollover
        rb.push(40, 400)
        self.assertEqual(rb.count(), 3)
        self.assertEqual(rb.prices[0], 40)  # overwritten first
        self.assertEqual(rb.qty[0], 400)

class TestRLS2(unittest.TestCase):
    def test_update_predict(self):
        rls = RLS2.create()
        # simple linear relation: q = 2*p + 1
        for p_val in [1, 2, 3, 4, 5]:
            rls.update(p_val, 2*p_val+1, comp_p=0.0)
        # prediction close to real
        pred = rls.predict_q(6, 0.0)
        self.assertAlmostEqual(pred, 13.0, delta=1.0)

class TestStateAndPricing(unittest.TestCase):
    def test_state_creation(self):
        st = State.create()
        self.assertEqual(st.t, 0)
        self.assertEqual(st.rb.count(), 0)
        self.assertEqual(len(st.rls.theta), 3)

    def test_pricing_function_returns_bounds(self):
        price, info = p(min_price=1.0, max_price=10.0)
        self.assertTrue(1.0 <= price <= 10.0)
        # Feed back last observation
        obs = {"min_price": 1.0, "max_price": 10.0, "last_price": price, "last_quantity": 5.0, "competitor_price": 7.0}
        price2, info2 = p(information_dump=info, **obs)
        self.assertTrue(1.0 <= price2 <= 10.0)

if __name__ == "__main__":
    unittest.main()
