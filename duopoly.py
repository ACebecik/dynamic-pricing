
from dataclasses import dataclass, asdict
import numpy as np
from typing import Any, Dict, Optional, Tuple

# ========== Lightweight bounded ring buffer ==========
@dataclass
class RingBuffer:
    size: int
    prices: np.ndarray
    qty: np.ndarray
    idx: int = 0
    filled: bool = False

    @staticmethod
    def create(size: int) -> "RingBuffer":
        return RingBuffer(size=size,
                          prices=np.zeros(size, dtype=np.float64),
                          qty=np.zeros(size, dtype=np.float64))

    def push(self, price: float, demand: float) -> None:
        self.prices[self.idx] = float(price)
        self.qty[self.idx] = float(demand)
        self.idx = (self.idx + 1) % self.size
        if self.idx == 0:
            self.filled = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "size": self.size,
            "prices": self.prices.tolist(),
            "qty": self.qty.tolist(),
            "idx": self.idx,
            "filled": self.filled,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "RingBuffer":
        rb = RingBuffer(
            size=int(d["size"]),
            prices=np.array(d["prices"], dtype=np.float64),
            qty=np.array(d["qty"], dtype=np.float64),
            idx=int(d["idx"]),
            filled=bool(d["filled"]),
        )
        return rb

    def count(self) -> int:
        return self.size if self.filled else self.idx

# ========== Recursive Least Squares for q = a + b * p ==========
@dataclass
class RLS2:
    theta: np.ndarray    # shape (2, ) -> [a, b]
    P: np.ndarray        # shape (2, 2)
    lam: float = 1.0     # forgetting factor, 1.0 for no forgetting
    delta: float = 1e6   # initial covariance scale

    @staticmethod
    def create(lam: float = 1.0, delta: float = 1e6) -> "RLS2":
        theta = np.zeros(2, dtype=np.float64)
        P = np.eye(2, dtype=np.float64) * delta
        return RLS2(theta=theta, P=P, lam=lam, delta=delta)

    def update(self, p: float, q: float) -> None:
        x = np.array([1.0, float(p)], dtype=np.float64)  # [1, p]
        # RLS gain
        Px = self.P.dot(x)
        denom = self.lam + x.T.dot(Px)
        K = Px / denom
        # prediction error
        y_hat = self.theta.dot(x)
        e = float(q) - y_hat
        # update theta and P
        self.theta = self.theta + K * e
        self.P = (self.P - np.outer(K, Px)) / self.lam

    def predict_q(self, p: float) -> float:
        return float(self.theta[0] + self.theta[1] * p)

    def to_dict(self) -> Dict[str, Any]:
        return {"theta": self.theta.tolist(), "P": self.P.tolist(),
                "lam": self.lam, "delta": self.delta}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "RLS2":
        return RLS2(theta=np.array(d["theta"], dtype=np.float64),
                    P=np.array(d["P"], dtype=np.float64),
                    lam=float(d["lam"]), delta=float(d["delta"]))

# ========== Compact state container ==========
@dataclass
class State:
    t: int
    rb: RingBuffer
    rls: RLS2
    last_price: Optional[float] = None
    last_qty: Optional[float] = None
    eps: float = 0.2   # exploration prob
    eps_decay: float = 0.98
    p_min: float = 1.0
    p_max: float = 100.0

    @staticmethod
    def create(N: int = 128, p_min: float = 1.0, p_max: float = 100.0) -> "State":
        return State(
            t=0,
            rb=RingBuffer.create(N),
            rls=RLS2.create(lam=1.0, delta=1e4),
            last_price=None,
            last_qty=None,
            eps=0.2,
            eps_decay=0.98,
            p_min=float(p_min),
            p_max=float(p_max),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "t": self.t,
            "rb": self.rb.to_dict(),
            "rls": self.rls.to_dict(),
            "last_price": self.last_price,
            "last_qty": self.last_qty,
            "eps": self.eps,
            "eps_decay": self.eps_decay,
            "p_min": self.p_min,
            "p_max": self.p_max,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "State":
        st = State(
            t=int(d["t"]),
            rb=RingBuffer.from_dict(d["rb"]),
            rls=RLS2.from_dict(d["rls"]),
            last_price=d["last_price"],
            last_qty=d["last_qty"],
            eps=float(d["eps"]),
            eps_decay=float(d["eps_decay"]),
            p_min=float(d["p_min"]),
            p_max=float(d["p_max"]),
        )
        return st

# ========== Price policy ==========
def _safe_clip(p: float, pmin: float, pmax: float) -> float:
    return float(max(pmin, min(p, pmax)))

def _profit_optimal_price(a: float, b: float, pmin: float, pmax: float) -> float:
    # Maximizes p*(a + b*p). If b >= 0, fallback to bound that yields higher profit.
    if b < 0:
        p_star = -a / (2.0 * b)
        return _safe_clip(p_star, pmin, pmax)
    # If slope nonnegative, profit increases with price. Check endpoints.
    left = pmin * (a + b * pmin)
    right = pmax * (a + b * pmax)
    return pmin if left >= right else pmax

def _cold_start_price(state: State) -> float:
    # Simple 3-step probe: mid, near min, near max
    mid = 0.5 * (state.p_min + state.p_max)
    if state.t == 0:
        return mid
    if state.t == 1:
        return _safe_clip(state.p_min + 0.1 * (state.p_max - state.p_min), state.p_min, state.p_max)
    if state.t == 2:
        return _safe_clip(state.p_max - 0.1 * (state.p_max - state.p_min), state.p_min, state.p_max)
    return mid

def _choose_price(state: State) -> float:
    a, b = state.rls.theta[0], state.rls.theta[1]
    p_star = _profit_optimal_price(float(a), float(b), state.p_min, state.p_max)
    # decaying epsilon exploration
    if np.random.random() < state.eps:
        width = 0.1 * (state.p_max - state.p_min)
        p_star = _safe_clip(p_star + np.random.uniform(-width, width), state.p_min, state.p_max)
    return float(p_star)

def p(information_dump: Optional[Dict[str, Any]] = None, **observation) -> Tuple[float, Dict[str, Any]]:
    """
    Pricing function called once per period.
    The DPC runner will pass all observation fields as keyword arguments.
    """
    # Restore or initialize state
    if information_dump is None:
        p_min = float(observation.get("min_price", 1.0))
        p_max = float(observation.get("max_price", 100.0))
        state = State.create(N=128, p_min=p_min, p_max=p_max)
    else:
        state = State.from_dict(information_dump)

    # Update bounds if the environment passes them each call
    state.p_min = float(observation.get("min_price", state.p_min))
    state.p_max = float(observation.get("max_price", state.p_max))

    # Ingest last outcome if available
    last_qty = (
        observation.get("last_quantity")
        or observation.get("sales")
        or observation.get("demand")
    )
    last_price = observation.get("last_price", state.last_price)

    if last_price is not None and last_qty is not None:
        try:
            q = float(last_qty)
            p_prev = float(last_price)
            if np.isfinite(q) and np.isfinite(p_prev):
                state.rb.push(p_prev, q)
                if q >= 0.0:
                    state.rls.update(p_prev, q)
                state.last_qty = q
                state.last_price = p_prev
        except Exception:
            pass  # swallow errors to keep valid responses

    # Choose price
    if state.t < 3 or (state.rb.count() < 5):
        price = _cold_start_price(state)
    else:
        price = _choose_price(state)

    price = _safe_clip(price, state.p_min, state.p_max)

    # Advance time and decay exploration
    state.t += 1
    state.eps = max(0.02, state.eps * state.eps_decay)

    return float(price), state.to_dict()