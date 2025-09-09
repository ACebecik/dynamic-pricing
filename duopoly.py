from dataclasses import dataclass
import numpy as np
from typing import Any, Dict, Optional, Tuple

# ================= Ring Buffer =================
@dataclass
class RingBuffer:
    size: int
    prices: np.ndarray
    qty: np.ndarray
    idx: int = 0
    filled: bool = False

    @staticmethod
    def create(size: int) -> "RingBuffer":
        return RingBuffer(
            size=size,
            prices=np.zeros(size, dtype=np.float64),
            qty=np.zeros(size, dtype=np.float64)
        )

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
            "filled": self.filled
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "RingBuffer":
        return RingBuffer(
            size=int(d["size"]),
            prices=np.array(d["prices"], dtype=np.float64),
            qty=np.array(d["qty"], dtype=np.float64),
            idx=int(d["idx"]),
            filled=bool(d["filled"])
        )

    def count(self) -> int:
        return self.size if self.filled else self.idx

# ================= Recursive Least Squares =================
@dataclass
class RLS2:
    theta: np.ndarray  # [intercept, own_price, competitor_price]
    P: np.ndarray
    lam: float = 0.995
    delta: float = 1e6

    @staticmethod
    def create(lam: float = 0.995, delta: float = 1e6) -> "RLS2":
        theta = np.zeros(3, dtype=np.float64)
        P = np.eye(3, dtype=np.float64) * delta
        return RLS2(theta=theta, P=P, lam=lam, delta=delta)

    def update(self, p: float, q: float, comp_p: float) -> None:
        x = np.array([1.0, float(p), float(comp_p)], dtype=np.float64)
        Px = self.P.dot(x)
        denom = self.lam + x.T.dot(Px) + 1e-8  # avoid zero division
        K = Px / denom
        e = float(q) - self.theta.dot(x)
        self.theta = self.theta + K * e
        self.P = (self.P - np.outer(K, Px)) / self.lam

    def predict_q(self, p: float, comp_p: float) -> float:
        return float(self.theta[0] + self.theta[1]*p + self.theta[2]*comp_p)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "theta": self.theta.tolist(),
            "P": self.P.tolist(),
            "lam": self.lam,
            "delta": self.delta
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "RLS2":
        return RLS2(
            theta=np.array(d["theta"], dtype=np.float64),
            P=np.array(d["P"], dtype=np.float64),
            lam=float(d["lam"]),
            delta=float(d["delta"])
        )

# ================= State Container =================
@dataclass
class State:
    t: int
    rb: RingBuffer
    rls: RLS2
    last_price: Optional[float] = None
    last_qty: Optional[float] = None
    last_comp_price: Optional[float] = None
    eps: float = 0.3
    eps_decay: float = 0.995
    p_min: float = 1.0
    p_max: float = 100.0

    @staticmethod
    def create(N: int = 100, p_min: float = 1.0, p_max: float = 100.0) -> "State":
        return State(
            t=0,
            rb=RingBuffer.create(N),
            rls=RLS2.create(),
            last_price=None,
            last_qty=None,
            last_comp_price=None,
            eps=0.3,
            eps_decay=0.995,
            p_min=float(p_min),
            p_max=float(p_max)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "t": self.t,
            "rb": self.rb.to_dict(),
            "rls": self.rls.to_dict(),
            "last_price": self.last_price,
            "last_qty": self.last_qty,
            "last_comp_price": self.last_comp_price,
            "eps": self.eps,
            "eps_decay": self.eps_decay,
            "p_min": self.p_min,
            "p_max": self.p_max
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "State":
        return State(
            t=int(d["t"]),
            rb=RingBuffer.from_dict(d["rb"]),
            rls=RLS2.from_dict(d["rls"]),
            last_price=d.get("last_price"),
            last_qty=d.get("last_qty"),
            last_comp_price=d.get("last_comp_price"),
            eps=float(d["eps"]),
            eps_decay=float(d["eps_decay"]),
            p_min=float(d["p_min"]),
            p_max=float(d["p_max"])
        )

# ================= Helpers =================
def _safe_clip(p: float, pmin: float, pmax: float) -> float:
    return float(max(pmin, min(p, pmax)))

def _profit_optimal_price(a: float, b: float, c: float, comp_p: float, pmin: float, pmax: float) -> float:
    # simple profit maximization ignoring inventory
    if b + c == 0:
        return 0.5 * (pmin + pmax)
    p_star = -a / (2*(b))  # approximate ignoring competitor for simplicity
    return _safe_clip(p_star, pmin, pmax)

def _cold_start_price(state: State) -> float:
    width = 0.3 * (state.p_max - state.p_min)
    mid = 0.5 * (state.p_min + state.p_max)
    if state.t == 0:
        return _safe_clip(mid + np.random.uniform(-width, width), state.p_min, state.p_max)
    if state.t == 1:
        return _safe_clip(state.p_min + 0.2*(state.p_max - state.p_min) + np.random.uniform(-width, width), state.p_min, state.p_max)
    if state.t == 2:
        return _safe_clip(state.p_max - 0.2*(state.p_max - state.p_min) + np.random.uniform(-width, width), state.p_min, state.p_max)
    return _choose_price(state)

def _choose_price(state: State) -> float:
    a, b, c = state.rls.theta
    comp_p = state.last_comp_price if state.last_comp_price is not None else 0.5*(state.p_min + state.p_max)
    p_star = _profit_optimal_price(a, b, c, comp_p, state.p_min, state.p_max)
    width = state.eps * (state.p_max - state.p_min)
    return _safe_clip(p_star + np.random.uniform(-width, width), state.p_min, state.p_max)

# ================= Main Pricing Function =================
def p(information_dump: Optional[Dict[str, Any]] = None, **observation) -> Tuple[float, Dict[str, Any]]:
    if information_dump is None:
        p_min = float(observation.get("min_price", 1.0))
        p_max = float(observation.get("max_price", 100.0))
        state = State.create(p_min=p_min, p_max=p_max)
    else:
        state = State.from_dict(information_dump)

    # Update bounds
    state.p_min = float(observation.get("min_price", state.p_min))
    state.p_max = float(observation.get("max_price", state.p_max))

    last_price = observation.get("last_price", state.last_price)
    last_qty = observation.get("last_quantity") or observation.get("sales") or observation.get("demand")
    comp_price = observation.get("competitor_price", state.last_comp_price)

    if last_price is not None and last_qty is not None and comp_price is not None:
        try:
            q = float(last_qty)
            p_prev = float(last_price)
            c_prev = float(comp_price)
            if np.isfinite(q) and np.isfinite(p_prev) and np.isfinite(c_prev):
                state.rb.push(p_prev, q)
                if q >= 0.0:
                    state.rls.update(p_prev, q, c_prev)
                state.last_qty = q
                state.last_price = p_prev
                state.last_comp_price = c_prev
        except Exception:
            pass

    # Choose price
    if state.t < 3 or state.rb.count() < 5:
        price = _cold_start_price(state)
    else:
        price = _choose_price(state)

    price = _safe_clip(price, state.p_min, state.p_max)
    state.t += 1
    state.eps = max(0.02, state.eps * state.eps_decay)

    return float(price), state.to_dict()
