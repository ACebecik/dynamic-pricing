import numpy as np
from duopoly import p

def run_sim(T=50, a=60.0, b=-0.6, p_min=5.0, p_max=100.0, noise=1.0):
    info = None
    obs = {"min_price": p_min, "max_price": p_max}
    rng = np.random.default_rng(0)
    history = []
    for t in range(T):
        price, info = p(information_dump=info, **obs)
        q = max(0.0, a + b * price + rng.normal(0.0, noise))
        history.append((t, price, q))
        obs = {
            "min_price": p_min,
            "max_price": p_max,
            "last_price": price,
            "last_quantity": q,
        }
    return history

if __name__ == "__main__":
    hist = run_sim()
    print(f"Simulated {len(hist)} periods. First 10 rows:")
    for row in hist[:10]:
        print(row)
