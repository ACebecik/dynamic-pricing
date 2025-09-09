import numpy as np
import matplotlib.pyplot as plt
from duopoly import p

def run_sim(T=100, a=60.0, b=-0.6, p_min=5.0, p_max=100.0, noise=1.0):
    info = None
    obs = {"min_price": p_min, "max_price": p_max, "competitor_price": 50.0}
    rng = np.random.default_rng(0)
    history = []

    for t in range(T):
        price, info = p(information_dump=info, **obs)
        comp_price = 50 + 5*np.sin(t/5)  # simple competitor price pattern
        q = max(0.0, a + b*price + 0.0*comp_price + rng.normal(0.0, noise))
        profit = price * q
        history.append((t, price, comp_price, q, profit))
        obs = {
            "min_price": p_min,
            "max_price": p_max,
            "last_price": price,
            "last_quantity": q,
            "competitor_price": comp_price
        }

    return history

if __name__ == "__main__":
    hist = run_sim()

    t = [row[0] for row in hist]
    prices = [row[1] for row in hist]
    comp_prices = [row[2] for row in hist]
    quantities = [row[3] for row in hist]
    profits = [row[4] for row in hist]

    # Plot prices
    plt.figure(figsize=(10, 4))
    plt.plot(t, prices, label="Own Price")
    plt.plot(t, comp_prices, label="Competitor Price", linestyle="--")
    plt.xlabel("Period")
    plt.ylabel("Price")
    plt.title("Simulated Prices over Time")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot quantities
    plt.figure(figsize=(10, 4))
    plt.plot(t, quantities, label="Quantity Sold")
    plt.xlabel("Period")
    plt.ylabel("Quantity")
    plt.title("Simulated Demand over Time")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot profits
    plt.figure(figsize=(10, 4))
    plt.plot(t, profits, label="Profit")
    plt.xlabel("Period")
    plt.ylabel("Profit")
    plt.title("Simulated Profit over Time")
    plt.legend()
    plt.grid(True)
    plt.show()
