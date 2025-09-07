import numpy as np
import matplotlib.pyplot as plt
from duopoly import p

def run_sim(T=100, a=60.0, b=-0.6, p_min=5.0, p_max=100.0, noise=1.0):
    info = None
    obs = {"min_price": p_min, "max_price": p_max}
    rng = np.random.default_rng(0)
    history = []
    for t in range(T):
        price, info = p(information_dump=info, **obs)
        q = max(0.0, a + b * price + rng.normal(0.0, noise))
        profit = price * q
        history.append((t, price, q, profit))
        obs = {
            "min_price": p_min,
            "max_price": p_max,
            "last_price": price,
            "last_quantity": q,
        }
    return history

if __name__ == "__main__":
    hist = run_sim()

    # unpack history
    t = [row[0] for row in hist]
    prices = [row[1] for row in hist]
    quantities = [row[2] for row in hist]
    profits = [row[3] for row in hist]

    # Plot prices
    plt.figure(figsize=(10, 4))
    plt.plot(t, prices, label="Price", color="tab:blue")
    plt.xlabel("Period")
    plt.ylabel("Price")
    plt.title("Simulated Prices over Time")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot demand
    plt.figure(figsize=(10, 4))
    plt.plot(t, quantities, label="Quantity Sold", color="tab:green")
    plt.xlabel("Period")
    plt.ylabel("Quantity")
    plt.title("Simulated Demand over Time")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot profit
    plt.figure(figsize=(10, 4))
    plt.plot(t, profits, label="Profit", color="tab:orange")
    plt.xlabel("Period")
    plt.ylabel("Profit")
    plt.title("Simulated Profit over Time")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Price vs Quantity vs Profit scatter
    plt.figure(figsize=(10, 5))
    sc = plt.scatter(prices, quantities, c=profits, cmap="viridis", s=50)
    plt.colorbar(sc, label="Profit")
    plt.xlabel("Price")
    plt.ylabel("Quantity")
    plt.title("Price vs Quantity colored by Profit")
    plt.grid(True)
    plt.show()
