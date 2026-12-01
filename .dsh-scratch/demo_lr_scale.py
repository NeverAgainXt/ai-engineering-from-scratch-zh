import random

random.seed(0)
n = 100
X = [random.uniform(500, 3000) for _ in range(n)]
y = [50 * x + 50000 + random.gauss(0, 20000) for x in X]
print(f"X range: {min(X):.0f} .. {max(X):.0f}   y range: {min(y):.0f} .. {max(y):.0f}")


def run(X, y, lr, epochs=6):
    w = b = 0.0
    rows = []
    for ep in range(epochs):
        m = len(y)
        pred = [w * x + b for x in X]
        e = [p - t for p, t in zip(pred, y)]
        dw = (2 / m) * sum(ei * xi for ei, xi in zip(e, X))
        db = (2 / m) * sum(e)
        if ep == 0:
            rows.append(("grad@start", dw))
        w -= lr * dw
        b -= lr * db
        cost = sum((p - t) ** 2 for p, t in zip(pred, y)) / m
        rows.append((ep, cost, w, b))
    return rows


print("\n--- raw features (areas in m^2), lr=0.005 ---")
for r in run(X, y, 0.005):
    if r[0] == "grad@start":
        print(f"  dJ/dw at w=0: {r[1]:.3e}")
    else:
        c, w, b = r[1], r[2], r[3]
        flag = "  <-- exploded" if (c != c or abs(c) > 1e300) else ""
        print(f"  epoch {r[0]}: cost={c:.6e}  w={w:.4e}{flag}")

mu = sum(X) / len(X)
sd = (sum((x - mu) ** 2 for x in X) / len(X)) ** 0.5
Xs = [(x - mu) / sd for x in X]
print(f"\n--- standardized features (mu={mu:.0f}, sd={sd:.0f}), lr=0.005 ---")
for r in run(Xs, y, 0.005, epochs=6):
    if r[0] == "grad@start":
        print(f"  dJ/dw at w=0: {r[1]:.3e}")
    else:
        print(f"  epoch {r[0]}: cost={r[1]:.6e}  w={r[2]:.2f}  b={r[3]:.1f}")
