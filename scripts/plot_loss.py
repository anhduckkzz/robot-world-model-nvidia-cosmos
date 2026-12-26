"""Plot results/loss_log.csv with a one-epoch moving average."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent.parent
with open(root / "results" / "loss_log.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
steps = [int(r["step"]) for r in rows]
losses = [float(r["loss"]) for r in rows]
window = 60
smooth = [sum(losses[max(0, i - window + 1) : i + 1]) / min(i + 1, window) for i in range(len(losses))]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(steps, losses, alpha=0.25, linewidth=0.8, label="per step")
ax.plot(steps, smooth, linewidth=2, label="moving average (1 epoch)")
ax.set_xlabel("training step")
ax.set_ylabel("rectified flow MSE")
ax.set_title("LoRA training loss")
ax.legend()
fig.tight_layout()
fig.savefig(root / "assets" / "loss_curve.png", dpi=150)
