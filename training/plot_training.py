"""
Plot training loss curves from CSV log.
Generates publication-quality training visualization.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path("/workspace/medical-qa-llm")
LOG_FILE = PROJECT_DIR / "output" / "training_log.csv"
OUTPUT_DIR = PROJECT_DIR / "output"

# Read CSV
steps, losses, lrs, epochs = [], [], [], []
with open(LOG_FILE) as f:
    reader = csv.DictReader(f)
    for row in reader:
        steps.append(int(row["step"]))
        losses.append(float(row["loss"]))
        lrs.append(float(row["learning_rate"]))
        epochs.append(float(row["epoch"]))

steps = np.array(steps)
losses = np.array(losses)
lrs = np.array(lrs)
epochs = np.array(epochs)

# Smoothed loss (exponential moving average)
def ema(data, alpha=0.05):
    smoothed = np.zeros_like(data)
    smoothed[0] = data[0]
    for i in range(1, len(data)):
        smoothed[i] = alpha * data[i] + (1 - alpha) * smoothed[i - 1]
    return smoothed

losses_smooth = ema(losses)

# --- Figure 1: Training Loss ---
fig, ax1 = plt.subplots(figsize=(12, 6))

ax1.plot(steps, losses, alpha=0.3, color="#2196F3", linewidth=0.8, label="Raw Loss")
ax1.plot(steps, losses_smooth, color="#1565C0", linewidth=2, label="Smoothed Loss (EMA)")

# Epoch boundaries
total_steps = steps[-1]
steps_per_epoch = total_steps / 3
for ep in range(1, 3):
    ax1.axvline(x=ep * steps_per_epoch, color="gray", linestyle="--", alpha=0.5, linewidth=1)
    ax1.text(ep * steps_per_epoch + 30, ax1.get_ylim()[0] + 0.05,
             f"Epoch {ep+1}", fontsize=9, color="gray")

ax1.set_xlabel("Training Step", fontsize=12)
ax1.set_ylabel("Training Loss", fontsize=12)
ax1.set_title("Medical QA LLM — QLoRA Training Loss (Llama 3.1 8B)", fontsize=14, fontweight="bold")
ax1.legend(loc="upper right", fontsize=10)
ax1.grid(True, alpha=0.3)

# Learning rate on secondary axis
ax2 = ax1.twinx()
ax2.plot(steps, lrs, color="#FF9800", linewidth=1, alpha=0.6, label="Learning Rate")
ax2.set_ylabel("Learning Rate", fontsize=12, color="#FF9800")
ax2.tick_params(axis="y", labelcolor="#FF9800")
ax2.legend(loc="center right", fontsize=10)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_loss.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTPUT_DIR / 'training_loss.png'}")

# --- Figure 2: Loss by Epoch ---
fig2, ax = plt.subplots(figsize=(10, 5))

epoch1 = losses[epochs < 1.0]
epoch2 = losses[(epochs >= 1.0) & (epochs < 2.0)]
epoch3 = losses[epochs >= 2.0]

positions = [1, 2, 3]
bp = ax.boxplot([epoch1, epoch2, epoch3], positions=positions, widths=0.6,
                patch_artist=True, showfliers=False)
colors = ["#BBDEFB", "#90CAF9", "#64B5F6"]
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)

ax.set_xticklabels(["Epoch 1", "Epoch 2", "Epoch 3"], fontsize=12)
ax.set_ylabel("Training Loss", fontsize=12)
ax.set_title("Loss Distribution by Epoch", fontsize=14, fontweight="bold")
ax.grid(True, alpha=0.3, axis="y")

# Add mean annotations
for i, data in enumerate([epoch1, epoch2, epoch3]):
    ax.text(i + 1, np.median(data) + 0.02, f"med: {np.median(data):.3f}",
            ha="center", fontsize=9, fontweight="bold")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "loss_by_epoch.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTPUT_DIR / 'loss_by_epoch.png'}")

# --- Print Summary ---
print(f"\n{'='*50}")
print(f"Training Summary")
print(f"{'='*50}")
print(f"Total steps:       {steps[-1]}")
print(f"Total log entries: {len(steps)}")
print(f"Initial loss:      {losses[0]:.4f}")
print(f"Final loss:        {losses[-1]:.4f}")
print(f"Best loss:         {losses.min():.4f} (step {steps[losses.argmin()]})")
print(f"Loss reduction:    {(1 - losses[-1]/losses[0])*100:.1f}%")
print(f"Epoch 1 avg loss:  {epoch1.mean():.4f}")
print(f"Epoch 2 avg loss:  {epoch2.mean():.4f}")
print(f"Epoch 3 avg loss:  {epoch3.mean():.4f}")
print(f"{'='*50}")
