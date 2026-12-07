"""Figure 7: training-data ratio vs. mAP50 / mAP50-95 (values of Table 13, seed 42)."""

import matplotlib.pyplot as plt

RESULTS = {  # ratio: (mAP50, mAP50-95)
    "Baseline":  {25: (0.258, 0.131), 50: (0.315, 0.159), 75: (0.329, 0.163), 100: (0.342, 0.161)},
    "Optimized": {25: (0.283, 0.138), 50: (0.311, 0.148), 75: (0.320, 0.157), 100: (0.364, 0.178)},
    "CBAM":      {25: (0.253, 0.130), 50: (0.312, 0.159), 75: (0.318, 0.164), 100: (0.354, 0.176)},
    "SimAM":     {25: (0.251, 0.132), 50: (0.305, 0.153), 75: (0.340, 0.167), 100: (0.346, 0.176)},
}
MARKERS = {"Baseline": "o", "Optimized": "s", "CBAM": "^", "SimAM": "D"}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for model, values in RESULTS.items():
    x = sorted(values)
    for k, ax in enumerate(axes):
        ax.plot(x, [values[r][k] for r in x], marker=MARKERS[model], label=model)
for ax, metric in zip(axes, ["mAP50", "mAP50-95"]):
    ax.set(xticks=[25, 50, 75, 100], xlabel="Training data ratio (%)", ylabel=metric,
           title=f"Training data ratio vs {metric}")
    ax.grid(alpha=0.3)
    ax.legend()
plt.tight_layout()
plt.savefig("docs/data_ratio.png", dpi=200)
print("saved docs/data_ratio.png")
