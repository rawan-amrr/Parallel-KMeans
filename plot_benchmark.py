import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/benchmarks.csv")

required = ["DatasetSize", "K", "Threads", "Speedup"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df[df["Threads"] > 0].copy()
df["Speedup"] = pd.to_numeric(df["Speedup"], errors="coerce")
df = df.dropna(subset=["Speedup"])

summary = df.groupby(["DatasetSize", "Threads"])["Speedup"].mean().reset_index()

plt.figure(figsize=(10, 6))
for size in sorted(summary["DatasetSize"].unique()):
    data = summary[summary["DatasetSize"] == size]
    plt.plot(data["Threads"], data["Speedup"], marker="o", label=f"{size:,} points")

plt.axhline(1, linestyle="--", label="Sequential baseline")
plt.xlabel("Number of Threads")
plt.ylabel("Speedup")
plt.title("Sequential vs Parallel K-Means Performance")
plt.xticks(sorted(summary["Threads"].unique()))
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

output = "results/charts/performance_comparison.png"
plt.savefig(output, dpi=300, bbox_inches="tight")
plt.show()
print("Saved:", output)
