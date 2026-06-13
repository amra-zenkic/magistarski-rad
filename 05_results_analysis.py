import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/baseline_results.csv")

plt.figure(figsize=(10, 6))

colors = {
    "scale_hyperprior": "#2E74B5",
    "minnen2018": "#E85D04",
    "jpeg": "#6B6B6B"
}
labels = {
    "scale_hyperprior": "Scale Hyperprior (Ballé 2018)",
    "minnen2018": "Minnen2018 (Joint Autoregressive)",
    "jpeg": "JPEG (baseline)"
}

for koder in ["jpeg", "scale_hyperprior", "minnen2018"]:
    subset = df[df["koder"] == koder].sort_values("bpp")
    plt.plot(subset["bpp"], subset["psnr"],
             marker='o', label=labels[koder],
             color=colors[koder], linewidth=2, markersize=6)

plt.xlabel("Bits per Pixel (BPP)", fontsize=13)
plt.ylabel("PSNR (dB)", fontsize=13)
plt.title("Rate-Distortion performanse — Kodak dataset\n(bez DNA grešaka)", fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/rate_distortion_baseline.png", dpi=300)
print("Graf snimljen: results/rate_distortion_baseline.png")