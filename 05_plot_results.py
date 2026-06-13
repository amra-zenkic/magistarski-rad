import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import os

os.makedirs("results/figures", exist_ok=True)

# ── Učitaj podatke ─────────────────────────────────────────
baseline = pd.read_csv("results/baseline_results.csv")
errors   = pd.read_csv("results/error_simulation.csv")

colors = {
    "scale_hyperprior": "#2E74B5",
    "minnen2018":       "#E85D04",
    "jpeg":             "#888888"
}
labels = {
    "scale_hyperprior": "Scale Hyperprior (Ballé 2018)",
    "minnen2018":       "Minnen2018 (Joint Autoregressive)",
    "jpeg":             "JPEG (baseline)"
}

fig = plt.figure(figsize=(14, 6))
gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

# ══════════════════════════════════════════════════
# GRAF 1 — Rate-Distortion (BPP vs PSNR)
# ══════════════════════════════════════════════════
ax1 = fig.add_subplot(gs[0])

for koder in ["jpeg", "scale_hyperprior", "minnen2018"]:
    d = baseline[baseline["koder"] == koder].sort_values("bpp")
    ax1.plot(d["bpp"], d["psnr"],
             marker='o', markersize=6, linewidth=2,
             color=colors[koder], label=labels[koder])

ax1.set_xlabel("Bits per Pixel (BPP)", fontsize=12)
ax1.set_ylabel("PSNR (dB)", fontsize=12)
ax1.set_title("Rate-Distortion performanse\n(bez DNA grešaka, Kodak dataset)", fontsize=12)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(left=0)

# Annotacija: prednost AI vs JPEG na 32 dB
ax1.annotate("AI koderi trebaju\n~2× manje bitova\nza isti PSNR",
             xy=(0.43, 33.2), xytext=(0.9, 29.5),
             arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
             fontsize=9, color="#333333",
             bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="gray", lw=0.8))

# ══════════════════════════════════════════════════
# GRAF 2 — Pouzdanost vs stopa supstitucija
# ══════════════════════════════════════════════════
ax2 = fig.add_subplot(gs[1])

# Rekonstrukcija uspješna = psnr_err > 0
errors["success_rate"] = errors["psnr_err"].apply(lambda x: 1.0 if x > 5 else 0.0)
errors["sub_pct"] = errors["sub_rate"] * 100

ax2.plot(errors["sub_pct"], errors["success_rate"] * 100,
         marker='s', markersize=8, linewidth=2.5,
         color="#E85D04", label="Minnen2018 + DNA Fountain (3x)")

# Prag raspada
threshold_x = errors[errors["success_rate"] < 1.0]["sub_pct"].min()
ax2.axvline(x=threshold_x, color="#CC0000", linestyle="--", linewidth=1.5, alpha=0.8)
ax2.text(threshold_x + 0.02, 55,
         f"Prag raspada\n≈{threshold_x:.2f}%",
         color="#CC0000", fontsize=9,
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CC0000", lw=0.8))

# PSNR kriva (desna os)
ax2_r = ax2.twinx()
valid = errors[errors["psnr_err"] > 0]
ax2_r.plot(valid["sub_pct"], valid["psnr_err"],
           marker='o', markersize=6, linewidth=1.5,
           color="#2E74B5", linestyle=":", label="PSNR (lijeva os)")
ax2_r.set_ylabel("PSNR (dB)", fontsize=11, color="#2E74B5")
ax2_r.tick_params(axis='y', labelcolor="#2E74B5")
ax2_r.set_ylim(0, 40)

ax2.set_xlabel("Stopa supstitucija (%)", fontsize=12)
ax2.set_ylabel("Stopa uspješne rekonstrukcije (%)", fontsize=12)
ax2.set_title("Otpornost na DNA greške\n(Minnen2018, quality=3, 3× redundancija)", fontsize=12)
ax2.set_ylim(-5, 110)
ax2.set_xlim(left=-0.05)
ax2.grid(True, alpha=0.3)

# Kombinovana legenda
lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_r.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="center right")

# ── Spremi ─────────────────────────────────────────────────
plt.suptitle("Evaluacija AI kompresije za DNA skladišta podataka",
             fontsize=14, fontweight="bold", y=1.01)
plt.savefig("results/figures/main_results.png", dpi=300, bbox_inches="tight")
plt.close()
print("Grafovi snimljeni: results/figures/main_results.png")