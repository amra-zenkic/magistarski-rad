from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_PATH = RESULTS_DIR / "baseline_results.csv"
ERROR_SUMMARY_PATH = RESULTS_DIR / "error_simulation_summary.csv"

COLORS = {
    "scale_hyperprior": "#2E74B5",
    "minnen2018": "#E85D04",
    "jpeg": "#888888",
}
LABELS = {
    "scale_hyperprior": "Scale Hyperprior (Ballé 2018)",
    "minnen2018": "Minnen2018 (Joint Autoregressive)",
    "jpeg": "JPEG (baseline)",
}


def wilson_interval(successes: pd.Series, trials: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return the 95% Wilson confidence interval for binomial proportions."""
    z = 1.959963984540054
    n = trials.to_numpy(dtype=float)
    p = successes.to_numpy(dtype=float) / n
    denominator = 1.0 + (z * z / n)
    center = (p + z * z / (2.0 * n)) / denominator
    margin = (
        z
        * np.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n)))
        / denominator
    )
    return np.clip(center - margin, 0.0, 1.0), np.clip(center + margin, 0.0, 1.0)


def load_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = pd.read_csv(BASELINE_PATH)
    error_summary = pd.read_csv(ERROR_SUMMARY_PATH)

    baseline_columns = {"koder", "bpp", "psnr"}
    error_columns = {
        "scenario", "redundancy", "sub_rate", "successes", "n_trials", "success_rate"
    }
    if missing := baseline_columns - set(baseline.columns):
        raise ValueError(f"{BASELINE_PATH} nema potrebne kolone: {sorted(missing)}")
    if missing := error_columns - set(error_summary.columns):
        raise ValueError(f"{ERROR_SUMMARY_PATH} nema potrebne kolone: {sorted(missing)}")

    substitution_results = error_summary[
        error_summary["scenario"] == "substitution_only"
    ].copy()
    if substitution_results.empty:
        raise ValueError("Nema substitution_only rezultata za crtanje.")

    substitution_results["sub_pct"] = substitution_results["sub_rate"] * 100.0
    return baseline, substitution_results


def main() -> None:
    baseline, errors = load_results()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)

    # Rate-distortion: values come directly from the compression experiment.
    for codec in ["jpeg", "scale_hyperprior", "minnen2018"]:
        data = baseline[baseline["koder"] == codec].sort_values("bpp")
        if data.empty:
            continue
        ax1.plot(
            data["bpp"], data["psnr"], marker="o", markersize=6,
            linewidth=2, color=COLORS[codec], label=LABELS[codec],
        )

    ax1.set_xlabel("Bits per Pixel (BPP)", fontsize=12)
    ax1.set_ylabel("PSNR (dB)", fontsize=12)
    ax1.set_title("Rate-Distortion performanse\n(bez DNA grešaka, Kodak dataset)")
    ax1.set_xlim(left=0)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)

    # DNA reliability: preserve the measured Monte Carlo success proportions.
    color_map = plt.get_cmap("viridis")
    redundancies = sorted(errors["redundancy"].unique())
    for index, redundancy in enumerate(redundancies):
        data = errors[errors["redundancy"] == redundancy].sort_values("sub_pct")
        lower, upper = wilson_interval(data["successes"], data["n_trials"])
        success_pct = data["success_rate"].to_numpy(dtype=float) * 100.0
        x = data["sub_pct"].to_numpy(dtype=float)
        color = color_map(index / max(len(redundancies) - 1, 1))

        ax2.plot(
            x, success_pct, marker="s", markersize=6, linewidth=2,
            color=color, label=f"Redundancija {redundancy:g}×",
        )
        ax2.fill_between(x, lower * 100.0, upper * 100.0, color=color, alpha=0.15)

    ax2.set_xlabel("Stopa supstitucija po bazi (%)", fontsize=12)
    ax2.set_ylabel("Stopa uspješne end-to-end rekonstrukcije (%)", fontsize=11)
    ax2.set_title("Otpornost na DNA supstitucije\n(Minnen2018, quality=3; 95% Wilson interval)")
    ax2.set_ylim(-2, 102)
    ax2.set_xlim(left=-0.01)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9, loc="best")

    fig.suptitle(
        "Evaluacija AI kompresije za DNA skladištenje podataka",
        fontsize=14, fontweight="bold",
    )
    output_path = FIGURES_DIR / "main_results.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafovi snimljeni: {output_path}")


if __name__ == "__main__":
    main()
