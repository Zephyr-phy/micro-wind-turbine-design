import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# ============================================================
# Column handling
# ============================================================

def normalise_column_name(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("_", "")
        .replace("-", "")
        .replace("/", "")
        .replace("(", "")
        .replace(")", "")
        .replace("[", "")
        .replace("]", "")
    )


def find_column(df: pd.DataFrame, possible_names):
    normalised_map = {normalise_column_name(col): col for col in df.columns}

    for name in possible_names:
        key = normalise_column_name(name)
        if key in normalised_map:
            return normalised_map[key]

    return None


def load_clean_sheet(df: pd.DataFrame):
    """
    Unit assumptions:
        resistance: ohm
        voltage: mV
        voltage std: mV
        current: A
        power: W
    """

    df = df.dropna(how="all").dropna(axis=1, how="all")

    resistance_col = find_column(
        df,
        [
            "resistance",
            "resistance ohm",
            "load resistance",
            "load resistance ohm",
            "resistor",
            "R",
        ],
    )

    voltage_col = find_column(
        df,
        [
            "voltage",
            "voltage mV",
            "output voltage",
            "V",
        ],
    )

    current_col = find_column(
        df,
        [
            "current",
            "current A",
            "output current",
            "I",
        ],
    )

    power_col = find_column(
        df,
        [
            "power",
            "power W",
            "output power",
            "P",
        ],
    )

    voltage_std_col = find_column(
        df,
        [
            "voltage std",
            "voltage std mV",
            "voltage_std",
            "voltage standard deviation",
            "std voltage",
            "voltage stdev",
        ],
    )

    if resistance_col is None or power_col is None:
        return None

    data = pd.DataFrame()
    data["resistance_ohm"] = pd.to_numeric(df[resistance_col], errors="coerce")
    data["power_W"] = pd.to_numeric(df[power_col], errors="coerce")

    if voltage_col is not None:
        data["voltage_mV"] = pd.to_numeric(df[voltage_col], errors="coerce")
        data["voltage_V"] = data["voltage_mV"] / 1000.0

    if voltage_std_col is not None:
        data["voltage_std_mV"] = pd.to_numeric(df[voltage_std_col], errors="coerce")
        data["voltage_std_V"] = data["voltage_std_mV"] / 1000.0

    if current_col is not None:
        data["current_A"] = pd.to_numeric(df[current_col], errors="coerce")

    data = data.dropna(subset=["resistance_ohm", "power_W"])
    data = data.sort_values("resistance_ohm")
    data = data.drop_duplicates(subset=["resistance_ohm"], keep="first")

    if len(data) < 4:
        return None

    return data


# ============================================================
# Physics model and uncertainty
# ============================================================

def theoretical_power_model(R, A, r):
    """
    Theoretical maximum-power-transfer model:

        P(R) = A R / (R + r)^2

    R: load resistance, in ohm
    r: effective internal resistance, in ohm
    A: scale factor

    The theoretical peak occurs at R = r.
    """
    return A * R / (R + r) ** 2


def calculate_power_error(data: pd.DataFrame):
    """
    Estimate power uncertainty from voltage standard deviation.

    Since:
        P = V^2 / R

    then:
        sigma_P = 2 P sigma_V / V

    voltage and voltage_std are both converted from mV to V.
    """

    required_cols = {"power_W", "voltage_V", "voltage_std_V"}

    if not required_cols.issubset(data.columns):
        return None

    P = data["power_W"].to_numpy(dtype=float)
    V = data["voltage_V"].to_numpy(dtype=float)
    V_std = data["voltage_std_V"].to_numpy(dtype=float)

    if not np.all(np.isfinite(P)):
        return None
    if not np.all(np.isfinite(V)):
        return None
    if not np.all(np.isfinite(V_std)):
        return None
    if np.any(V == 0):
        return None

    yerr = np.abs(2.0 * P * V_std / V)

    if not np.all(np.isfinite(yerr)):
        return None
    if np.any(yerr <= 0):
        return None

    return yerr


def calculate_r_squared(y, y_fit):
    y = np.asarray(y, dtype=float)
    y_fit = np.asarray(y_fit, dtype=float)

    ss_res = np.sum((y - y_fit) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    if ss_tot == 0:
        return np.nan

    return 1.0 - ss_res / ss_tot


def fit_theoretical_model(R, P, yerr=None, use_errors=False):
    """
    Fit:
        P(R) = A R / (R + r)^2

    By default, the fit is unweighted.
    Error bars are shown on the graph but not used as fitting weights unless
    use_errors=True.
    """

    measured_peak_index = np.argmax(P)
    R_measured_peak = float(R[measured_peak_index])
    P_measured_peak = float(P[measured_peak_index])

    # Initial guesses
    r_guess = R_measured_peak
    A_guess = 4.0 * r_guess * P_measured_peak

    # Bounds:
    # A > 0
    # r > 0
    # r is allowed to move beyond the measured range, but not absurdly far.
    lower_bounds = [0.0, 0.01]
    upper_bounds = [np.inf, 10.0 * float(np.max(R))]

    if use_errors and yerr is not None:
        popt, pcov = curve_fit(
            theoretical_power_model,
            R,
            P,
            p0=[A_guess, r_guess],
            sigma=yerr,
            absolute_sigma=True,
            bounds=(lower_bounds, upper_bounds),
            maxfev=50000,
        )
    else:
        popt, pcov = curve_fit(
            theoretical_power_model,
            R,
            P,
            p0=[A_guess, r_guess],
            bounds=(lower_bounds, upper_bounds),
            maxfev=50000,
        )

    A_fit, r_fit = popt

    # Parameter uncertainties
    try:
        A_err, r_err = np.sqrt(np.diag(pcov))
    except Exception:
        A_err, r_err = np.nan, np.nan

    R_peak = float(r_fit)
    P_peak = float(theoretical_power_model(R_peak, A_fit, r_fit))

    P_fit_at_data = theoretical_power_model(R, A_fit, r_fit)
    r_squared = calculate_r_squared(P, P_fit_at_data)

    return {
        "A": float(A_fit),
        "r": float(r_fit),
        "A_err": float(A_err),
        "r_err": float(r_err),
        "R_peak_ohm": R_peak,
        "P_peak_W": P_peak,
        "r_squared": float(r_squared),
        "pcov": pcov,
    }


def bootstrap_theoretical_peak(R, P, yerr, n_bootstrap=500, seed=42):
    """
    Estimate uncertainty in fitted peak using Monte Carlo resampling.

    This does not change the main fit; it only estimates how much the fitted
    peak might vary due to the measured voltage fluctuation.
    """

    if yerr is None:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)

    R_peaks = []
    P_peaks = []

    for _ in range(n_bootstrap):
        P_sample = rng.normal(P, yerr)

        # Avoid non-physical negative power samples
        P_sample = np.clip(P_sample, 1e-12, None)

        try:
            fit = fit_theoretical_model(
                R,
                P_sample,
                yerr=None,
                use_errors=False,
            )

            R_peaks.append(fit["R_peak_ohm"])
            P_peaks.append(fit["P_peak_W"])

        except Exception:
            continue

    if len(R_peaks) < 20:
        return np.nan, np.nan

    return (
        float(np.std(R_peaks, ddof=1)),
        float(np.std(P_peaks, ddof=1)),
    )


# ============================================================
# Plotting
# ============================================================

def plot_single_sheet(
    sheet_name,
    data,
    output_dir,
    use_errors_for_fit=False,
    n_bootstrap=500,
    seed=42,
):
    R = data["resistance_ohm"].to_numpy(dtype=float)
    P = data["power_W"].to_numpy(dtype=float)
    yerr = calculate_power_error(data)

    measured_peak_index = np.argmax(P)
    R_measured_peak = float(R[measured_peak_index])
    P_measured_peak = float(P[measured_peak_index])

    fit = fit_theoretical_model(
        R,
        P,
        yerr=yerr,
        use_errors=use_errors_for_fit,
    )

    R_peak = fit["R_peak_ohm"]
    P_peak = fit["P_peak_W"]

    R_peak_err, P_peak_err = bootstrap_theoretical_peak(
        R,
        P,
        yerr,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    R_smooth_min = 0.0
    R_smooth_max = max(float(np.max(R)), R_peak) * 1.15
    R_smooth = np.linspace(R_smooth_min, R_smooth_max, 1000)

    P_smooth = theoretical_power_model(
        R_smooth,
        fit["A"],
        fit["r"],
    )

    # ---------------- Plot ----------------

    fig, ax = plt.subplots(figsize=(8.8, 5.8), dpi=160)

    if yerr is not None:
        ax.errorbar(
            R,
            P,
            yerr=yerr,
            fmt="o",
            capsize=4,
            markersize=6,
            linewidth=1.2,
            label="Measured data with estimated power error bars",
        )
    else:
        ax.plot(
            R,
            P,
            "o",
            markersize=6,
            label="Measured data",
        )

    ax.plot(
        R_smooth,
        P_smooth,
        linewidth=2.3,
        label=r"Theoretical fit: $P(R)=AR/(R+r)^2$",
    )

    ax.scatter(
        [R_peak],
        [P_peak],
        s=90,
        zorder=5,
        label="Theoretical fitted peak",
    )

    ax.scatter(
        [R_measured_peak],
        [P_measured_peak],
        s=70,
        marker="s",
        zorder=5,
        label="Measured maximum",
    )

    y_range = float(np.max(P) - np.min(P))
    if y_range == 0:
        y_range = abs(float(np.max(P))) if np.max(P) != 0 else 1.0

    if np.isfinite(P_peak_err):
        peak_text = (
            f"Theoretical peak\n"
            f"R = {R_peak:.3g} Ω\n"
            f"P = {P_peak:.4g} ± {P_peak_err:.1g} W"
        )
    else:
        peak_text = (
            f"Theoretical peak\n"
            f"R = {R_peak:.3g} Ω\n"
            f"P = {P_peak:.4g} W"
        )

    # Keep annotation inside the plot more safely
    annotation_y = P_peak + 0.10 * y_range

    ax.annotate(
        peak_text,
        xy=(R_peak, P_peak),
        xytext=(R_peak, annotation_y),
        arrowprops=dict(arrowstyle="->", linewidth=1.2),
        fontsize=10,
        ha="center",
    )

    formula_box = (
        r"$P(R)=\frac{AR}{(R+r)^2}$" + "\n"
        f"A = {fit['A']:.4g} ± {fit['A_err']:.2g}\n"
        f"r = {fit['r']:.4g} ± {fit['r_err']:.2g} Ω\n"
        f"$R^2$ = {fit['r_squared']:.4f}\n"
        f"Measured max: R = {R_measured_peak:.3g} Ω, "
        f"P = {P_measured_peak:.4g} W"
    )

    ax.text(
        0.03,
        0.97,
        formula_box,
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=dict(boxstyle="round", alpha=0.15),
    )

    ax.set_title(f"Power–Resistance Curve: {sheet_name}", fontsize=14, pad=12)
    ax.set_xlabel("Load resistance / Ω", fontsize=12)
    ax.set_ylabel("Output power / W", fontsize=12)

    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True, fontsize=9, loc="best")

    fig.tight_layout()

    safe_sheet_name = "".join(
        c if c.isalnum() or c in "._-" else "_" for c in str(sheet_name)
    )

    weighting_suffix = "weighted" if use_errors_for_fit else "unweighted"

    output_path = (
        output_dir
        / f"{safe_sheet_name}_theoretical_fit_{weighting_suffix}.png"
    )

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    result = {
        "design": str(sheet_name),
        "fit_model": "P(R)=A R/(R+r)^2",
        "fit_weighting": weighting_suffix,
        "A": fit["A"],
        "A_uncertainty": fit["A_err"],
        "effective_internal_resistance_r_ohm": fit["r"],
        "effective_internal_resistance_r_uncertainty_ohm": fit["r_err"],
        "theoretical_R_peak_ohm": R_peak,
        "theoretical_R_peak_uncertainty_ohm": R_peak_err,
        "theoretical_P_peak_W": P_peak,
        "theoretical_P_peak_uncertainty_W": P_peak_err,
        "theoretical_P_peak_mW": P_peak * 1000.0,
        "theoretical_P_peak_uncertainty_mW": (
            P_peak_err * 1000.0 if np.isfinite(P_peak_err) else np.nan
        ),
        "measured_R_max_ohm": R_measured_peak,
        "measured_P_max_W": P_measured_peak,
        "measured_P_max_mW": P_measured_peak * 1000.0,
        "r_squared": fit["r_squared"],
        "n_points": len(data),
        "plot_file": str(output_path),
    }

    return result


def plot_summary_results(results_df: pd.DataFrame, output_dir: Path):
    if results_df.empty:
        return None

    results_sorted = results_df.sort_values(
        "theoretical_P_peak_W",
        ascending=False,
    ).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=160)

    x = np.arange(len(results_sorted))
    y = results_sorted["theoretical_P_peak_mW"].to_numpy(dtype=float)

    yerr = results_sorted["theoretical_P_peak_uncertainty_mW"].to_numpy(dtype=float)
    if not np.all(np.isfinite(yerr)):
        yerr = None

    if yerr is not None:
        ax.bar(x, y, yerr=yerr, capsize=4)
    else:
        ax.bar(x, y)

    best_design = results_sorted.loc[0, "design"]
    best_power = results_sorted.loc[0, "theoretical_P_peak_mW"]

    ax.set_title(
        "Theoretical Peak Power Comparison Across Blade Designs",
        fontsize=14,
        pad=12,
    )
    ax.set_xlabel("Blade design", fontsize=12)
    ax.set_ylabel("Theoretical fitted peak power / mW", fontsize=12)

    ax.set_xticks(x)
    ax.set_xticklabels(results_sorted["design"], rotation=45, ha="right")

    ax.grid(True, axis="y", alpha=0.3)

    ax.text(
        0.02,
        0.96,
        f"Best design: {best_design}\n"
        f"Peak power: {best_power:.3g} mW",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", alpha=0.15),
    )

    fig.tight_layout()

    output_path = output_dir / "summary_theoretical_peak_power_comparison.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return output_path


# ============================================================
# Workbook analysis
# ============================================================

def analyse_workbook(
    excel_path: Path,
    output_dir: Path,
    selected_sheet=None,
    use_errors_for_fit=False,
    n_bootstrap=500,
    seed=42,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    if selected_sheet is not None:
        sheets = {
            selected_sheet: pd.read_excel(excel_path, sheet_name=selected_sheet)
        }
    else:
        sheets = pd.read_excel(excel_path, sheet_name=None)

    results = []

    for sheet_name, df in sheets.items():
        print(f"\nAnalysing sheet: {sheet_name}")

        data = load_clean_sheet(df)

        if data is None:
            print(f"[Skipped] {sheet_name}: required columns not found or too few data points.")
            continue

        try:
            result = plot_single_sheet(
                sheet_name=sheet_name,
                data=data,
                output_dir=output_dir,
                use_errors_for_fit=use_errors_for_fit,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )

            results.append(result)

            print(
                f"[Done] {sheet_name}: "
                f"r = {result['effective_internal_resistance_r_ohm']:.4g} Ω, "
                f"P_peak = {result['theoretical_P_peak_mW']:.4g} mW, "
                f"measured max = {result['measured_P_max_mW']:.4g} mW, "
                f"R^2 = {result['r_squared']:.4f}"
            )

        except Exception as error:
            print(f"[Failed] {sheet_name}: {error}")

    results_df = pd.DataFrame(results)

    if not results_df.empty:
        results_df = results_df.sort_values("design").reset_index(drop=True)

        summary_csv = output_dir / "summary_theoretical_fit.csv"
        results_df.to_csv(summary_csv, index=False)

        print("\n[Done] Summary table saved to:")
        print(summary_csv)

        summary_plot = plot_summary_results(results_df, output_dir)

        if summary_plot is not None:
            print("\n[Done] Summary peak-power comparison plot saved to:")
            print(summary_plot)

        best_row = results_df.loc[results_df["theoretical_P_peak_W"].idxmax()]

        print("\n" + "=" * 70)
        print("Best blade design based on theoretical fitted peak power")
        print("=" * 70)
        print(f"Best design: {best_row['design']}")
        print(f"Theoretical fitted peak power: {best_row['theoretical_P_peak_mW']:.6g} mW")
        print(f"Theoretical peak resistance: {best_row['theoretical_R_peak_ohm']:.6g} Ω")
        print(f"Measured maximum power: {best_row['measured_P_max_mW']:.6g} mW")

        if np.isfinite(best_row["theoretical_P_peak_uncertainty_mW"]):
            print(
                f"Peak power uncertainty from bootstrap: "
                f"±{best_row['theoretical_P_peak_uncertainty_mW']:.3g} mW"
            )

        print("=" * 70)

    else:
        print("\nNo valid sheets were analysed.")

    return results_df


def main():
    parser = argparse.ArgumentParser(
        description="Fit power-resistance curves using the theoretical maximum-power-transfer model."
    )

    parser.add_argument(
        "excel_path",
        type=str,
        help="Path to the Excel workbook.",
    )

    parser.add_argument(
        "--sheet",
        type=str,
        default=None,
        help="Analyse only one sheet. If omitted, all sheets are analysed.",
    )

    parser.add_argument(
        "--use-errors-for-fit",
        action="store_true",
        help=(
            "Use estimated power error bars as fitting weights. "
            "By default, error bars are shown but the fit is unweighted."
        ),
    )

    parser.add_argument(
        "--bootstrap",
        type=int,
        default=500,
        help="Number of bootstrap samples for peak uncertainty. Default: 500.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for bootstrap uncertainty. Default: 42.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="theoretical_fit_output",
        help="Output folder. Default: theoretical_fit_output.",
    )

    args = parser.parse_args()

    excel_path = Path(args.excel_path)
    output_dir = Path(args.output)

    if not excel_path.exists():
        raise FileNotFoundError(f"Excel file not found: {excel_path}")

    print("=" * 70)
    print("Theoretical Power–Resistance Fit")
    print("=" * 70)
    print(f"Excel file: {excel_path}")
    print(f"Output folder: {output_dir}")
    print(r"Model: P(R) = A R / (R + r)^2")
    print(f"Use error bars as fitting weights: {args.use_errors_for_fit}")
    print(f"Bootstrap samples: {args.bootstrap}")
    print("Unit assumptions:")
    print("  resistance: ohm")
    print("  voltage: mV")
    print("  voltage std: mV")
    print("  current: A")
    print("  power: W")
    print("=" * 70)

    analyse_workbook(
        excel_path=excel_path,
        output_dir=output_dir,
        selected_sheet=args.sheet,
        use_errors_for_fit=args.use_errors_for_fit,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
    )

    print("\nAll analyses are finished.")


if __name__ == "__main__":
    main()