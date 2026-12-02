import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar, curve_fit


# ============================================================
# Column handling
# ============================================================

def normalise_column_name(name: str) -> str:
    """
    Standardise column names so that the code can recognise slightly different
    forms such as 'voltage std', 'Voltage_std', 'Voltage Std (mV)', etc.
    """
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
    """
    Find a dataframe column using several possible names.
    Returns the real column name if found.
    """
    normalised_map = {normalise_column_name(col): col for col in df.columns}

    for name in possible_names:
        key = normalise_column_name(name)
        if key in normalised_map:
            return normalised_map[key]

    return None


def load_clean_sheet(df: pd.DataFrame):
    """
    Load one Excel sheet and return a clean dataframe with standard column names.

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
            "resistance omega",
            "resistor",
            "load resistance",
            "load resistance ohm",
            "R",
        ],
    )

    voltage_col = find_column(
        df,
        [
            "voltage",
            "voltage mV",
            "voltage millivolt",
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
# Error propagation
# ============================================================

def calculate_power_error(data: pd.DataFrame):
    """
    Estimate power uncertainty from voltage standard deviation.

    Since:
        P = V^2 / R

    The propagated uncertainty is:
        sigma_P = 2 P sigma_V / V

    voltage and voltage_std are both converted from mV to V before calculation.
    Numerically, the ratio sigma_V / V is the same whether using mV or V.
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


# ============================================================
# Fitting / interpolation models
# ============================================================

def physical_model(R, A, r):
    """
    Maximum-power-transfer model:

        P(R) = A R / (R + r)^2

    The peak occurs at R = r.
    """
    return A * R / (R + r) ** 2


def fit_physical_model(R, P, yerr=None):
    """
    Fit the physical maximum-power-transfer model.
    """

    measured_peak_index = np.argmax(P)
    R_guess = R[measured_peak_index]
    P_guess = P[measured_peak_index]

    r_guess = R_guess
    A_guess = 4.0 * r_guess * P_guess

    lower_bounds = [0.0, 0.01]
    upper_bounds = [np.inf, 10.0 * np.max(R)]

    if yerr is not None:
        popt, pcov = curve_fit(
            physical_model,
            R,
            P,
            p0=[A_guess, r_guess],
            sigma=yerr,
            absolute_sigma=True,
            bounds=(lower_bounds, upper_bounds),
            maxfev=20000,
        )
    else:
        popt, pcov = curve_fit(
            physical_model,
            R,
            P,
            p0=[A_guess, r_guess],
            bounds=(lower_bounds, upper_bounds),
            maxfev=20000,
        )

    A_fit, r_fit = popt

    R_peak = r_fit
    P_peak = physical_model(R_peak, A_fit, r_fit)

    return {
        "model_object": popt,
        "covariance": pcov,
        "R_peak": R_peak,
        "P_peak": P_peak,
        "label": r"Physical fit: $P(R)=AR/(R+r)^2$",
        "formula": f"P(R)=AR/(R+r)^2, A={A_fit:.4g}, r={r_fit:.4g} ohm",
    }


def fit_pchip_interpolation(R, P):
    """
    Fit a PCHIP interpolator.

    PCHIP is a shape-preserving cubic interpolation.
    It passes through the measured data points but avoids the strong overshoot
    that can happen with ordinary cubic splines.

    This is recommended when the goal is to estimate the experimental peak
    from sparse data without imposing a strict physical model.
    """

    interpolator = PchipInterpolator(R, P, extrapolate=False)

    result = minimize_scalar(
        lambda x: -float(interpolator(x)),
        bounds=(float(np.min(R)), float(np.max(R))),
        method="bounded",
        options={"xatol": 1e-10},
    )

    R_peak = float(result.x)
    P_peak = float(interpolator(R_peak))

    return {
        "model_object": interpolator,
        "covariance": None,
        "R_peak": R_peak,
        "P_peak": P_peak,
        "label": "PCHIP interpolation",
        "formula": "PCHIP shape-preserving cubic interpolation",
    }


def get_curve_values(method, fit_result, R_smooth):
    """
    Evaluate the fitted/interpolated curve.
    """
    if method == "pchip":
        interpolator = fit_result["model_object"]
        return interpolator(R_smooth)

    if method == "physical":
        A_fit, r_fit = fit_result["model_object"]
        return physical_model(R_smooth, A_fit, r_fit)

    raise ValueError("Unknown method.")


def get_peak_for_sample(R, P_sample, method):
    """
    Used for bootstrap uncertainty estimation.
    """
    try:
        if method == "pchip":
            result = fit_pchip_interpolation(R, P_sample)
            return result["R_peak"], result["P_peak"]

        if method == "physical":
            result = fit_physical_model(R, P_sample, yerr=None)
            return result["R_peak"], result["P_peak"]

    except Exception:
        return np.nan, np.nan

    return np.nan, np.nan


def bootstrap_peak_uncertainty(R, P, yerr, method, n_bootstrap=500, seed=42):
    """
    Estimate uncertainty in the fitted/interpolated peak by Monte Carlo bootstrap.

    For each bootstrap sample:
        P_sample = P + random Gaussian noise based on yerr

    Then the peak is recalculated.
    """

    if yerr is None:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)

    R_peaks = []
    P_peaks = []

    for _ in range(n_bootstrap):
        P_sample = rng.normal(P, yerr)

        R_peak, P_peak = get_peak_for_sample(R, P_sample, method)

        if np.isfinite(R_peak) and np.isfinite(P_peak):
            R_peaks.append(R_peak)
            P_peaks.append(P_peak)

    if len(R_peaks) < 20:
        return np.nan, np.nan

    return float(np.std(R_peaks, ddof=1)), float(np.std(P_peaks, ddof=1))


def calculate_r_squared(y, y_fit):
    """
    Calculate R squared for descriptive comparison.
    For interpolation methods such as PCHIP, R^2 at measured data points will
    usually be close to 1 because the curve passes through the data.
    """
    y = np.asarray(y, dtype=float)
    y_fit = np.asarray(y_fit, dtype=float)

    ss_res = np.sum((y - y_fit) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    if ss_tot == 0:
        return np.nan

    return 1.0 - ss_res / ss_tot


# ============================================================
# Plotting
# ============================================================

def plot_single_sheet(
    sheet_name,
    data,
    method,
    output_dir,
    n_bootstrap=500,
    seed=42,
):
    """
    Analyse and plot one blade/sheet.
    """

    R = data["resistance_ohm"].to_numpy(dtype=float)
    P = data["power_W"].to_numpy(dtype=float)
    yerr = calculate_power_error(data)

    measured_peak_index = np.argmax(P)
    R_measured_peak = float(R[measured_peak_index])
    P_measured_peak = float(P[measured_peak_index])

    if method == "pchip":
        fit_result = fit_pchip_interpolation(R, P)
    elif method == "physical":
        fit_result = fit_physical_model(R, P, yerr=None)
    else:
        raise ValueError("method must be either 'pchip' or 'physical'.")

    R_peak = fit_result["R_peak"]
    P_peak = fit_result["P_peak"]

    R_peak_err, P_peak_err = bootstrap_peak_uncertainty(
        R,
        P,
        yerr,
        method,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    R_smooth = np.linspace(np.min(R), np.max(R), 1000)
    P_smooth = get_curve_values(method, fit_result, R_smooth)

    P_fit_at_data = get_curve_values(method, fit_result, R)
    r_squared = calculate_r_squared(P, P_fit_at_data)

    # ---------------- Individual plot ----------------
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
        label=fit_result["label"],
    )

    ax.scatter(
        [R_peak],
        [P_peak],
        s=90,
        zorder=5,
        label="Estimated peak",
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
            f"Estimated peak\n"
            f"R = {R_peak:.3g} Ω\n"
            f"P = {P_peak:.4g} ± {P_peak_err:.1g} W"
        )
    else:
        peak_text = (
            f"Estimated peak\n"
            f"R = {R_peak:.3g} Ω\n"
            f"P = {P_peak:.4g} W"
        )

    ax.annotate(
        peak_text,
        xy=(R_peak, P_peak),
        xytext=(R_peak, P_peak + 0.12 * y_range),
        arrowprops=dict(arrowstyle="->", linewidth=1.2),
        fontsize=10,
        ha="center",
    )

    text_box = (
        f"{fit_result['formula']}\n"
        f"$R^2$ = {r_squared:.4f}\n"
        f"Measured max: R = {R_measured_peak:.3g} Ω, "
        f"P = {P_measured_peak:.4g} W"
    )

    ax.text(
        0.03,
        0.97,
        text_box,
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=dict(boxstyle="round", alpha=0.15),
    )

    ax.set_title(f"Power–Resistance Curve: {sheet_name}", fontsize=14, pad=12)
    ax.set_xlabel("Load resistance / Ω", fontsize=12)
    ax.set_ylabel("Output power / W", fontsize=12)

    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True, fontsize=9)

    fig.tight_layout()

    safe_sheet_name = "".join(
        c if c.isalnum() or c in "._-" else "_" for c in str(sheet_name)
    )

    output_path = output_dir / f"{safe_sheet_name}_{method}_power_resistance_curve.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "design": str(sheet_name),
        "method": method,
        "R_peak_ohm": R_peak,
        "R_peak_uncertainty_ohm": R_peak_err,
        "P_peak_W": P_peak,
        "P_peak_uncertainty_W": P_peak_err,
        "P_peak_mW": P_peak * 1000.0,
        "P_peak_uncertainty_mW": P_peak_err * 1000.0 if np.isfinite(P_peak_err) else np.nan,
        "measured_R_max_ohm": R_measured_peak,
        "measured_P_max_W": P_measured_peak,
        "measured_P_max_mW": P_measured_peak * 1000.0,
        "r_squared": r_squared,
        "n_points": len(data),
        "plot_file": str(output_path),
    }


def plot_summary_results(results_df: pd.DataFrame, output_dir: Path, method: str):
    """
    Plot the peak power comparison across all blade designs.
    """

    if results_df.empty:
        return None

    results_sorted = results_df.sort_values("P_peak_W", ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=160)

    x = np.arange(len(results_sorted))
    y = results_sorted["P_peak_mW"].to_numpy(dtype=float)

    if "P_peak_uncertainty_mW" in results_sorted.columns:
        yerr = results_sorted["P_peak_uncertainty_mW"].to_numpy(dtype=float)
        if not np.all(np.isfinite(yerr)):
            yerr = None
    else:
        yerr = None

    if yerr is not None:
        ax.bar(x, y, yerr=yerr, capsize=4)
    else:
        ax.bar(x, y)

    best_design = results_sorted.loc[0, "design"]
    best_power = results_sorted.loc[0, "P_peak_mW"]

    ax.set_title(
        f"Peak Power Comparison Across Blade Designs ({method.upper()})",
        fontsize=14,
        pad=12,
    )
    ax.set_xlabel("Blade design", fontsize=12)
    ax.set_ylabel("Estimated peak power / mW", fontsize=12)

    ax.set_xticks(x)
    ax.set_xticklabels(results_sorted["design"], rotation=45, ha="right")

    ax.grid(True, axis="y", alpha=0.3)

    ax.text(
        0.02,
        0.96,
        f"Best design: {best_design}\nPeak power: {best_power:.3g} mW",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", alpha=0.15),
    )

    fig.tight_layout()

    output_path = output_dir / f"summary_peak_power_comparison_{method}.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return output_path


# ============================================================
# Main analysis
# ============================================================

def analyse_workbook(
    excel_path: Path,
    output_dir: Path,
    method: str = "pchip",
    selected_sheet: str | None = None,
    n_bootstrap: int = 500,
    seed: int = 42,
):
    """
    Analyse either one sheet or all sheets in the workbook.
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    if selected_sheet is not None:
        sheets = {selected_sheet: pd.read_excel(excel_path, sheet_name=selected_sheet)}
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
                method=method,
                output_dir=output_dir,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )

            results.append(result)

            print(
                f"[Done] {sheet_name}: "
                f"R_peak = {result['R_peak_ohm']:.4g} Ω, "
                f"P_peak = {result['P_peak_mW']:.4g} mW"
            )

        except Exception as error:
            print(f"[Failed] {sheet_name}: {error}")

    results_df = pd.DataFrame(results)

    if not results_df.empty:
        results_df = results_df.sort_values("design").reset_index(drop=True)

        summary_csv = output_dir / f"summary_results_{method}.csv"
        results_df.to_csv(summary_csv, index=False)

        print(f"\n[Done] Summary table saved to:")
        print(summary_csv)

        summary_plot = plot_summary_results(results_df, output_dir, method)

        if summary_plot is not None:
            print(f"\n[Done] Summary peak-power plot saved to:")
            print(summary_plot)

        best_row = results_df.loc[results_df["P_peak_W"].idxmax()]

        print("\n" + "=" * 70)
        print("Best blade design based on estimated peak power")
        print("=" * 70)
        print(f"Best design: {best_row['design']}")
        print(f"Estimated peak power: {best_row['P_peak_mW']:.6g} mW")
        print(f"Peak resistance: {best_row['R_peak_ohm']:.6g} Ω")

        if np.isfinite(best_row["P_peak_uncertainty_mW"]):
            print(f"Peak power uncertainty: ±{best_row['P_peak_uncertainty_mW']:.3g} mW")

        print("=" * 70)

    else:
        print("\nNo valid sheets were analysed.")

    return results_df


def main():
    parser = argparse.ArgumentParser(
        description="Analyse power-resistance curves for all blade designs."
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
        "--method",
        type=str,
        default="pchip",
        choices=["pchip", "physical"],
        help="Analysis method. Recommended default: pchip.",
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
        default="analysis_output",
        help="Output folder. Default: analysis_output.",
    )

    args = parser.parse_args()

    excel_path = Path(args.excel_path)
    output_dir = Path(args.output)

    if not excel_path.exists():
        raise FileNotFoundError(f"Excel file not found: {excel_path}")

    print("=" * 70)
    print("Automatic Blade Power Analysis")
    print("=" * 70)
    print(f"Excel file: {excel_path}")
    print(f"Output folder: {output_dir}")
    print(f"Method: {args.method}")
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
        method=args.method,
        selected_sheet=args.sheet,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
    )

    print("\nAll analyses are finished.")


if __name__ == "__main__":
    main()