import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


def normalise_column_name(name: str) -> str:
    """
    Convert column names into a standard comparable form.
    Example:
        'Voltage Std' -> 'voltagestd'
        'voltage_std' -> 'voltagestd'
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
    )


def find_column(df: pd.DataFrame, possible_names):
    """
    Find a column using several possible names.
    Returns the real column name in the dataframe.
    """
    normalised_map = {normalise_column_name(col): col for col in df.columns}

    for name in possible_names:
        key = normalise_column_name(name)
        if key in normalised_map:
            return normalised_map[key]

    return None


def power_model(R, A, r):
    """
    Physical maximum-power-transfer model.

        P(R) = A R / (R + r)^2

    R: load resistance, in ohm
    r: effective internal resistance, in ohm
    A: scale factor

    The peak occurs at R = r.
    """
    return A * R / (R + r) ** 2


def quadratic_model(R, a, b, c):
    """
    Backup empirical quadratic model.

        P(R) = aR^2 + bR + c
    """
    return a * R**2 + b * R + c


def calculate_power_error(data: pd.DataFrame):
    """
    Estimate uncertainty in power.

    Units used in this code:
        voltage_V: voltage converted from mV to V
        voltage_std_V: voltage standard deviation converted from mV to V
        power: W

    If power is assumed to be:

        P = V^2 / R

    then:

        sigma_P / P = 2 sigma_V / V

    Therefore:

        sigma_P = 2 P sigma_V / V

    Because voltage and voltage_std are both converted to V, the unit treatment is explicit.
    Numerically, sigma_V / V would be the same if both were kept in mV.
    """
    required_cols = {"power", "voltage_V", "voltage_std_V"}

    if not required_cols.issubset(data.columns):
        return None

    P = data["power"].to_numpy(dtype=float)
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

    yerr = np.abs(2 * P * V_std / V)

    if not np.all(np.isfinite(yerr)):
        return None

    if np.any(yerr <= 0):
        return None

    return yerr


def calculate_r_squared(y, y_fit):
    """
    Calculate R squared.
    """
    ss_res = np.sum((y - y_fit) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    if ss_tot == 0:
        return np.nan

    return 1 - ss_res / ss_tot


def fit_physical_model(R, P, yerr=None):
    """
    Fit the physical model:

        P(R) = A R / (R + r)^2

    Returns:
        popt, pcov, r_squared
    """

    measured_peak_index = np.argmax(P)
    R_measured_peak = R[measured_peak_index]
    P_measured_peak = P[measured_peak_index]

    r_guess = R_measured_peak
    A_guess = 4 * r_guess * P_measured_peak

    lower_bounds = [0, 0.01]
    upper_bounds = [np.inf, 10 * np.max(R)]

    if yerr is not None:
        popt, pcov = curve_fit(
            power_model,
            R,
            P,
            p0=[A_guess, r_guess],
            sigma=yerr,
            absolute_sigma=True,
            bounds=(lower_bounds, upper_bounds),
            maxfev=10000,
        )
    else:
        popt, pcov = curve_fit(
            power_model,
            R,
            P,
            p0=[A_guess, r_guess],
            bounds=(lower_bounds, upper_bounds),
            maxfev=10000,
        )

    P_fit_at_data = power_model(R, *popt)
    r_squared = calculate_r_squared(P, P_fit_at_data)

    return popt, pcov, r_squared


def fit_quadratic_model(R, P, yerr=None):
    """
    Fit the empirical quadratic model:

        P(R) = aR^2 + bR + c

    Returns:
        popt, pcov, r_squared
    """

    if yerr is not None:
        popt, pcov = curve_fit(
            quadratic_model,
            R,
            P,
            sigma=yerr,
            absolute_sigma=True,
            maxfev=10000,
        )
    else:
        popt, pcov = curve_fit(
            quadratic_model,
            R,
            P,
            maxfev=10000,
        )

    P_fit_at_data = quadratic_model(R, *popt)
    r_squared = calculate_r_squared(P, P_fit_at_data)

    return popt, pcov, r_squared


def analyse_sheet(
    df: pd.DataFrame,
    sheet_name: str,
    output_dir: Path,
    fit_method: str = "physical",
    use_errors: bool = True,
):
    """
    Analyse one Excel sheet and produce a Power vs Resistance plot.
    """

    print(f"\nAnalysing sheet: {sheet_name}")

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

    power_col = find_column(
        df,
        [
            "power",
            "power W",
            "output power",
            "P",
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

    if resistance_col is None:
        print(f"[Skipped] Sheet '{sheet_name}' does not contain a resistance column.")
        return

    if power_col is None:
        print(f"[Skipped] Sheet '{sheet_name}' does not contain a power column.")
        return

    data = pd.DataFrame()

    # Units:
    # resistance: ohm
    # power: W
    data["resistance"] = pd.to_numeric(df[resistance_col], errors="coerce")
    data["power"] = pd.to_numeric(df[power_col], errors="coerce")

    # Original voltage column is in mV.
    # Convert it explicitly to V.
    if voltage_col is not None:
        data["voltage_mV"] = pd.to_numeric(df[voltage_col], errors="coerce")
        data["voltage_V"] = data["voltage_mV"] / 1000.0

    # Current is already in A.
    if current_col is not None:
        data["current_A"] = pd.to_numeric(df[current_col], errors="coerce")

    # Original voltage std column is in mV.
    # Convert it explicitly to V.
    if voltage_std_col is not None:
        data["voltage_std_mV"] = pd.to_numeric(df[voltage_std_col], errors="coerce")
        data["voltage_std_V"] = data["voltage_std_mV"] / 1000.0

    data = data.dropna(subset=["resistance", "power"])
    data = data.sort_values("resistance")

    if len(data) < 4:
        print(f"[Skipped] Sheet '{sheet_name}' has too few data points.")
        return

    R = data["resistance"].to_numpy(dtype=float)
    P = data["power"].to_numpy(dtype=float)

    yerr = calculate_power_error(data)

    if not use_errors:
        yerr_for_fit = None
    else:
        yerr_for_fit = yerr

    measured_peak_index = np.argmax(P)
    R_measured_peak = R[measured_peak_index]
    P_measured_peak = P[measured_peak_index]

    R_smooth = np.linspace(R.min(), R.max(), 1000)

    if fit_method == "physical":
        popt, pcov, r_squared = fit_physical_model(R, P, yerr_for_fit)

        A_fit, r_fit = popt
        A_err, r_err = np.sqrt(np.diag(pcov))

        P_smooth = power_model(R_smooth, A_fit, r_fit)

        R_peak = r_fit
        P_peak = power_model(R_peak, A_fit, r_fit)

        R_peak_err = r_err

        formula_text = (
            r"$P(R)=\frac{AR}{(R+r)^2}$" + "\n"
            f"A = {A_fit:.4g} ± {A_err:.2g}\n"
            f"r = {r_fit:.4g} ± {r_err:.2g} Ω"
        )

        fit_label = "Physical fit: maximum power transfer model"

        peak_label = (
            f"Fitted peak\n"
            f"R = {R_peak:.3g} Ω\n"
            f"P = {P_peak:.4g} W"
        )

    elif fit_method == "quadratic":
        popt, pcov, r_squared = fit_quadratic_model(R, P, yerr_for_fit)

        a_fit, b_fit, c_fit = popt
        a_err, b_err, c_err = np.sqrt(np.diag(pcov))

        P_smooth = quadratic_model(R_smooth, a_fit, b_fit, c_fit)

        if a_fit < 0:
            R_peak = -b_fit / (2 * a_fit)
            P_peak = quadratic_model(R_peak, a_fit, b_fit, c_fit)

            if R_peak < R.min() or R_peak > R.max():
                R_peak = R_smooth[np.argmax(P_smooth)]
                P_peak = np.max(P_smooth)
        else:
            R_peak = R_smooth[np.argmax(P_smooth)]
            P_peak = np.max(P_smooth)

        R_peak_err = np.nan

        formula_text = (
            r"$P(R)=aR^2+bR+c$" + "\n"
            f"a = {a_fit:.4g} ± {a_err:.2g}\n"
            f"b = {b_fit:.4g} ± {b_err:.2g}\n"
            f"c = {c_fit:.4g} ± {c_err:.2g}"
        )

        fit_label = "Empirical quadratic fit"

        peak_label = (
            f"Fitted peak\n"
            f"R = {R_peak:.3g} Ω\n"
            f"P = {P_peak:.4g} W"
        )

    else:
        raise ValueError("fit_method must be either 'physical' or 'quadratic'.")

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
        label=fit_label,
    )

    ax.scatter(
        [R_peak],
        [P_peak],
        s=90,
        zorder=5,
        label="Fitted peak",
    )

    ax.scatter(
        [R_measured_peak],
        [P_measured_peak],
        s=70,
        marker="s",
        zorder=5,
        label="Measured maximum",
    )

    y_range = P.max() - P.min()
    if y_range == 0:
        y_range = abs(P.max()) if P.max() != 0 else 1

    ax.annotate(
        peak_label,
        xy=(R_peak, P_peak),
        xytext=(R_peak, P_peak + 0.12 * y_range),
        arrowprops=dict(arrowstyle="->", linewidth=1.2),
        fontsize=10,
        ha="center",
    )

    text_box = (
        f"{formula_text}\n"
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

    error_suffix = "weighted" if yerr_for_fit is not None else "unweighted"

    output_path = (
        output_dir
        / f"power_resistance_curve_{safe_sheet_name}_{fit_method}_{error_suffix}.png"
    )

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Print results
    print(f"[Done] Saved plot for sheet '{sheet_name}' to:")
    print(output_path)

    print("\nFit summary:")
    print(f"Fit method: {fit_method}")
    print(f"Weighted by error bars: {yerr_for_fit is not None}")
    print(f"R squared: {r_squared:.6g}")

    if fit_method == "physical":
        print(f"A = {A_fit:.6g} ± {A_err:.3g}")
        print(f"r = {r_fit:.6g} ± {r_err:.3g} Ω")
        print(f"Fitted peak: R = {R_peak:.6g} ± {R_peak_err:.3g} Ω")
        print(f"Fitted peak power: P = {P_peak:.6g} W")
        print("Physical interpretation: the fitted maximum occurs at R = r.")
    else:
        print(f"a = {a_fit:.6g} ± {a_err:.3g}")
        print(f"b = {b_fit:.6g} ± {b_err:.3g}")
        print(f"c = {c_fit:.6g} ± {c_err:.3g}")
        print(f"Fitted peak: R = {R_peak:.6g} Ω")
        print(f"Fitted peak power: P = {P_peak:.6g} W")

    print(
        f"Measured maximum: R = {R_measured_peak:.6g} Ω, "
        f"P = {P_measured_peak:.6g} W"
    )

    # Print uncertainty table for checking
    if yerr is not None:
        print("\nPower uncertainty check:")
        print("R / Ω      P / W        sigma_P / W    sigma_P / mW    relative sigma_P")
        for Ri, Pi, ei in zip(R, P, yerr):
            print(
                f"{Ri:<10.4g} {Pi:<12.6g} {ei:<14.6g} "
                f"{ei * 1000:<14.6g} {ei / Pi:<.4g}"
            )

    print()


def main():
    parser = argparse.ArgumentParser(
        description="Automatically plot Power–Resistance curves from an Excel file."
    )

    parser.add_argument(
        "excel_path",
        type=str,
        help="Path to the Excel file, for example: 'Maximum Power Point Tracking.xlsx'",
    )

    parser.add_argument(
        "--sheet",
        type=str,
        default=None,
        help="Specific sheet name to analyse. If not provided, all sheets will be analysed.",
    )

    parser.add_argument(
        "--method",
        type=str,
        default="physical",
        choices=["physical", "quadratic"],
        help="Fitting method. Default: physical.",
    )

    parser.add_argument(
        "--no-errors",
        action="store_true",
        help="Do not use error bars as fitting weights. Error bars will still be shown on the plot.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="output_plots",
        help="Output folder for saved figures. Default: output_plots.",
    )

    args = parser.parse_args()

    excel_path = Path(args.excel_path)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not excel_path.exists():
        raise FileNotFoundError(f"Excel file not found: {excel_path}")

    print("=" * 70)
    print("Power–Resistance Curve Automatic Analysis")
    print("=" * 70)
    print(f"Excel file: {excel_path}")
    print(f"Output folder: {output_dir}")
    print(f"Fit method: {args.method}")
    print(f"Use error bars as weights: {not args.no_errors}")
    print("Unit assumptions:")
    print("  resistance: ohm")
    print("  voltage: mV, converted to V inside the code")
    print("  voltage std: mV, converted to V inside the code")
    print("  current: A")
    print("  power: W")

    if args.sheet is not None:
        print(f"Selected sheet: {args.sheet}")

        df = pd.read_excel(excel_path, sheet_name=args.sheet)

        analyse_sheet(
            df,
            args.sheet,
            output_dir,
            fit_method=args.method,
            use_errors=not args.no_errors,
        )

    else:
        print("Selected sheet: all sheets")

        sheets = pd.read_excel(excel_path, sheet_name=None)

        for sheet_name, df in sheets.items():
            analyse_sheet(
                df,
                sheet_name,
                output_dir,
                fit_method=args.method,
                use_errors=not args.no_errors,
            )

    print("\nAll requested analyses are finished.")
    print("=" * 70)


if __name__ == "__main__":
    main()