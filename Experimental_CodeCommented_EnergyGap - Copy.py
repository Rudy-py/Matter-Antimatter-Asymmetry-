# -*- coding: utf-8 -*-
"""
Created on Sun Mar  8 17:17:52 2026

@author: Joshua Roberts
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# =========================================================
# USER INPUTS
# =========================================================
sample_thickness = 850.0e-6  # sample thickness in metres
e = 1.602176634e-19          # electron charge magnitude in C
k_B_eV = 8.617333262145e-5   # Boltzmann constant in eV/K

# =========================================================
# TEMPERATURE UNCERTAINTY SETTINGS
# =========================================================
thermocouple_type = "T"

# Choose one:
# "ASTM_STANDARD", "ASTM_SPECIAL", "IEC_CLASS_1", "IEC_CLASS_2"
thermocouple_standard = "ASTM_STANDARD"

# =========================================================
# PLOT SETTINGS
# =========================================================
intrinsic_plot_dpi = 300
save_intrinsic_plot = True
intrinsic_plot_filename = "intrinsic_regime_high_dpi.png"

# =========================================================
# AVERAGING / OUTLIER SETTINGS
# =========================================================
bxi_tolerance = 5e-4
sigma_clip = 3.0
use_sem_for_uncertainty = True  # True -> std/sqrt(N), False -> std

# =========================================================
# MANUAL CUTS
# =========================================================
manual_cuts = {
    "140K_1": {"time_min": 300},
    "140K_2": {"time_min": 50},
    "90K": {"time_min": 1743, "BxI_min": -0.025, "BxI_max": 0.025},
    "400K_1": {"time_min": 4000},
    "190K": {"BxI_min": -0.025, "BxI_max": 0.025},
    "160K": {"BxI_min": -0.020, "BxI_max": 0.020},
    "140K": {"BxI_min": -0.025, "BxI_max": 0.025},
    "130K": {"BxI_min": -0.025, "BxI_max": 0.025},
    "120K": {"BxI_min": -0.025, "BxI_max": 0.025},
    "110K": {"BxI_min": -0.025, "BxI_max": 0.025},
}

# =========================================================
# LOAD DATA
# =========================================================
datasets = {
    "300K": pd.read_csv("halldata_300K.txt", header=None, delimiter=",").to_numpy(),
    "400K_1": pd.read_csv("halldata_400K_1.txt", header=None, delimiter=",").to_numpy(),
    "400K_2": pd.read_csv("halldata_400K_2.txt", header=None, delimiter=",").to_numpy(),
    "90K": pd.read_csv("halldata_90K.txt", header=None, delimiter=",").to_numpy(),
    "140K_1": pd.read_csv("halldata_140K.txt", header=None, delimiter=",").to_numpy(),
    "140K_2": pd.read_csv("halldata_140K_2.txt", header=None, delimiter=",").to_numpy(),
    "350K": pd.read_csv("halldata350K.txt", header=None, delimiter=",").to_numpy(),
    "250K": pd.read_csv("halldata250K.txt", header=None, delimiter=",").to_numpy(),
    "190K": pd.read_csv("halldata190K.txt", header=None, delimiter=",").to_numpy(),
    "120K": pd.read_csv("halldata120K.txt", header=None, delimiter=",").to_numpy(),
    "110K": pd.read_csv("halldata110K.txt", header=None, delimiter=",").to_numpy(),
    "160K": pd.read_csv("halldata160K.txt", header=None, delimiter=",").to_numpy(),
    "220K": pd.read_csv("halldata220K.txt", header=None, delimiter=",").to_numpy(),
    "130K": pd.read_csv("halldata130K.txt", header=None, delimiter=",").to_numpy(),
}

combined_datasets = {
    "90K": datasets["90K"],
    "110K": datasets["110K"],
    "120K": datasets["120K"],
    "130K": datasets["130K"],
    "140K": np.concatenate((datasets["140K_1"], datasets["140K_2"])),
    "160K": datasets["160K"],
    "190K": datasets["190K"],
    "220K": datasets["220K"],
    "250K": datasets["250K"],
    "300K": datasets["300K"],
    "350K": datasets["350K"],
    "400K": np.concatenate((datasets["400K_1"], datasets["400K_2"])),
}

# =========================================================
# COLUMN EXTRACTION
# =========================================================


def extract_columns(data):
    time = data[:, 0]
    V_H = data[:, 1]
    I = data[:, 2]
    T = data[:, 6]
    B = data[:, 8]
    BxI = B * I
    return time, V_H, I, T, B, BxI


# =========================================================
# MANUAL CUT FUNCTION
# =========================================================
def apply_manual_cut(label, time, V_H, I, T, B, BxI, manual_cuts):
    if label not in manual_cuts:
        return time, V_H, I, T, B, BxI

    cut = manual_cuts[label]
    keep = np.ones(len(time), dtype=bool)

    if "time_min" in cut:
        keep &= (time >= cut["time_min"])
    if "time_max" in cut:
        keep &= (time <= cut["time_max"])

    if "T_min" in cut:
        keep &= (T >= cut["T_min"])
    if "T_max" in cut:
        keep &= (T <= cut["T_max"])

    if "B_min" in cut:
        keep &= (B >= cut["B_min"])
    if "B_max" in cut:
        keep &= (B <= cut["B_max"])

    if "BxI_min" in cut:
        keep &= (BxI >= cut["BxI_min"])
    if "BxI_max" in cut:
        keep &= (BxI <= cut["BxI_max"])

    print(f"{label}: kept {np.sum(keep)} / {len(time)} points after manual cut")

    return time[keep], V_H[keep], I[keep], T[keep], B[keep], BxI[keep]


# =========================================================
# FITTING
# =========================================================
def linear_fit(x, m, c):
    return m * x + c


def weighted_linear(x, a, b):
    return a * x + b


def fit_hall_voltage(BxI, V_H):
    params, cov = curve_fit(linear_fit, BxI, V_H)
    m, c = params
    m_err, c_err = np.sqrt(np.diag(cov))
    return m, c, m_err, c_err


def robust_residual_scale(residuals):
    residuals = np.asarray(residuals)
    med = np.median(residuals)
    mad = np.median(np.abs(residuals - med))

    if mad == 0:
        if len(residuals) > 1:
            return np.std(residuals, ddof=1)
        return 0.0

    return 1.4826 * mad


def average_similar_points(x, y, x_tolerance=5e-4, use_sem=True):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]

    if len(x) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    grouped_x = []
    grouped_y = []

    current_x = [x[0]]
    current_y = [y[0]]

    for i in range(1, len(x)):
        if abs(x[i] - np.mean(current_x)) <= x_tolerance:
            current_x.append(x[i])
            current_y.append(y[i])
        else:
            grouped_x.append(np.array(current_x))
            grouped_y.append(np.array(current_y))
            current_x = [x[i]]
            current_y = [y[i]]

    grouped_x.append(np.array(current_x))
    grouped_y.append(np.array(current_y))

    x_avg = []
    y_avg = []
    y_unc = []
    counts = []

    for gx, gy in zip(grouped_x, grouped_y):
        x_mean = np.mean(gx)
        y_mean = np.mean(gy)
        n = len(gy)

        if n > 1:
            std = np.std(gy, ddof=1)
            unc = std / np.sqrt(n) if use_sem else std
        else:
            unc = np.nan

        x_avg.append(x_mean)
        y_avg.append(y_mean)
        y_unc.append(unc)
        counts.append(n)

    return (
        np.array(x_avg),
        np.array(y_avg),
        np.array(y_unc),
        np.array(counts)
    )


def fit_with_outlier_rejection(x, y, sigma_clip=3.0, max_iter=5):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]

    if len(x) < 2:
        return np.nan, np.nan, np.nan, np.nan, np.zeros(len(x), dtype=bool)

    keep = np.ones(len(x), dtype=bool)

    for _ in range(max_iter):
        if np.sum(keep) < 2:
            break

        params, cov = curve_fit(linear_fit, x[keep], y[keep])
        m, c = params

        residuals = y - linear_fit(x, m, c)
        scale = robust_residual_scale(residuals[keep])

        if not np.isfinite(scale) or scale == 0:
            break

        new_keep = np.abs(residuals) <= sigma_clip * scale

        if np.array_equal(new_keep, keep):
            keep = new_keep
            break

        keep = new_keep

    if np.sum(keep) >= 2:
        params, cov = curve_fit(linear_fit, x[keep], y[keep])
        m, c = params
        m_err, c_err = np.sqrt(np.diag(cov))
    else:
        m = c = m_err = c_err = np.nan

    return m, c, m_err, c_err, keep


def fit_weighted_hall_voltage(BxI, V_H, V_H_unc):
    BxI = np.asarray(BxI, dtype=float)
    V_H = np.asarray(V_H, dtype=float)
    V_H_unc = np.asarray(V_H_unc, dtype=float)

    finite = (
        np.isfinite(BxI) &
        np.isfinite(V_H) &
        np.isfinite(V_H_unc) &
        (V_H_unc > 0)
    )

    BxI = BxI[finite]
    V_H = V_H[finite]
    V_H_unc = V_H_unc[finite]

    if len(BxI) < 2:
        return np.nan, np.nan, np.nan, np.nan

    params, cov = curve_fit(
        linear_fit,
        BxI,
        V_H,
        sigma=V_H_unc,
        absolute_sigma=True
    )

    m, c = params
    m_err, c_err = np.sqrt(np.diag(cov))

    return m, c, m_err, c_err


def fit_line_with_yerr(x, y, yerr):
    """
    Weighted straight-line fit using y uncertainties.

    Returns:
        slope, intercept, slope uncertainty, intercept uncertainty
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    yerr = np.asarray(yerr, dtype=float)

    valid = (
        np.isfinite(x) &
        np.isfinite(y) &
        np.isfinite(yerr) &
        (yerr > 0)
    )

    x = x[valid]
    y = y[valid]
    yerr = yerr[valid]

    if len(x) < 2:
        return np.nan, np.nan, np.nan, np.nan

    params, cov = curve_fit(
        weighted_linear,
        x,
        y,
        sigma=yerr,
        absolute_sigma=True
    )

    a, b = params
    a_err, b_err = np.sqrt(np.diag(cov))

    return a, b, a_err, b_err


def fit_line_with_xyerr_iterative(x, y, yerr, xerr=None, max_iter=10):
    """
    Weighted linear fit y = a x + b.

    Uses y uncertainty directly. If xerr is supplied, it is included
    as an effective y uncertainty:

        sigma_eff^2 = sigma_y^2 + (a sigma_x)^2

    This is iterated because sigma_eff depends on the fitted slope a.

    Returns:
        a, b, a_err, b_err, chi2, reduced_chi2
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    yerr = np.asarray(yerr, dtype=float)

    if xerr is None:
        xerr = np.zeros_like(x)
    else:
        xerr = np.asarray(xerr, dtype=float)

    valid = (
        np.isfinite(x) &
        np.isfinite(y) &
        np.isfinite(yerr) &
        np.isfinite(xerr) &
        (yerr > 0) &
        (xerr >= 0)
    )

    x = x[valid]
    y = y[valid]
    yerr = yerr[valid]
    xerr = xerr[valid]

    if len(x) < 2:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    sigma_eff = yerr.copy()
    a = np.nan
    b = np.nan
    cov = None

    for _ in range(max_iter):
        params, cov = curve_fit(
            weighted_linear,
            x,
            y,
            sigma=sigma_eff,
            absolute_sigma=True
        )

        a_new, b_new = params
        sigma_eff_new = np.sqrt(yerr**2 + (a_new * xerr)**2)

        if np.allclose(sigma_eff_new, sigma_eff, rtol=1e-6, atol=1e-12):
            a, b = a_new, b_new
            sigma_eff = sigma_eff_new
            break

        a, b = a_new, b_new
        sigma_eff = sigma_eff_new

    a_err, b_err = np.sqrt(np.diag(cov))

    residuals = y - weighted_linear(x, a, b)
    chi2 = np.sum((residuals / sigma_eff) ** 2)
    dof = len(x) - 2
    reduced_chi2 = chi2 / dof if dof > 0 else np.nan

    return a, b, a_err, b_err, chi2, reduced_chi2


def fit_positive_negative(
    B,
    I,
    V_H,
    x_tolerance=5e-4,
    sigma_clip=3.0,
    use_sem=True
):
    results = {}

    masks = {
        "pos": (B > 0) & np.isfinite(B) & np.isfinite(I) & np.isfinite(V_H),
        "neg": (B < 0) & np.isfinite(B) & np.isfinite(I) & np.isfinite(V_H),
    }

    for side, mask in masks.items():
        x = (B[mask] * I[mask]).astype(float)
        y = V_H[mask].astype(float)

        finite = np.isfinite(x) & np.isfinite(y)
        x = x[finite]
        y = y[finite]

        if len(x) < 2:
            results[side] = None
            continue

        x_avg, y_avg, y_unc, counts = average_similar_points(
            x,
            y,
            x_tolerance=x_tolerance,
            use_sem=use_sem
        )

        if len(x_avg) < 2:
            results[side] = None
            continue

        finite_unc = np.isfinite(y_unc) & (y_unc > 0)

        if np.any(finite_unc):
            fallback_unc = np.median(y_unc[finite_unc])
        else:
            fallback_unc = np.std(y, ddof=1) if len(y) > 1 else 1.0

        if not np.isfinite(fallback_unc) or fallback_unc <= 0:
            fallback_unc = 1.0

        y_unc = np.where(np.isfinite(y_unc) & (y_unc > 0), y_unc, fallback_unc)

        _, _, _, _, keep = fit_with_outlier_rejection(
            x_avg,
            y_avg,
            sigma_clip=sigma_clip
        )

        x_fit = x_avg[keep]
        y_fit = y_avg[keep]
        y_unc_fit = y_unc[keep]
        counts_fit = counts[keep]

        if len(x_fit) < 2:
            results[side] = None
            continue

        m, c, m_err, c_err = fit_weighted_hall_voltage(
            x_fit,
            y_fit,
            y_unc_fit
        )

        results[side] = {
            "x_raw": x,
            "y_raw": y,
            "x_avg": x_avg,
            "y_avg": y_avg,
            "y_unc": y_unc,
            "counts": counts,
            "keep": keep,
            "x_fit": x_fit,
            "y_fit": y_fit,
            "y_unc_fit": y_unc_fit,
            "counts_fit": counts_fit,
            "m": m,
            "c": c,
            "m_err": m_err,
            "c_err": c_err
        }

    return results


# =========================================================
# HALL COEFFICIENT AND CARRIER DENSITY
# =========================================================
def carrier_density_from_slope(m, thickness):
    """
    From V_H = (R_H / t) * (B I)

        R_H = m t
        n = 1 / (e |R_H|)
    """
    R_H = m * thickness

    if not np.isfinite(R_H) or np.abs(R_H) == 0:
        return R_H, np.nan

    n = 1.0 / (e * abs(R_H))

    if not np.isfinite(n):
        n = np.nan

    return R_H, n


def carrier_density_with_uncertainty(m, m_err, thickness):
    """
    R_H = m t
    n = 1 / (e |R_H|)

    Since n is proportional to 1 / |m|:

        sigma_n / n = sigma_m / |m|
    """
    R_H, n = carrier_density_from_slope(m, thickness)

    if (
        not np.isfinite(m) or
        not np.isfinite(m_err) or
        not np.isfinite(n) or
        m == 0
    ):
        return R_H, n, np.nan, np.nan

    R_H_err = abs(thickness) * m_err
    n_err = abs(n) * abs(m_err / m)

    if not np.isfinite(R_H_err):
        R_H_err = np.nan
    if not np.isfinite(n_err):
        n_err = np.nan

    return R_H, n, R_H_err, n_err


# =========================================================
# TEMPERATURE UNCERTAINTY AND BAND GAP HELPERS
# =========================================================
def type_t_thermocouple_uncertainty_K(T_K, standard="IEC_CLASS_1"):
    """
    Type T thermocouple uncertainty in K.

    The tolerance is calculated from temperature in Celsius.
    A temperature uncertainty of 1 degree C is numerically equal to 1 K.

    Available standards:
        ASTM_STANDARD
        ASTM_SPECIAL
        IEC_CLASS_1
        IEC_CLASS_2
    """
    T_K = np.asarray(T_K, dtype=float)
    T_C = T_K - 273.15
    abs_TC = np.abs(T_C)

    if standard == "ASTM_STANDARD":
        # Above 0 C: ±1.0 C or ±0.75%, whichever is larger
        # Below 0 C: ±1.0 C or ±1.5%, whichever is larger
        sigma_T = np.where(
            T_C >= 0,
            np.maximum(1.0, 0.0075 * abs_TC),
            np.maximum(1.0, 0.015 * abs_TC)
        )

    elif standard == "ASTM_SPECIAL":
        # Above 0 C: ±0.5 C or ±0.4%, whichever is larger
        # Below 0 C: ±0.5 C or ±0.8%, whichever is larger
        sigma_T = np.where(
            T_C >= 0,
            np.maximum(0.5, 0.004 * abs_TC),
            np.maximum(0.5, 0.008 * abs_TC)
        )

    elif standard == "IEC_CLASS_1":
        # Type T IEC Class 1:
        # -40 C to +125 C: ±0.5 C
        # +125 C to +350 C: ±0.004 |t|
        sigma_T = np.where(
            abs_TC <= 125,
            0.5,
            0.004 * abs_TC
        )

    elif standard == "IEC_CLASS_2":
        # Type T IEC Class 2:
        # -40 C to +133 C: ±1.0 C
        # +133 C to +350 C: ±0.0075 |t|
        sigma_T = np.where(
            abs_TC <= 133,
            1.0,
            0.0075 * abs_TC
        )

    else:
        raise ValueError("Unknown Type T thermocouple standard.")

    return sigma_T


def intrinsic_band_gap_from_slope(a, a_err):
    """
    For intrinsic semiconductor behaviour:

        ln(n / T^(3/2)) = constant - Eg / (2 k_B T)

    With x = 1/T:

        slope = a = -Eg / (2 k_B)

    Therefore:

        Eg = -2 k_B a
    """
    if not np.isfinite(a):
        return np.nan, np.nan

    Eg_eV = -2.0 * k_B_eV * a
    Eg_err_eV = 2.0 * k_B_eV * a_err if np.isfinite(a_err) else np.nan

    return Eg_eV, Eg_err_eV


# =========================================================
# OPTIONAL INDIVIDUAL DATASET INSPECTOR
# =========================================================
def get_available_labels():
    raw_labels = list(datasets.keys())
    combined_labels = list(combined_datasets.keys())

    return {
        "raw": raw_labels,
        "combined": combined_labels,
        "all": sorted(set(raw_labels + combined_labels))
    }


def plot_individual_temperature(
    label,
    source="auto",
    show_time_plot=True,
    save_hall_plot=False,
    save_format="png",
    save_filename=None
):
    if source == "auto":
        if label in combined_datasets:
            data = combined_datasets[label]
            source_used = "combined_datasets"
        elif label in datasets:
            data = datasets[label]
            source_used = "datasets"
        else:
            print(f"\nLabel '{label}' not found.")
            labels = get_available_labels()
            print("Available combined labels:", labels["combined"])
            print("Available raw labels:", labels["raw"])
            return

    elif source == "combined":
        if label not in combined_datasets:
            print(f"\nLabel '{label}' not found in combined_datasets.")
            print("Available combined labels:", list(combined_datasets.keys()))
            return

        data = combined_datasets[label]
        source_used = "combined_datasets"

    elif source == "raw":
        if label not in datasets:
            print(f"\nLabel '{label}' not found in datasets.")
            print("Available raw labels:", list(datasets.keys()))
            return

        data = datasets[label]
        source_used = "datasets"

    else:
        print("source must be 'auto', 'combined', or 'raw'")
        return

    time, V_H, I, T, B, BxI = extract_columns(data)

    valid_mask = (
        np.isfinite(time) &
        np.isfinite(V_H) &
        np.isfinite(I) &
        np.isfinite(T) &
        (T > 0) &
        (T < 500) &
        np.isfinite(B) &
        np.isfinite(BxI)
    )

    time = time[valid_mask]
    V_H = V_H[valid_mask]
    I = I[valid_mask]
    T = T[valid_mask]
    B = B[valid_mask]
    BxI = BxI[valid_mask]

    time, V_H, I, T, B, BxI = apply_manual_cut(
        label,
        time,
        V_H,
        I,
        T,
        B,
        BxI,
        manual_cuts
    )

    if len(time) == 0:
        print(f"\nNo data left for {label} after filtering/cuts.")
        return

    print("\n" + "=" * 60)
    print(f"Inspecting label: {label}")
    print(f"Source used: {source_used}")
    print(f"Points remaining: {len(time)}")
    print(f"Mean T = {np.mean(T):.3f} K")
    print(f"T range = {np.min(T):.3f} to {np.max(T):.3f} K")
    print(f"B range = {np.min(B):.5f} to {np.max(B):.5f} T")
    print(f"BxI range = {np.min(BxI):.5e} to {np.max(BxI):.5e}")
    print("=" * 60)

    if show_time_plot:
        fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)

        axes[0].scatter(time, V_H, s=12)
        axes[0].set_ylabel("V_H (V)")
        axes[0].set_title(f"{label}: Hall voltage vs time")
        axes[0].grid(True)

        axes[1].scatter(time, B, s=12)
        axes[1].set_ylabel("B (T)")
        axes[1].set_title(f"{label}: Magnetic field vs time")
        axes[1].grid(True)

        axes[2].scatter(time, T, s=12)
        axes[2].set_xlabel("time")
        axes[2].set_ylabel("T (K)")
        axes[2].set_title(f"{label}: Temperature vs time")
        axes[2].grid(True)

        plt.tight_layout()
        plt.show()

    fit_results = fit_positive_negative(
        B,
        I,
        V_H,
        x_tolerance=bxi_tolerance,
        sigma_clip=sigma_clip,
        use_sem=use_sem_for_uncertainty
    )

    plt.figure(figsize=(8, 6))
    plt.scatter(BxI, V_H, s=14, alpha=0.25, label=f"{label} all raw data")

    if fit_results["pos"] is not None:
        res = fit_results["pos"]

        x_avg = res["x_avg"]
        y_avg = res["y_avg"]
        y_unc = res["y_unc"]
        keep = res["keep"]

        x_fit_data = res["x_fit"]

        m_pos = res["m"]
        c_pos = res["c"]
        m_err_pos = res["m_err"]
        c_err_pos = res["c_err"]

        R_H_pos, n_pos, R_H_err_pos, n_err_pos = carrier_density_with_uncertainty(
            m_pos,
            m_err_pos,
            sample_thickness
        )

        plt.errorbar(
            x_avg,
            y_avg,
            yerr=y_unc,
            fmt='o',
            capsize=3,
            label=f"{label} +B averaged"
        )

        rejected = ~keep

        if np.any(rejected):
            plt.scatter(
                x_avg[rejected],
                y_avg[rejected],
                marker='x',
                s=60,
                zorder=10,
                color='black',
                label=f"{label} Rejected"
            )

        xfit_pos = np.linspace(np.min(x_fit_data), np.max(x_fit_data), 200)
        yfit_pos = linear_fit(xfit_pos, m_pos, c_pos)

        plt.plot(
            xfit_pos,
            yfit_pos,
            linewidth=2,
            label=f"+B fit: m={m_pos:.3e}, c={c_pos:.3e}"
        )

        print(f"\n{label} +B fit:")
        print(f"  slope m = {m_pos:.5e} ± {m_err_pos:.5e}")
        print(f"  intercept c = {c_pos:.5e} ± {c_err_pos:.5e}")
        print(f"  R_H = {R_H_pos:.5e} ± {R_H_err_pos:.5e} m^3/C")
        print(f"  n = {n_pos:.5e} ± {n_err_pos:.5e} m^-3")

    else:
        print(f"\n{label}: not enough +B points to fit.")

    if fit_results["neg"] is not None:
        res = fit_results["neg"]

        x_avg = res["x_avg"]
        y_avg = res["y_avg"]
        y_unc = res["y_unc"]
        keep = res["keep"]

        x_fit_data = res["x_fit"]

        m_neg = res["m"]
        c_neg = res["c"]
        m_err_neg = res["m_err"]
        c_err_neg = res["c_err"]

        R_H_neg, n_neg, R_H_err_neg, n_err_neg = carrier_density_with_uncertainty(
            m_neg,
            m_err_neg,
            sample_thickness
        )

        plt.errorbar(
            x_avg,
            y_avg,
            yerr=y_unc,
            fmt='o',
            capsize=3,
            label=f"{label} -B averaged"
        )

        rejected = ~keep

        if np.any(rejected):
            plt.scatter(
                x_avg[rejected],
                y_avg[rejected],
                marker='x',
                s=60,
                zorder=10,
                color='black',
                label=f"{label} Rejected"
            )

        xfit_neg = np.linspace(np.min(x_fit_data), np.max(x_fit_data), 200)
        yfit_neg = linear_fit(xfit_neg, m_neg, c_neg)

        plt.plot(
            xfit_neg,
            yfit_neg,
            linewidth=2,
            label=f"-B fit: m={m_neg:.3e}, c={c_neg:.3e}"
        )

        print(f"\n{label} -B fit:")
        print(f"  slope m = {m_neg:.5e} ± {m_err_neg:.5e}")
        print(f"  intercept c = {c_neg:.5e} ± {c_err_neg:.5e}")
        print(f"  R_H = {R_H_neg:.5e} ± {R_H_err_neg:.5e} m^3/C")
        print(f"  n = {n_neg:.5e} ± {n_err_neg:.5e} m^-3")

    else:
        print(f"\n{label}: not enough -B points to fit.")

    plt.xlabel("B × I")
    plt.ylabel("Hall Voltage $V_H$ (V)")
    plt.title(f"Individual Hall plot: {label}")
    plt.grid(True)
    plt.legend(fontsize=8)
    plt.tight_layout()

    if save_hall_plot:
        if save_filename is None or save_filename.strip() == "":
            save_filename = f"{label}_hall_plot"

        for ext in [".png", ".pdf", ".jpg", ".jpeg"]:
            if save_filename.lower().endswith(ext):
                save_filename = save_filename[:-len(ext)]
                break

        full_filename = f"{save_filename}.{save_format}"
        plt.savefig(full_filename, dpi=300, bbox_inches="tight")
        print(f"Saved Hall plot as: {full_filename}")

    plt.show()


def choose_and_plot_temperature():
    labels = get_available_labels()

    print("\nAvailable combined labels:")

    for i, lab in enumerate(labels["combined"], start=1):
        print(f"  {i}. {lab}")

    print("\nAvailable raw labels:")

    for i, lab in enumerate(labels["raw"], start=1):
        print(f"  {i}. {lab}")

    print("\nType the dataset label exactly as shown.")
    print("Examples: 140K, 140K_1, 77K, 400K")
    print("Type 'q' to cancel.")

    chosen_label = input("\nEnter dataset label: ").strip()

    if chosen_label.lower() == "q":
        print("Cancelled.")
        return

    print("\nChoose source:")
    print("  1. auto     (prefer combined, otherwise raw)")
    print("  2. combined")
    print("  3. raw")

    source_choice = input("Enter 1, 2, or 3 [default=1]: ").strip()

    if source_choice == "2":
        source = "combined"
    elif source_choice == "3":
        source = "raw"
    else:
        source = "auto"

    time_choice = input(
        "Show time diagnostic plots as well? [Y/n]: "
    ).strip().lower()

    show_time_plot = (time_choice != "n")

    save_choice = input("Save the Hall plot image? [y/N]: ").strip().lower()

    save_hall_plot = save_choice in ["y", "yes"]
    save_format = "png"
    save_filename = None

    if save_hall_plot:
        fmt = input(
            "Choose format [png/pdf/jpg, default=png]: "
        ).strip().lower()

        if fmt in ["png", "pdf", "jpg"]:
            save_format = fmt
        else:
            save_format = "png"

        save_filename = input("Enter filename without extension: ").strip()

        if save_filename == "":
            save_filename = f"{chosen_label}_hall_plot"

    plot_individual_temperature(
        chosen_label,
        source=source,
        show_time_plot=show_time_plot,
        save_hall_plot=save_hall_plot,
        save_format=save_format,
        save_filename=save_filename
    )


def maybe_inspect_temperature():
    answer = input(
        "\nDo you want to inspect an individual temperature dataset first? [Y/N]: "
    ).strip().lower()

    if answer in ["y", "yes"]:
        choose_and_plot_temperature()
    else:
        print("Skipping individual dataset inspection.")


# =========================================================
# ANALYSE ALL TEMPERATURES
# =========================================================
results_table = []

plt.figure(figsize=(8, 6))

for label, data in combined_datasets.items():
    time, V_H, I, T, B, BxI = extract_columns(data)

    valid_mask = (
        np.isfinite(time) &
        np.isfinite(V_H) &
        np.isfinite(I) &
        np.isfinite(T) &
        (T > 0) &
        (T < 500) &
        np.isfinite(B) &
        np.isfinite(BxI)
    )

    time = time[valid_mask]
    V_H = V_H[valid_mask]
    I = I[valid_mask]
    T = T[valid_mask]
    B = B[valid_mask]
    BxI = BxI[valid_mask]

    time, V_H, I, T, B, BxI = apply_manual_cut(
        label,
        time,
        V_H,
        I,
        T,
        B,
        BxI,
        manual_cuts
    )

    T_mean = np.mean(T) if len(T) > 0 else np.nan

    fit_results = fit_positive_negative(
        B,
        I,
        V_H,
        x_tolerance=bxi_tolerance,
        sigma_clip=sigma_clip,
        use_sem=use_sem_for_uncertainty
    )

    m_pos = np.nan
    c_pos = np.nan
    m_err_pos = np.nan
    c_err_pos = np.nan
    R_H_pos = np.nan
    R_H_err_pos = np.nan
    n_pos = np.nan
    n_err_pos = np.nan

    m_neg = np.nan
    c_neg = np.nan
    m_err_neg = np.nan
    c_err_neg = np.nan
    R_H_neg = np.nan
    R_H_err_neg = np.nan
    n_neg = np.nan
    n_err_neg = np.nan

    if fit_results["pos"] is not None:
        res = fit_results["pos"]

        m_pos = res["m"]
        c_pos = res["c"]
        m_err_pos = res["m_err"]
        c_err_pos = res["c_err"]

        R_H_pos, n_pos, R_H_err_pos, n_err_pos = carrier_density_with_uncertainty(
            m_pos,
            m_err_pos,
            sample_thickness
        )

        plt.errorbar(
            res["x_fit"],
            res["y_fit"],
            yerr=res["y_unc_fit"],
            fmt='o',
            capsize=3,
            label=f"{label} +B data"
        )

        xfit_pos = np.linspace(np.min(res["x_fit"]), np.max(res["x_fit"]), 200)
        yfit_pos = linear_fit(xfit_pos, m_pos, c_pos)

        plt.plot(
            xfit_pos,
            yfit_pos,
            linewidth=2,
            label=f"{label} +B fit"
        )

    if fit_results["neg"] is not None:
        res = fit_results["neg"]

        m_neg = res["m"]
        c_neg = res["c"]
        m_err_neg = res["m_err"]
        c_err_neg = res["c_err"]

        R_H_neg, n_neg, R_H_err_neg, n_err_neg = carrier_density_with_uncertainty(
            m_neg,
            m_err_neg,
            sample_thickness
        )

        plt.errorbar(
            res["x_fit"],
            res["y_fit"],
            yerr=res["y_unc_fit"],
            fmt='o',
            capsize=3,
            label=f"{label} -B data"
        )

        xfit_neg = np.linspace(np.min(res["x_fit"]), np.max(res["x_fit"]), 200)
        yfit_neg = linear_fit(xfit_neg, m_neg, c_neg)

        plt.plot(
            xfit_neg,
            yfit_neg,
            linewidth=2,
            label=f"{label} -B fit"
        )

    results_table.append({
        "Label": label,
        "T_mean (K)": T_mean,

        "slope m +B (V/AT)": m_pos,
        "slope err +B": m_err_pos,
        "intercept c +B (V)": c_pos,
        "intercept err +B": c_err_pos,
        "R_H +B (m^3/C)": R_H_pos,
        "R_H err +B": R_H_err_pos,
        "n +B (m^-3)": n_pos,
        "n err +B": n_err_pos,

        "slope m -B (V/AT)": m_neg,
        "slope err -B": m_err_neg,
        "intercept c -B (V)": c_neg,
        "intercept err -B": c_err_neg,
        "R_H -B (m^3/C)": R_H_neg,
        "R_H err -B": R_H_err_neg,
        "n -B (m^-3)": n_neg,
        "n err -B": n_err_neg
    })

plt.xlabel("B × I")
plt.ylabel("Hall Voltage $V_H$ (V)")
plt.title("Hall Voltage vs $BI$")
plt.grid(True)

plt.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.22),
    ncol=4,
    fontsize=8,
    frameon=True
)

plt.tight_layout(rect=[0, 0.12, 1, 1])
plt.show()

# =========================================================
# PRINT RESULTS
# =========================================================
results_df = pd.DataFrame(results_table)

print("\nFull Hall analysis results:")
print(results_df)

results_df.to_csv("hall_analysis_results.csv", index=False)

# =========================================================
# HELPERS FOR REGIME PLOTS WITH UNCERTAINTY
# =========================================================


def prepare_regime_arrays(T_series, n_series, n_err_series):
    T_vals = T_series.to_numpy(dtype=float)
    n_vals = n_series.to_numpy(dtype=float)
    n_err_vals = n_err_series.to_numpy(dtype=float)

    valid_mask = (
        np.isfinite(T_vals) &
        np.isfinite(n_vals) &
        np.isfinite(n_err_vals) &
        (T_vals > 0) &
        (n_vals > 0) &
        (n_err_vals >= 0)
    )

    T_vals = T_vals[valid_mask]
    n_vals = n_vals[valid_mask]
    n_err_vals = n_err_vals[valid_mask]

    order = np.argsort(T_vals)

    T_vals = T_vals[order]
    n_vals = n_vals[order]
    n_err_vals = n_err_vals[order]

    return T_vals, n_vals, n_err_vals


def log_n_over_T32_with_uncertainty(T_vals, n_vals, n_err_vals):
    """
    y = ln(n / T^(3/2))

    This version only propagates n uncertainty:

        sigma_y = sigma_n / n
    """
    T_vals = np.asarray(T_vals, dtype=float)
    n_vals = np.asarray(n_vals, dtype=float)
    n_err_vals = np.asarray(n_err_vals, dtype=float)

    valid = (
        np.isfinite(T_vals) &
        np.isfinite(n_vals) &
        np.isfinite(n_err_vals) &
        (T_vals > 0) &
        (n_vals > 0) &
        (n_err_vals >= 0)
    )

    T_vals = T_vals[valid]
    n_vals = n_vals[valid]
    n_err_vals = n_err_vals[valid]

    x_1_over_T = 1.0 / T_vals
    x_lnT = np.log(T_vals)

    y = np.log(n_vals / (T_vals ** 1.5))
    y_err = n_err_vals / n_vals

    finite = (
        np.isfinite(x_1_over_T) &
        np.isfinite(x_lnT) &
        np.isfinite(y) &
        np.isfinite(y_err) &
        (y_err > 0)
    )

    return (
        T_vals[finite],
        x_1_over_T[finite],
        x_lnT[finite],
        y[finite],
        y_err[finite]
    )


def log_n_over_T32_with_uncertainty_including_T(
    T_vals,
    n_vals,
    n_err_vals,
    thermocouple_standard="IEC_CLASS_1"
):
    """
    y = ln(n / T^(3/2))
    x = 1/T

    Propagated uncertainty in y:

        sigma_y,n = sigma_n / n
        sigma_y,T = (3/2) sigma_T / T

        sigma_y = sqrt(sigma_y,n^2 + sigma_y,T^2)

    Propagated uncertainty in x:

        sigma_x = sigma_T / T^2
    """
    T_vals = np.asarray(T_vals, dtype=float)
    n_vals = np.asarray(n_vals, dtype=float)
    n_err_vals = np.asarray(n_err_vals, dtype=float)

    T_err_vals = type_t_thermocouple_uncertainty_K(
        T_vals,
        standard=thermocouple_standard
    )

    valid = (
        np.isfinite(T_vals) &
        np.isfinite(T_err_vals) &
        np.isfinite(n_vals) &
        np.isfinite(n_err_vals) &
        (T_vals > 0) &
        (T_err_vals >= 0) &
        (n_vals > 0) &
        (n_err_vals >= 0)
    )

    T_vals = T_vals[valid]
    T_err_vals = T_err_vals[valid]
    n_vals = n_vals[valid]
    n_err_vals = n_err_vals[valid]

    x_1_over_T = 1.0 / T_vals
    x_1_over_T_err = T_err_vals / (T_vals ** 2)

    x_lnT = np.log(T_vals)

    y = np.log(n_vals / (T_vals ** 1.5))

    y_err_from_n = n_err_vals / n_vals
    y_err_from_T = 1.5 * T_err_vals / T_vals

    y_err = np.sqrt(y_err_from_n**2 + y_err_from_T**2)

    finite = (
        np.isfinite(x_1_over_T) &
        np.isfinite(x_1_over_T_err) &
        np.isfinite(x_lnT) &
        np.isfinite(y) &
        np.isfinite(y_err) &
        (y_err > 0)
    )

    return (
        T_vals[finite],
        T_err_vals[finite],
        x_1_over_T[finite],
        x_1_over_T_err[finite],
        x_lnT[finite],
        y[finite],
        y_err[finite]
    )


# =========================================================
# GET +B AND -B ARRAYS
# =========================================================
T_pos_all, n_pos_all, n_err_pos_all = prepare_regime_arrays(
    results_df["T_mean (K)"],
    results_df["n +B (m^-3)"],
    results_df["n err +B"]
)

T_neg_all, n_neg_all, n_err_neg_all = prepare_regime_arrays(
    results_df["T_mean (K)"],
    results_df["n -B (m^-3)"],
    results_df["n err -B"]
)

# =========================================================
# USER-DEFINED REGIME MASKS
# =========================================================
intrinsic_T_min = 150.0
extrinsic_T_min = 70.0
extrinsic_T_max = 148.0

intrinsic_mask_pos = (T_pos_all >= intrinsic_T_min)
extrinsic_mask_pos = (
    (T_pos_all >= extrinsic_T_min) &
    (T_pos_all <= extrinsic_T_max)
)

intrinsic_mask_neg = (T_neg_all >= intrinsic_T_min)
extrinsic_mask_neg = (
    (T_neg_all >= extrinsic_T_min) &
    (T_neg_all <= extrinsic_T_max)
)

# =========================================================
# OVERALL PLOT: +B AND -B TOGETHER FOR REFERENCE
# NO STRAIGHT FIT LINES HERE
# =========================================================
_, x_pos_all, _, y_pos_all, yerr_pos_all = log_n_over_T32_with_uncertainty(
    T_pos_all,
    n_pos_all,
    n_err_pos_all
)

_, x_neg_all, _, y_neg_all, yerr_neg_all = log_n_over_T32_with_uncertainty(
    T_neg_all,
    n_neg_all,
    n_err_neg_all
)

plt.figure(figsize=(8, 6), dpi=150)

plt.errorbar(
    x_pos_all,
    y_pos_all,
    yerr=yerr_pos_all,
    fmt='o',
    capsize=4,
    label="+B all"
)

plt.errorbar(
    x_neg_all,
    y_neg_all,
    yerr=yerr_neg_all,
    fmt='o',
    capsize=4,
    label="-B all"
)

plt.errorbar(
    x_pos_all[intrinsic_mask_pos],
    y_pos_all[intrinsic_mask_pos],
    yerr=yerr_pos_all[intrinsic_mask_pos],
    fmt='s',
    capsize=4,
    label="+B intrinsic"
)

plt.errorbar(
    x_neg_all[intrinsic_mask_neg],
    y_neg_all[intrinsic_mask_neg],
    yerr=yerr_neg_all[intrinsic_mask_neg],
    fmt='s',
    capsize=4,
    label="-B intrinsic"
)

plt.errorbar(
    x_pos_all[extrinsic_mask_pos],
    y_pos_all[extrinsic_mask_pos],
    yerr=yerr_pos_all[extrinsic_mask_pos],
    fmt='^',
    capsize=4,
    label="+B extrinsic"
)

plt.errorbar(
    x_neg_all[extrinsic_mask_neg],
    y_neg_all[extrinsic_mask_neg],
    yerr=yerr_neg_all[extrinsic_mask_neg],
    fmt='^',
    capsize=4,
    label="-B extrinsic"
)

plt.xlabel(r"$1/T$ (K$^{-1}$)")
plt.ylabel(r"$\ln(n/T^{3/2})$")
plt.title(r"Overall: $\ln(n/T^{3/2})$ vs $1/T$")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# =========================================================
# INTRINSIC REGION: +B AND -B
# USES n UNCERTAINTY AND TYPE T THERMOCOUPLE T UNCERTAINTY
# EXTRACTS REDUCED CHI-SQUARED AND Eg
# =========================================================
T_intr_pos = T_pos_all[intrinsic_mask_pos]
n_intr_pos = n_pos_all[intrinsic_mask_pos]
n_err_intr_pos = n_err_pos_all[intrinsic_mask_pos]

T_intr_neg = T_neg_all[intrinsic_mask_neg]
n_intr_neg = n_neg_all[intrinsic_mask_neg]
n_err_intr_neg = n_err_neg_all[intrinsic_mask_neg]

_, T_err_intr_pos, x_intr_pos, xerr_intr_pos, _, y_intr_pos, yerr_intr_pos = (
    log_n_over_T32_with_uncertainty_including_T(
        T_intr_pos,
        n_intr_pos,
        n_err_intr_pos,
        thermocouple_standard=thermocouple_standard
    )
)

_, T_err_intr_neg, x_intr_neg, xerr_intr_neg, _, y_intr_neg, yerr_intr_neg = (
    log_n_over_T32_with_uncertainty_including_T(
        T_intr_neg,
        n_intr_neg,
        n_err_intr_neg,
        thermocouple_standard=thermocouple_standard
    )
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5),
    sharey=True,
    dpi=intrinsic_plot_dpi
)

intrinsic_fit_summary = {}

# -------------------------
# +B intrinsic fit
# -------------------------
if len(x_intr_pos) >= 1:
    axes[0].errorbar(
        x_intr_pos,
        y_intr_pos,
        xerr=xerr_intr_pos,
        yerr=yerr_intr_pos,
        fmt='o',
        capsize=4,
        label="+B intrinsic data"
    )

    if len(x_intr_pos) >= 2:
        a_pos, b_pos, a_err_pos, b_err_pos, chi2_pos, red_chi2_pos = (
            fit_line_with_xyerr_iterative(
                x_intr_pos,
                y_intr_pos,
                yerr_intr_pos,
                xerr=xerr_intr_pos
            )
        )

        Eg_pos, Eg_err_pos = intrinsic_band_gap_from_slope(
            a_pos,
            a_err_pos
        )

        intrinsic_fit_summary["+B"] = {
            "slope": a_pos,
            "slope_err": a_err_pos,
            "intercept": b_pos,
            "intercept_err": b_err_pos,
            "chi2": chi2_pos,
            "reduced_chi2": red_chi2_pos,
            "Eg_eV": Eg_pos,
            "Eg_err_eV": Eg_err_pos
        }

        if np.isfinite(a_pos):
            xfit = np.linspace(np.min(x_intr_pos), np.max(x_intr_pos), 200)
            yfit = weighted_linear(xfit, a_pos, b_pos)

            axes[0].plot(
                xfit,
                yfit,
                label=(
                    fr"slope={a_pos:.3e} $\pm$ {a_err_pos:.1e}" "\n"
                    fr"$\chi^2_\nu$={red_chi2_pos:.3g}" "\n"
                    fr"$E_g$={Eg_pos:.3f} $\pm$ {Eg_err_pos:.3f} eV"
                )
            )

    axes[0].legend(fontsize=8)

else:
    axes[0].text(
        0.5,
        0.5,
        "Not enough +B intrinsic points",
        ha="center",
        va="center",
        transform=axes[0].transAxes
    )

axes[0].set_xlabel(r"$1/T$ (K$^{-1}$)")
axes[0].set_ylabel(r"$\ln(n/T^{3/2})$")
axes[0].set_title("Intrinsic region (+B)")
axes[0].grid(True)

# -------------------------
# -B intrinsic fit
# -------------------------
if len(x_intr_neg) >= 1:
    axes[1].errorbar(
        x_intr_neg,
        y_intr_neg,
        xerr=xerr_intr_neg,
        yerr=yerr_intr_neg,
        fmt='o',
        capsize=4,
        label="-B intrinsic data"
    )

    if len(x_intr_neg) >= 2:
        a_neg, b_neg, a_err_neg, b_err_neg, chi2_neg, red_chi2_neg = (
            fit_line_with_xyerr_iterative(
                x_intr_neg,
                y_intr_neg,
                yerr_intr_neg,
                xerr=xerr_intr_neg
            )
        )

        Eg_neg, Eg_err_neg = intrinsic_band_gap_from_slope(
            a_neg,
            a_err_neg
        )

        intrinsic_fit_summary["-B"] = {
            "slope": a_neg,
            "slope_err": a_err_neg,
            "intercept": b_neg,
            "intercept_err": b_err_neg,
            "chi2": chi2_neg,
            "reduced_chi2": red_chi2_neg,
            "Eg_eV": Eg_neg,
            "Eg_err_eV": Eg_err_neg
        }

        if np.isfinite(a_neg):
            xfit = np.linspace(np.min(x_intr_neg), np.max(x_intr_neg), 200)
            yfit = weighted_linear(xfit, a_neg, b_neg)

            axes[1].plot(
                xfit,
                yfit,
                label=(
                    fr"slope={a_neg:.3e} $\pm$ {a_err_neg:.1e}" "\n"
                    fr"$\chi^2_\nu$={red_chi2_neg:.3g}" "\n"
                    fr"$E_g$={Eg_neg:.3f} $\pm$ {Eg_err_neg:.3f} eV"
                )
            )

    axes[1].legend(fontsize=8)

else:
    axes[1].text(
        0.5,
        0.5,
        "Not enough -B intrinsic points",
        ha="center",
        va="center",
        transform=axes[1].transAxes
    )

axes[1].set_xlabel(r"$1/T$ (K$^{-1}$)")
axes[1].set_title("Intrinsic region (-B)")
axes[1].grid(True)

fig.suptitle(
    rf"Intrinsic regime: $\ln(n/T^{{3/2}})$ vs $1/T$ "
    rf"with Type {thermocouple_type} thermocouple uncertainty"
)

plt.tight_layout()

if save_intrinsic_plot:
    plt.savefig(
        intrinsic_plot_filename,
        dpi=intrinsic_plot_dpi,
        bbox_inches="tight"
    )
    print(f"\nSaved intrinsic regime plot as: {intrinsic_plot_filename}")

plt.show()

intrinsic_summary_df = pd.DataFrame(intrinsic_fit_summary).T

print("\nIntrinsic fit summary:")
print(intrinsic_summary_df)

intrinsic_summary_df.to_csv("intrinsic_fit_summary.csv", index=True)

# =========================================================
# EXTRINSIC REGION: SIDE-BY-SIDE +B AND -B
# USES WEIGHTED FIT WITH y UNCERTAINTIES
# =========================================================
T_ext_pos = T_pos_all[extrinsic_mask_pos]
n_ext_pos = n_pos_all[extrinsic_mask_pos]
n_err_ext_pos = n_err_pos_all[extrinsic_mask_pos]

T_ext_neg = T_neg_all[extrinsic_mask_neg]
n_ext_neg = n_neg_all[extrinsic_mask_neg]
n_err_ext_neg = n_err_neg_all[extrinsic_mask_neg]

_, _, x_ext_pos, y_ext_pos, yerr_ext_pos = log_n_over_T32_with_uncertainty(
    T_ext_pos,
    n_ext_pos,
    n_err_ext_pos
)

_, _, x_ext_neg, y_ext_neg, yerr_ext_neg = log_n_over_T32_with_uncertainty(
    T_ext_neg,
    n_ext_neg,
    n_err_ext_neg
)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, dpi=150)

if len(x_ext_pos) >= 1:
    axes[0].errorbar(
        x_ext_pos,
        y_ext_pos,
        yerr=yerr_ext_pos,
        fmt='o',
        capsize=4,
        label="+B extrinsic data"
    )

    if len(x_ext_pos) >= 2:
        a, b, a_err, b_err = fit_line_with_yerr(
            x_ext_pos,
            y_ext_pos,
            yerr_ext_pos
        )

        if np.isfinite(a):
            xfit = np.linspace(np.min(x_ext_pos), np.max(x_ext_pos), 200)
            yfit = weighted_linear(xfit, a, b)

            axes[0].plot(
                xfit,
                yfit,
                label=fr"fit: y=({a:.3e})x + {b:.3e}"
            )

    axes[0].legend(fontsize=8)

else:
    axes[0].text(
        0.5,
        0.5,
        "Not enough +B extrinsic points",
        ha="center",
        va="center",
        transform=axes[0].transAxes
    )

axes[0].set_xlabel(r"$\ln T$")
axes[0].set_ylabel(r"$\ln(n/T^{3/2})$")
axes[0].set_title("Extrinsic region (+B)")
axes[0].grid(True)

if len(x_ext_neg) >= 1:
    axes[1].errorbar(
        x_ext_neg,
        y_ext_neg,
        yerr=yerr_ext_neg,
        fmt='o',
        capsize=4,
        label="-B extrinsic data"
    )

    if len(x_ext_neg) >= 2:
        a, b, a_err, b_err = fit_line_with_yerr(
            x_ext_neg,
            y_ext_neg,
            yerr_ext_neg
        )

        if np.isfinite(a):
            xfit = np.linspace(np.min(x_ext_neg), np.max(x_ext_neg), 200)
            yfit = weighted_linear(xfit, a, b)

            axes[1].plot(
                xfit,
                yfit,
                label=fr"fit: y=({a:.3e})x + {b:.3e}"
            )

    axes[1].legend(fontsize=8)

else:
    axes[1].text(
        0.5,
        0.5,
        "Not enough -B extrinsic points",
        ha="center",
        va="center",
        transform=axes[1].transAxes
    )

axes[1].set_xlabel(r"$\ln T$")
axes[1].set_title("Extrinsic region (-B)")
axes[1].grid(True)

fig.suptitle(r"Extrinsic regime: $\ln(n/T^{3/2})$ vs $\ln T$")
plt.tight_layout()
plt.show()

# =========================================================
# FINAL PLOT: ln(n / T^(3/2)) vs 1/T FOR +B
# =========================================================
T_vals_pos = results_df["T_mean (K)"].to_numpy(dtype=float)
n_vals_pos = results_df["n +B (m^-3)"].to_numpy(dtype=float)
n_err_vals_pos = results_df["n err +B"].to_numpy(dtype=float)

_, x_arr_pos, _, y_arr_pos, yerr_arr_pos = log_n_over_T32_with_uncertainty(
    T_vals_pos,
    n_vals_pos,
    n_err_vals_pos
)

if len(x_arr_pos) >= 1 and len(y_arr_pos) >= 1:
    plt.figure(figsize=(7, 5), dpi=150)

    plt.errorbar(
        x_arr_pos,
        y_arr_pos,
        yerr=yerr_arr_pos,
        fmt='o',
        capsize=4,
        label="+B Data"
    )

    plt.xlabel(r"$1/T$ (K$^{-1}$)")
    plt.ylabel(r"$\ln(n/T^{3/2})$")
    plt.title(r"$\ln(n_{+B}/T^{3/2})$ vs $1/T$")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

else:
    print("\nNot enough valid +B points for final +B Arrhenius-style plot.")

# =========================================================
# FINAL PLOT: ln(n / T^(3/2)) vs 1/T FOR -B
# =========================================================
T_vals_neg = results_df["T_mean (K)"].to_numpy(dtype=float)
n_vals_neg = results_df["n -B (m^-3)"].to_numpy(dtype=float)
n_err_vals_neg = results_df["n err -B"].to_numpy(dtype=float)

_, x_arr_neg, _, y_arr_neg, yerr_arr_neg = log_n_over_T32_with_uncertainty(
    T_vals_neg,
    n_vals_neg,
    n_err_vals_neg
)

if len(x_arr_neg) >= 1 and len(y_arr_neg) >= 1:
    plt.figure(figsize=(7, 5), dpi=150)

    plt.errorbar(
        x_arr_neg,
        y_arr_neg,
        yerr=yerr_arr_neg,
        fmt='o',
        capsize=4,
        label="-B Data"
    )

    plt.xlabel(r"$1/T$ (K$^{-1}$)")
    plt.ylabel(r"$\ln(n/T^{3/2})$")
    plt.title(r"$\ln(n_{-B}/T^{3/2})$ vs $1/T$")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

else:
    print("\nNot enough valid -B points for final -B Arrhenius-style plot.")

# =========================================================
# TABLES
# =========================================================
pos_table = results_df[
    [
        "Label",
        "T_mean (K)",
        "slope m +B (V/AT)",
        "slope err +B",
        "R_H +B (m^3/C)",
        "R_H err +B",
        "n +B (m^-3)",
        "n err +B"
    ]
]

neg_table = results_df[
    [
        "Label",
        "T_mean (K)",
        "slope m -B (V/AT)",
        "slope err -B",
        "R_H -B (m^3/C)",
        "R_H err -B",
        "n -B (m^-3)",
        "n err -B"
    ]
]

print("\n+B Results:")
print(pos_table)

print("\n-B Results:")
print(neg_table)

pos_table.to_csv("hall_analysis_pos_results.csv", index=False)
neg_table.to_csv("hall_analysis_neg_results.csv", index=False)

# =========================================================
# FINAL n vs T PLOT WITH ERROR BARS
# =========================================================
n_vals_plus = n_vals_pos / 100**3
n_vals_minus = n_vals_neg / 100**3

n_err_vals_plus = n_err_vals_pos / 100**3
n_err_vals_minus = n_err_vals_neg / 100**3

fig, ax = plt.subplots(figsize=(7, 5), dpi=300)

ax.errorbar(
    T_vals_pos,
    n_vals_plus,
    yerr=n_err_vals_plus,
    fmt='o',
    capsize=4,
    label="+B"
)

ax.errorbar(
    T_vals_neg,
    n_vals_minus,
    yerr=n_err_vals_minus,
    fmt='o',
    capsize=4,
    label="-B"
)

ax.set_yscale('log')
ax.set_xlabel("Temperature (K)")
ax.set_ylabel(r"Number density of carriers ($cm^{-3}$)")
ax.grid(True, which='both', alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()

maybe_inspect_temperature()
