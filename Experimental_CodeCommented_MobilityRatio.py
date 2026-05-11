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
sample_thickness = 850.0e-6   # sample thickness in metres
sample_width = 5.0e-3        # sample width in metres
contact_spacing = 22.0e-3    # longitudinal contact spacing in metres
e = 1.602176634e-19           # electron charge magnitude in C

# Column index for longitudinal voltage V_long
longitudinal_voltage_col = 3

# For mobility ratio branch choice
assume_electron_mobility_larger = True

# =========================================================
# UNCERTAINTY / AVERAGING / OUTLIER SETTINGS
# =========================================================
bxi_tolerance = 10e-4
b_tolerance = 10e-4
sigma_clip = 3.0
use_sem_for_uncertainty = True   # True -> std/sqrt(N), False -> std
max_outlier_iter = 100
zero_window_keep = 0.05          # keep |B| < this in MR fit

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
    V_long = data[:, longitudinal_voltage_col]
    T = data[:, 6]
    B = data[:, 8]
    BxI = B * I
    return time, V_H, V_long, I, T, B, BxI


# =========================================================
# MANUAL CUT FUNCTION
# =========================================================
def apply_manual_cut(label, time, V_H, V_long, I, T, B, BxI, manual_cuts):
    if label not in manual_cuts:
        return time, V_H, V_long, I, T, B, BxI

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

    return (
        time[keep], V_H[keep], V_long[keep], I[keep],
        T[keep], B[keep], BxI[keep]
    )


# =========================================================
# GENERIC HELPERS
# =========================================================
def linear_fit(x, m, c):
    return m * x + c


def even_quartic_fit(B, a2, a4, c):
    return a2 * B**2 + a4 * B**4 + c


def robust_residual_scale(residuals):
    residuals = np.asarray(residuals, dtype=float)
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


def sigma_clip_mask(y, sigma_clip=3.0, max_iter=5):
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(y)
    keep = finite.copy()

    if np.sum(keep) < 2:
        return keep

    for _ in range(max_iter):
        vals = y[keep]
        scale = robust_residual_scale(vals)
        if not np.isfinite(scale) or scale == 0:
            break

        center = np.median(vals)
        new_keep = finite & (np.abs(y - center) <= sigma_clip * scale)

        if np.array_equal(new_keep, keep):
            keep = new_keep
            break

        keep = new_keep

        if np.sum(keep) < 2:
            break

    return keep


def sigma_clipped_mean_and_uncertainty(y, sigma_clip=3.0, max_iter=5, use_sem=True):
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(y)
    y = y[finite]

    if len(y) == 0:
        return np.nan, np.nan, 0

    keep = sigma_clip_mask(y, sigma_clip=sigma_clip, max_iter=max_iter)
    y_keep = y[keep]

    if len(y_keep) == 0:
        return np.nan, np.nan, 0

    mean_val = np.mean(y_keep)

    if len(y_keep) > 1:
        std = np.std(y_keep, ddof=1)
        unc = std / np.sqrt(len(y_keep)) if use_sem else std
    else:
        unc = np.nan

    return mean_val, unc, len(y_keep)


def inverse_variance_weighted_mean(values, errors):
    values = np.asarray(values, dtype=float)
    errors = np.asarray(errors, dtype=float)

    valid = np.isfinite(values) & np.isfinite(errors) & (errors > 0)
    values_v = values[valid]
    errors_v = errors[valid]

    if len(values_v) == 0:
        values_v = values[np.isfinite(values)]
        if len(values_v) == 0:
            return np.nan, np.nan
        if len(values_v) == 1:
            return values_v[0], np.nan
        return np.mean(values_v), np.std(values_v, ddof=1) / np.sqrt(len(values_v))

    weights = 1.0 / (errors_v**2)
    mean_val = np.sum(weights * values_v) / np.sum(weights)
    mean_err = np.sqrt(1.0 / np.sum(weights))
    return mean_val, mean_err


# =========================================================
# HALL FITTING WITH GROUPED UNCERTAINTIES + OUTLIER REJECTION
# =========================================================
def fit_with_outlier_rejection_linear(x, y, sigma_clip=3.0, max_iter=5):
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

    finite = np.isfinite(BxI) & np.isfinite(
        V_H) & np.isfinite(V_H_unc) & (V_H_unc > 0)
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


def fit_positive_negative(B, I, V_H, x_tolerance=5e-4, sigma_clip=3.0, use_sem=True):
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
            x, y, x_tolerance=x_tolerance, use_sem=use_sem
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

        _, _, _, _, keep = fit_with_outlier_rejection_linear(
            x_avg, y_avg, sigma_clip=sigma_clip, max_iter=max_outlier_iter
        )

        x_fit = x_avg[keep]
        y_fit = y_avg[keep]
        y_unc_fit = y_unc[keep]
        counts_fit = counts[keep]

        if len(x_fit) < 2:
            results[side] = None
            continue

        m, c, m_err, c_err = fit_weighted_hall_voltage(x_fit, y_fit, y_unc_fit)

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
# HALL COEFFICIENT, CARRIER DENSITY, RESISTIVITY, MOBILITY
# =========================================================
def carrier_density_from_slope(m, thickness):
    R_H = m * thickness

    if not np.isfinite(R_H) or np.abs(R_H) == 0:
        return R_H, np.nan

    n = 1.0 / (e * abs(R_H))
    if not np.isfinite(n):
        n = np.nan

    return R_H, n


def carrier_density_with_uncertainty(m, m_err, thickness):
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


def resistivity_values(V_long, I, width, thickness, spacing):
    valid = np.isfinite(V_long) & np.isfinite(I) & (np.abs(I) > 0)

    rho = np.full_like(V_long, np.nan, dtype=float)
    geom = (width * thickness / spacing)
    rho[valid] = (V_long[valid] / I[valid]) * geom
    return rho


def mean_resistivity_with_uncertainty(V_long, I, width, thickness, spacing,
                                      sigma_clip=3.0, max_iter=5, use_sem=True):
    rho_vals = resistivity_values(V_long, I, width, thickness, spacing)
    rho_mean, rho_err, _ = sigma_clipped_mean_and_uncertainty(
        rho_vals, sigma_clip=sigma_clip, max_iter=max_iter, use_sem=use_sem
    )
    return rho_mean, rho_err, rho_vals


def hall_mobility_with_uncertainty(R_H, R_H_err, rho, rho_err):
    if not np.isfinite(R_H) or not np.isfinite(rho) or rho == 0:
        return np.nan, np.nan

    mu_H = abs(R_H) / rho

    if (
        not np.isfinite(R_H_err) or
        not np.isfinite(rho_err) or
        R_H == 0 or rho == 0
    ):
        return mu_H, np.nan

    mu_H_err = abs(mu_H) * np.sqrt((R_H_err / R_H)**2 + (rho_err / rho)**2)

    if not np.isfinite(mu_H_err):
        mu_H_err = np.nan

    return mu_H, mu_H_err


# =========================================================
# MAGNETORESISTANCE WITH B^2 + B^4
# =========================================================
def fit_even_quartic_weighted(B, y, y_unc):
    B = np.asarray(B, dtype=float)
    y = np.asarray(y, dtype=float)
    y_unc = np.asarray(y_unc, dtype=float)

    finite = np.isfinite(B) & np.isfinite(y) & np.isfinite(y_unc) & (y_unc > 0)
    B = B[finite]
    y = y[finite]
    y_unc = y_unc[finite]

    if len(B) < 4:
        return None

    params, cov = curve_fit(
        even_quartic_fit,
        B,
        y,
        sigma=y_unc,
        absolute_sigma=True
    )

    return params, cov


def fit_even_quartic_with_outlier_rejection(B, y, y_unc, sigma_clip=3.0, max_iter=5):
    B = np.asarray(B, dtype=float)
    y = np.asarray(y, dtype=float)
    y_unc = np.asarray(y_unc, dtype=float)

    finite = np.isfinite(B) & np.isfinite(y) & np.isfinite(y_unc) & (y_unc > 0)
    B = B[finite]
    y = y[finite]
    y_unc = y_unc[finite]

    if len(B) < 4:
        return None

    keep = np.ones(len(B), dtype=bool)

    for _ in range(max_iter):
        if np.sum(keep) < 4:
            break

        fit = fit_even_quartic_weighted(B[keep], y[keep], y_unc[keep])
        if fit is None:
            break

        (a2, a4, c), _ = fit
        residuals = y - even_quartic_fit(B, a2, a4, c)
        scale = robust_residual_scale(residuals[keep])

        if not np.isfinite(scale) or scale == 0:
            break

        zero_window = np.abs(B) < zero_window_keep
        new_keep = (np.abs(residuals) <= sigma_clip * scale) | zero_window

        if np.array_equal(new_keep, keep):
            keep = new_keep
            break

        keep = new_keep

    if np.sum(keep) < 4:
        return None

    fit = fit_even_quartic_weighted(B[keep], y[keep], y_unc[keep])
    if fit is None:
        return None

    (a2, a4, c), cov = fit
    return {
        "a2": a2,
        "a4": a4,
        "c": c,
        "cov": cov,
        "keep": keep,
        "B_fit": B[keep],
        "y_fit": y[keep],
        "y_unc_fit": y_unc[keep]
    }


def fit_magnetoresistance_coefficient(
    B, V_long, I, width, thickness, spacing,
    b_tolerance=5e-4, sigma_clip=3.0, use_sem=True
):
    """
    Steps:
    1) Compute rho(B)
    2) Group nearby B values -> mean rho with uncertainty
    3) Weighted even fit rho(B) = a2 B^2 + a4 B^4 + c with outlier rejection
    4) Define:
           rho0 = c
           A2 = a2 / c
           A4 = a4 / c
       so that MR ~ A2 B^2 + A4 B^4
    """
    rho = resistivity_values(V_long, I, width, thickness, spacing)

    valid = np.isfinite(B) & np.isfinite(rho)
    B = np.asarray(B[valid], dtype=float)
    rho = np.asarray(rho[valid], dtype=float)

    if len(B) < 4:
        return None

    B_avg, rho_avg, rho_unc, counts = average_similar_points(
        B, rho, x_tolerance=b_tolerance, use_sem=use_sem
    )

    if len(B_avg) < 4:
        return None

    finite_unc = np.isfinite(rho_unc) & (rho_unc > 0)
    if np.any(finite_unc):
        fallback_unc = np.median(rho_unc[finite_unc])
    else:
        fallback_unc = np.std(rho, ddof=1) if len(rho) > 1 else 1.0

    if not np.isfinite(fallback_unc) or fallback_unc <= 0:
        fallback_unc = 1.0

    rho_unc = np.where(np.isfinite(rho_unc) & (
        rho_unc > 0), rho_unc, fallback_unc)

    fit = fit_even_quartic_with_outlier_rejection(
        B_avg, rho_avg, rho_unc,
        sigma_clip=sigma_clip,
        max_iter=max_outlier_iter
    )

    if fit is None:
        return None

    a2 = fit["a2"]
    a4 = fit["a4"]
    c = fit["c"]
    cov = fit["cov"]
    keep = fit["keep"]

    var_a2 = cov[0, 0]
    var_a4 = cov[1, 1]
    var_c = cov[2, 2]
    cov_a2c = cov[0, 2]
    cov_a4c = cov[1, 2]

    rho0 = c
    rho0_err = np.sqrt(var_c) if np.isfinite(var_c) and var_c >= 0 else np.nan

    if not np.isfinite(rho0) or rho0 == 0:
        A2 = np.nan
        A2_err = np.nan
        A4 = np.nan
        A4_err = np.nan
    else:
        A2 = a2 / rho0
        A4 = a4 / rho0

        if np.isfinite(var_a2) and var_a2 >= 0 and np.isfinite(var_c) and var_c >= 0 and np.isfinite(cov_a2c):
            dA2_da2 = 1.0 / rho0
            dA2_dc = -a2 / (rho0**2)
            var_A2 = (dA2_da2**2) * var_a2 + (dA2_dc**2) * \
                var_c + 2.0 * dA2_da2 * dA2_dc * cov_a2c
            A2_err = np.sqrt(var_A2) if np.isfinite(
                var_A2) and var_A2 >= 0 else np.nan
        else:
            A2_err = np.nan

        if np.isfinite(var_a4) and var_a4 >= 0 and np.isfinite(var_c) and var_c >= 0 and np.isfinite(cov_a4c):
            dA4_da4 = 1.0 / rho0
            dA4_dc = -a4 / (rho0**2)
            var_A4 = (dA4_da4**2) * var_a4 + (dA4_dc**2) * \
                var_c + 2.0 * dA4_da4 * dA4_dc * cov_a4c
            A4_err = np.sqrt(var_A4) if np.isfinite(
                var_A4) and var_A4 >= 0 else np.nan
        else:
            A4_err = np.nan

    return {
        "rho_raw": rho,
        "B_raw": B,
        "B_avg": B_avg,
        "rho_avg": rho_avg,
        "rho_unc": rho_unc,
        "counts": counts,
        "keep": keep,
        "B_used": B_avg[keep],
        "rho_used": rho_avg[keep],
        "rho_unc_used": rho_unc[keep],
        "a2": a2,
        "a4": a4,
        "c": c,
        "rho0_fit": rho0,
        "rho0_fit_err": rho0_err,
        "A2_mr": A2,
        "A2_mr_err": A2_err,
        "A4_mr": A4,
        "A4_mr_err": A4_err,
    }


# =========================================================
# MOBILITY RATIO + UNCERTAINTY
# Uses A2 (quadratic low-field coefficient) from the B^2 + B^4 fit
# =========================================================
def mobility_ratio_from_A_and_muH(A, A_err, mu_H, mu_H_err, assume_b_gt_1=True):
    if not np.isfinite(A) or not np.isfinite(mu_H) or A <= 0 or mu_H <= 0:
        return np.nan, np.nan, np.nan, np.nan

    r = A / (mu_H**2)

    if (
        not np.isfinite(r) or r <= 0 or
        not np.isfinite(A_err) or
        not np.isfinite(mu_H_err)
    ):
        r_err = np.nan
    else:
        r_err = abs(r) * np.sqrt((A_err / A)**2 + (2.0 * mu_H_err / mu_H)**2)

    disc = 4.0 * r + 1.0
    if disc < 0:
        return r, np.nan, r_err, np.nan

    sqrt_disc = np.sqrt(disc)

    b_plus = ((2.0 * r + 1.0) + sqrt_disc) / (2.0 * r)
    b_minus = ((2.0 * r + 1.0) - sqrt_disc) / (2.0 * r)

    if assume_b_gt_1:
        b = max(b_plus, b_minus)
    else:
        b = min(b_plus, b_minus)

    if np.isfinite(r_err) and r_err >= 0:
        dr = 1e-6 * max(abs(r), 1.0)

        r_hi = r + dr
        r_lo = max(r - dr, 1e-12)

        def b_from_r(rr):
            disc_rr = 4.0 * rr + 1.0
            if disc_rr <= 0:
                return np.nan
            sqrt_disc_rr = np.sqrt(disc_rr)
            b_plus_rr = ((2.0 * rr + 1.0) + sqrt_disc_rr) / (2.0 * rr)
            b_minus_rr = ((2.0 * rr + 1.0) - sqrt_disc_rr) / (2.0 * rr)
            return max(b_plus_rr, b_minus_rr) if assume_b_gt_1 else min(b_plus_rr, b_minus_rr)

        b_hi = b_from_r(r_hi)
        b_lo = b_from_r(r_lo)

        if np.isfinite(b_hi) and np.isfinite(b_lo):
            db_dr = (b_hi - b_lo) / (r_hi - r_lo)
            b_err = abs(db_dr) * r_err
        else:
            b_err = np.nan
    else:
        b_err = np.nan

    return r, b, r_err, b_err


def individual_mobility_estimates(mu_H, mu_H_err, b, b_err):
    if (
        not np.isfinite(mu_H) or
        not np.isfinite(b) or
        b == 1
    ):
        return np.nan, np.nan, np.nan, np.nan

    mu_p = mu_H / abs(b - 1.0)
    mu_n = b * mu_p

    if not np.isfinite(mu_H_err) or not np.isfinite(b_err):
        return mu_p, mu_n, np.nan, np.nan

    denom = abs(b - 1.0)
    dmu_p_dmuH = 1.0 / denom
    dmu_p_db = -mu_H / (denom**2)

    mu_p_err = np.sqrt((dmu_p_dmuH * mu_H_err)**2 + (dmu_p_db * b_err)**2)

    dmu_n_dmuH = b / denom
    dmu_n_db = -mu_H / (denom**2)

    mu_n_err = np.sqrt((dmu_n_dmuH * mu_H_err)**2 + (dmu_n_db * b_err)**2)

    return mu_p, mu_n, mu_p_err, mu_n_err


# =========================================================
# ANALYSE ALL TEMPERATURES
# =========================================================
results_table = []

plt.figure(figsize=(8, 6))

for label, data in combined_datasets.items():
    time, V_H, V_long, I, T, B, BxI = extract_columns(data)

    valid_mask = (
        np.isfinite(time) &
        np.isfinite(V_H) &
        np.isfinite(V_long) &
        np.isfinite(I) &
        np.isfinite(T) &
        (T > 0) &
        (T < 500) &
        np.isfinite(B) &
        np.isfinite(BxI)
    )

    time = time[valid_mask]
    V_H = V_H[valid_mask]
    V_long = V_long[valid_mask]
    I = I[valid_mask]
    T = T[valid_mask]
    B = B[valid_mask]
    BxI = BxI[valid_mask]

    time, V_H, V_long, I, T, B, BxI = apply_manual_cut(
        label, time, V_H, V_long, I, T, B, BxI, manual_cuts
    )

    T_mean = np.mean(T) if len(T) > 0 else np.nan

    rho_mean, rho_err, rho_vals = mean_resistivity_with_uncertainty(
        V_long, I, sample_width, sample_thickness, contact_spacing,
        sigma_clip=sigma_clip,
        max_iter=max_outlier_iter,
        use_sem=use_sem_for_uncertainty
    )

    fit_results = fit_positive_negative(
        B, I, V_H,
        x_tolerance=bxi_tolerance,
        sigma_clip=sigma_clip,
        use_sem=use_sem_for_uncertainty
    )

    m_pos = c_pos = m_err_pos = c_err_pos = np.nan
    R_H_pos = R_H_err_pos = n_pos = n_err_pos = np.nan
    mu_pos = mu_pos_err = np.nan

    m_neg = c_neg = m_err_neg = c_err_neg = np.nan
    R_H_neg = R_H_err_neg = n_neg = n_err_neg = np.nan
    mu_neg = mu_neg_err = np.nan

    if fit_results["pos"] is not None:
        res = fit_results["pos"]
        m_pos = res["m"]
        c_pos = res["c"]
        m_err_pos = res["m_err"]
        c_err_pos = res["c_err"]

        R_H_pos, n_pos, R_H_err_pos, n_err_pos = carrier_density_with_uncertainty(
            m_pos, m_err_pos, sample_thickness
        )

        mu_pos, mu_pos_err = hall_mobility_with_uncertainty(
            R_H_pos, R_H_err_pos, rho_mean, rho_err
        )

        plt.errorbar(
            res["x_fit"], res["y_fit"], yerr=res["y_unc_fit"],
            fmt='o', capsize=3, label=f"{label} +B data"
        )
        xfit_pos = np.linspace(np.min(res["x_fit"]), np.max(res["x_fit"]), 200)
        yfit_pos = linear_fit(xfit_pos, m_pos, c_pos)
        plt.plot(xfit_pos, yfit_pos, linewidth=2, label=f"{label} +B fit")

    if fit_results["neg"] is not None:
        res = fit_results["neg"]
        m_neg = res["m"]
        c_neg = res["c"]
        m_err_neg = res["m_err"]
        c_err_neg = res["c_err"]

        R_H_neg, n_neg, R_H_err_neg, n_err_neg = carrier_density_with_uncertainty(
            m_neg, m_err_neg, sample_thickness
        )

        mu_neg, mu_neg_err = hall_mobility_with_uncertainty(
            R_H_neg, R_H_err_neg, rho_mean, rho_err
        )

        plt.errorbar(
            res["x_fit"], res["y_fit"], yerr=res["y_unc_fit"],
            fmt='o', capsize=3, label=f"{label} -B data"
        )
        xfit_neg = np.linspace(np.min(res["x_fit"]), np.max(res["x_fit"]), 200)
        yfit_neg = linear_fit(xfit_neg, m_neg, c_neg)
        plt.plot(xfit_neg, yfit_neg, linewidth=2, label=f"{label} -B fit")

    mu_H_mean, mu_H_mean_err = inverse_variance_weighted_mean(
        np.array([mu_pos, mu_neg], dtype=float),
        np.array([mu_pos_err, mu_neg_err], dtype=float)
    )

    mr_fit = fit_magnetoresistance_coefficient(
        B, V_long, I,
        sample_width, sample_thickness, contact_spacing,
        b_tolerance=b_tolerance,
        sigma_clip=sigma_clip,
        use_sem=use_sem_for_uncertainty
    )

    if mr_fit is not None:
        rho0_fit = mr_fit["rho0_fit"]
        rho0_fit_err = mr_fit["rho0_fit_err"]
        A2_mr = mr_fit["A2_mr"]
        A2_mr_err = mr_fit["A2_mr_err"]
        A4_mr = mr_fit["A4_mr"]
        A4_mr_err = mr_fit["A4_mr_err"]
        a2_fit_mr = mr_fit["a2"]
        a4_fit_mr = mr_fit["a4"]
        c_fit_mr = mr_fit["c"]
    else:
        rho0_fit = rho0_fit_err = A2_mr = A2_mr_err = np.nan
        A4_mr = A4_mr_err = np.nan
        a2_fit_mr = a4_fit_mr = c_fit_mr = np.nan

    # Mobility ratio still uses the quadratic low-field coefficient A2
    r_val, b_ratio, r_err, b_ratio_err = mobility_ratio_from_A_and_muH(
        A2_mr, A2_mr_err, mu_H_mean, mu_H_mean_err,
        assume_b_gt_1=assume_electron_mobility_larger
    )

    mu_p_est, mu_n_est, mu_p_err, mu_n_err = individual_mobility_estimates(
        mu_H_mean, mu_H_mean_err, b_ratio, b_ratio_err
    )

    results_table.append({
        "Label": label,
        "T_mean (K)": T_mean,

        "rho_mean (ohm m)": rho_mean,
        "rho_err (ohm m)": rho_err,

        "slope m +B (V/AT)": m_pos,
        "slope err +B": m_err_pos,
        "intercept c +B (V)": c_pos,
        "intercept err +B": c_err_pos,
        "R_H +B (m^3/C)": R_H_pos,
        "R_H err +B": R_H_err_pos,
        "n +B (m^-3)": n_pos,
        "n err +B": n_err_pos,
        "mu_H +B (m^2/Vs)": mu_pos,
        "mu_H err +B": mu_pos_err,

        "slope m -B (V/AT)": m_neg,
        "slope err -B": m_err_neg,
        "intercept c -B (V)": c_neg,
        "intercept err -B": c_err_neg,
        "R_H -B (m^3/C)": R_H_neg,
        "R_H err -B": R_H_err_neg,
        "n -B (m^-3)": n_neg,
        "n err -B": n_err_neg,
        "mu_H -B (m^2/Vs)": mu_neg,
        "mu_H err -B": mu_neg_err,

        "mu_H mean (m^2/Vs)": mu_H_mean,
        "mu_H mean err (m^2/Vs)": mu_H_mean_err,

        "rho0_fit (ohm m)": rho0_fit,
        "rho0_fit_err (ohm m)": rho0_fit_err,

        "A2_mr (1/T^2)": A2_mr,
        "A2_mr_err (1/T^2)": A2_mr_err,
        "A4_mr (1/T^4)": A4_mr,
        "A4_mr_err (1/T^4)": A4_mr_err,

        "quad_a2_rho(B)": a2_fit_mr,
        "quartic_a4_rho(B)": a4_fit_mr,
        "fit_c_rho(B)": c_fit_mr,

        "r = A2/mu_H^2": r_val,
        "r_err": r_err,
        "mobility_ratio_b = mu_n/mu_p": b_ratio,
        "mobility_ratio_b_err": b_ratio_err,

        "mu_p_est (m^2/Vs)": mu_p_est,
        "mu_p_err (m^2/Vs)": mu_p_err,
        "mu_n_est (m^2/Vs)": mu_n_est,
        "mu_n_err (m^2/Vs)": mu_n_err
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
# RESULTS DATAFRAME
# =========================================================
results_df = pd.DataFrame(results_table)
print(results_df)
results_df.to_csv(
    "hall_analysis_results_with_B2_B4_mobility_ratio.csv", index=False)

# =========================================================
# MAGNETORESISTANCE VS B
# =========================================================
labels = list(combined_datasets.keys())
n = len(labels)

ncols = 2
nrows = int(np.ceil(n / ncols))

fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4.5 * nrows))
axes = np.array(axes).reshape(-1)

for ax, label in zip(axes, labels):
    data = combined_datasets[label]

    time, V_H, V_long, I, T, B, BxI = extract_columns(data)

    valid_mask = (
        np.isfinite(time) &
        np.isfinite(V_H) &
        np.isfinite(V_long) &
        np.isfinite(I) &
        np.isfinite(T) &
        (T > 0) &
        (T < 500) &
        np.isfinite(B) &
        np.isfinite(BxI)
    )

    time = time[valid_mask]
    V_H = V_H[valid_mask]
    V_long = V_long[valid_mask]
    I = I[valid_mask]
    T = T[valid_mask]
    B = B[valid_mask]
    BxI = BxI[valid_mask]

    time, V_H, V_long, I, T, B, BxI = apply_manual_cut(
        label, time, V_H, V_long, I, T, B, BxI, manual_cuts
    )

    mr_fit = fit_magnetoresistance_coefficient(
        B, V_long, I,
        sample_width, sample_thickness, contact_spacing,
        b_tolerance=b_tolerance,
        sigma_clip=sigma_clip,
        use_sem=use_sem_for_uncertainty
    )

    if mr_fit is None:
        ax.set_title(f"{label} (fit failed)")
        ax.grid(True)
        continue

    B_avg = mr_fit["B_avg"]
    rho_avg = mr_fit["rho_avg"]
    rho_unc = mr_fit["rho_unc"]
    keep = mr_fit["keep"]
    rho0_fit = mr_fit["rho0_fit"]

    if not np.isfinite(rho0_fit) or rho0_fit == 0:
        ax.set_title(f"{label} (invalid $\\rho_0$)")
        ax.grid(True)
        continue

    MR_avg = (rho_avg - rho0_fit) / rho0_fit
    MR_unc = rho_unc / abs(rho0_fit)

    ax.errorbar(
        B_avg[keep], MR_avg[keep], yerr=MR_unc[keep],
        fmt='o', capsize=3, alpha=0.9, label="used in fit"
    )

    rejected = ~keep
    if np.any(rejected):
        ax.scatter(
            B_avg[rejected], MR_avg[rejected],
            marker='x', s=50, color='black', label="rejected"
        )

    B_line = np.linspace(np.min(B_avg[keep]), np.max(B_avg[keep]), 400)
    rho_line = even_quartic_fit(
        B_line, mr_fit["a2"], mr_fit["a4"], mr_fit["c"])
    MR_line = (rho_line - rho0_fit) / rho0_fit

    ax.plot(
        B_line,
        MR_line,
        linewidth=2,
        label=r"fit: $A_2B^2 + A_4B^4$"
    )

    ax.set_title(label)
    ax.set_xlabel("Magnetic field $B$ (T)")
    ax.set_ylabel(r"MR $(\rho(B)-\rho_0)/\rho_0$")
    ax.grid(True)
    ax.legend(fontsize=8)

for ax in axes[len(labels):]:
    ax.axis("off")

fig.suptitle(
    "Magnetoresistance vs Magnetic Field with Grouped Weighted B² + B⁴ Fits",
    fontsize=16
)
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig("magnetoresistance_B2_B4_fits_all_temperatures.png", dpi=300)
plt.show()

# =========================================================
# HELPER TO PREPARE CLEAN ARRAYS
# =========================================================


def prepare_arrays(T_series, y_series):
    T_vals = T_series.to_numpy(dtype=float)
    y_vals = y_series.to_numpy(dtype=float)

    valid_mask = (
        np.isfinite(T_vals) &
        np.isfinite(y_vals) &
        (T_vals > 0)
    )

    T_vals = T_vals[valid_mask]
    y_vals = y_vals[valid_mask]

    order = np.argsort(T_vals)
    T_vals = T_vals[order]
    y_vals = y_vals[order]

    return T_vals, y_vals


# =========================================================
# MOBILITY RATIO VS TEMPERATURE
# =========================================================
T_b, b_vals = prepare_arrays(
    results_df["T_mean (K)"],
    results_df["mobility_ratio_b = mu_n/mu_p"]
)

plt.figure(figsize=(8, 6))
plt.scatter(T_b, b_vals, s=70)
plt.plot(T_b, b_vals, linewidth=1.5)
plt.xlabel("Temperature (K)")
plt.ylabel(r"Mobility ratio $b = \mu_n / \mu_p$")
plt.title("Mobility Ratio vs Temperature")
plt.grid(True)
plt.tight_layout()
plt.show()

# =========================================================
# MR COEFFICIENTS VS TEMPERATURE
# =========================================================
T_A2, A2_vals = prepare_arrays(
    results_df["T_mean (K)"],
    results_df["A2_mr (1/T^2)"]
)

plt.figure(figsize=(8, 6))
plt.scatter(T_A2, A2_vals, s=70)
plt.plot(T_A2, A2_vals, linewidth=1.5)
plt.xlabel("Temperature (K)")
plt.ylabel(r"$A_2$ in $\Delta \rho / \rho_0 = A_2 B^2 + A_4 B^4$")
plt.title("Quadratic MR Coefficient vs Temperature")
plt.grid(True)
plt.tight_layout()
plt.show()

T_A4, A4_vals = prepare_arrays(
    results_df["T_mean (K)"],
    results_df["A4_mr (1/T^4)"]
)

plt.figure(figsize=(8, 6))
plt.scatter(T_A4, A4_vals, s=70)
plt.plot(T_A4, A4_vals, linewidth=1.5)
plt.xlabel("Temperature (K)")
plt.ylabel(r"$A_4$ in $\Delta \rho / \rho_0 = A_2 B^2 + A_4 B^4$")
plt.title("Quartic MR Coefficient vs Temperature")
plt.grid(True)
plt.tight_layout()
plt.show()

# =========================================================
# FINAL TABLES
# =========================================================
summary_table = results_df[
    [
        "Label",
        "T_mean (K)",
        "rho_mean (ohm m)",
        "rho_err (ohm m)",
        "R_H +B (m^3/C)",
        "R_H err +B",
        "R_H -B (m^3/C)",
        "R_H err -B",
        "mu_H mean (m^2/Vs)",
        "mu_H mean err (m^2/Vs)",
        "A2_mr (1/T^2)",
        "A2_mr_err (1/T^2)",
        "A4_mr (1/T^4)",
        "A4_mr_err (1/T^4)",
        "r = A2/mu_H^2",
        "r_err",
        "mobility_ratio_b = mu_n/mu_p",
        "mobility_ratio_b_err",
        "mu_p_est (m^2/Vs)",
        "mu_p_err (m^2/Vs)",
        "mu_n_est (m^2/Vs)",
        "mu_n_err (m^2/Vs)"
    ]
]

print("\nSummary results:")
print(summary_table)
