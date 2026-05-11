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
sample_width = 5.0e-3         # <-- replace with sample width in metres
# <-- replace with longitudinal contact spacing in metres
contact_spacing = 22.0e-3
e = 1.602176634e-19           # electron charge magnitude in C

# IMPORTANT:
# Set this to the correct column index for the longitudinal voltage V
# used to calculate resistance/resistivity.

# =========================================================
# MANUAL CUTS
# =========================================================
manual_cuts = {
    "140K_1": {"time_min": 300},
    "140K_2": {"time_min": 50},
    "90K": {"time_min": 1743, "BxI_min": -0.025, "BxI_max": 0.025},
    "400K_1": {"time_min": 4000},
    "190K": {"BxI_min": -0.025, "BxI_max": 0.025},
    "160K": {"BxI_min": -0.025, "BxI_max": 0.025},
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
    # longitudinal voltage for resistivity
    V_long = data[:, 3]
    I = data[:, 2]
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
# FITTING
# =========================================================


def linear_fit(x, m, c):
    return m * x + c


def fit_hall_voltage(BxI, V_H):
    params, cov = curve_fit(linear_fit, BxI, V_H)
    m, c = params
    m_err, c_err = np.sqrt(np.diag(cov))
    return m, c, m_err, c_err


def fit_positive_negative(B, I, V_H):
    results = {}

    mask_pos = (B > 0) & np.isfinite(B) & np.isfinite(I) & np.isfinite(V_H)
    BxI_pos = B[mask_pos] * I[mask_pos]
    V_pos = V_H[mask_pos]

    finite_pos = np.isfinite(BxI_pos) & np.isfinite(V_pos)
    BxI_pos = BxI_pos[finite_pos]
    V_pos = V_pos[finite_pos]

    if len(BxI_pos) >= 2:
        results["pos"] = (BxI_pos, V_pos, *fit_hall_voltage(BxI_pos, V_pos))
    else:
        results["pos"] = None

    mask_neg = (B < 0) & np.isfinite(B) & np.isfinite(I) & np.isfinite(V_H)
    BxI_neg = B[mask_neg] * I[mask_neg]
    V_neg = V_H[mask_neg]

    finite_neg = np.isfinite(BxI_neg) & np.isfinite(V_neg)
    BxI_neg = BxI_neg[finite_neg]
    V_neg = V_neg[finite_neg]

    if len(BxI_neg) >= 2:
        results["neg"] = (BxI_neg, V_neg, *fit_hall_voltage(BxI_neg, V_neg))
    else:
        results["neg"] = None

    return results

# =========================================================
# HALL COEFFICIENT, CARRIER DENSITY, RESISTIVITY, MOBILITY
# =========================================================


def carrier_density_from_slope(m, thickness):
    """
    From V_H = (R_H / t) * (B I)
    => R_H = m * t
    => n = 1 / (e * |R_H|)
    """
    R_H = m * thickness

    if not np.isfinite(R_H) or np.abs(R_H) == 0:
        return R_H, np.nan

    n = 1.0 / (e * abs(R_H))

    if not np.isfinite(n):
        n = np.nan

    return R_H, n


def mean_resistivity(V_long, I, width, thickness, spacing):
    """
    rho = (V/I) * (A/L) = (V/I) * (width * thickness / spacing)
    """
    valid = (
        np.isfinite(V_long) &
        np.isfinite(I) &
        (np.abs(I) > 0)
    )

    if np.sum(valid) == 0:
        return np.nan

    R_vals = V_long[valid] / I[valid]
    rho_vals = R_vals * (width * thickness / spacing)

    rho_mean = np.mean(rho_vals)
    return rho_mean


def hall_mobility(R_H, rho):
    """
    mu = |R_H| / rho
    """
    if not np.isfinite(R_H) or not np.isfinite(rho) or rho == 0:
        return np.nan
    return abs(R_H) / rho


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
    rho_mean = mean_resistivity(
        V_long, I, sample_width, sample_thickness, contact_spacing
    )

    fit_results = fit_positive_negative(B, I, V_H)

    BxI_pos = np.array([])
    V_pos = np.array([])
    m_pos = np.nan
    c_pos = np.nan
    m_err_pos = np.nan
    c_err_pos = np.nan
    R_H_pos = np.nan
    n_pos = np.nan
    mu_pos = np.nan

    BxI_neg = np.array([])
    V_neg = np.array([])
    m_neg = np.nan
    c_neg = np.nan
    m_err_neg = np.nan
    c_err_neg = np.nan
    R_H_neg = np.nan
    n_neg = np.nan
    mu_neg = np.nan

    if fit_results["pos"] is not None:
        BxI_pos, V_pos, m_pos, c_pos, m_err_pos, c_err_pos = fit_results["pos"]
        R_H_pos, n_pos = carrier_density_from_slope(m_pos, sample_thickness)
        mu_pos = hall_mobility(R_H_pos, rho_mean)

        plt.scatter(BxI_pos, V_pos, s=12, label=f"{label} +B data")
        xfit_pos = np.linspace(np.min(BxI_pos), np.max(BxI_pos), 200)
        yfit_pos = linear_fit(xfit_pos, m_pos, c_pos)
        plt.plot(xfit_pos, yfit_pos, linewidth=2, label=f"{label} +B fit")

    if fit_results["neg"] is not None:
        BxI_neg, V_neg, m_neg, c_neg, m_err_neg, c_err_neg = fit_results["neg"]
        R_H_neg, n_neg = carrier_density_from_slope(m_neg, sample_thickness)
        mu_neg = hall_mobility(R_H_neg, rho_mean)

        plt.scatter(BxI_neg, V_neg, s=12, label=f"{label} -B data")
        xfit_neg = np.linspace(np.min(BxI_neg), np.max(BxI_neg), 200)
        yfit_neg = linear_fit(xfit_neg, m_neg, c_neg)
        plt.plot(xfit_neg, yfit_neg, linewidth=2, label=f"{label} -B fit")

    results_table.append({
        "Label": label,
        "T_mean (K)": T_mean,
        "rho_mean (ohm m)": rho_mean,

        "slope m +B (V/AT)": m_pos,
        "slope err +B": m_err_pos,
        "intercept c +B (V)": c_pos,
        "R_H +B (m^3/C)": R_H_pos,
        "n +B (m^-3)": n_pos,
        "mu +B (m^2/Vs)": mu_pos,

        "slope m -B (V/AT)": m_neg,
        "slope err -B": m_err_neg,
        "intercept c -B (V)": c_neg,
        "R_H -B (m^3/C)": R_H_neg,
        "n -B (m^-3)": n_neg,
        "mu -B (m^2/Vs)": mu_neg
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
print(results_df)
results_df.to_csv("hall_analysis_results_with_mobility.csv", index=False)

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
# MOBILITY VS TEMPERATURE
# =========================================================
T_pos_mu, mu_pos_all = prepare_arrays(
    results_df["T_mean (K)"], results_df["mu +B (m^2/Vs)"]
)

T_neg_mu, mu_neg_all = prepare_arrays(
    results_df["T_mean (K)"], results_df["mu -B (m^2/Vs)"]
)

plt.figure(figsize=(8, 6))
plt.scatter(T_pos_mu, mu_pos_all, s=60, label="+B mobility")
plt.scatter(T_neg_mu, mu_neg_all, s=60, label="-B mobility")
plt.plot(T_pos_mu, mu_pos_all, linewidth=1.5)
plt.plot(T_neg_mu, mu_neg_all, linewidth=1.5)
plt.xlabel("Temperature (K)")
plt.ylabel(r"Hall mobility $\mu$ (m$^2$/V s)")
plt.title("Hall Mobility vs Temperature")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# =========================================================
# OPTIONAL: LOG-LOG MOBILITY PLOTS
# Useful if you want to inspect approximate power-law behaviour
# =========================================================
valid_pos_log = np.isfinite(T_pos_mu) & np.isfinite(
    mu_pos_all) & (mu_pos_all > 0)
valid_neg_log = np.isfinite(T_neg_mu) & np.isfinite(
    mu_neg_all) & (mu_neg_all > 0)

T_pos_log = T_pos_mu[valid_pos_log]
mu_pos_log = mu_pos_all[valid_pos_log]

T_neg_log = T_neg_mu[valid_neg_log]
mu_neg_log = mu_neg_all[valid_neg_log]

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

# +B
if len(T_pos_log) >= 2:
    x_pos = np.log(T_pos_log)
    y_pos = np.log(mu_pos_log)

    m_pos_log, c_pos_log, m_err_pos_log, c_err_pos_log = fit_hall_voltage(
        x_pos, y_pos)

    xfit = np.linspace(np.min(x_pos), np.max(x_pos), 200)
    yfit = linear_fit(xfit, m_pos_log, c_pos_log)

    axes[0].scatter(x_pos, y_pos, s=70, label="+B data")
    axes[0].plot(
        xfit, yfit, label=f"Fit: y = ({m_pos_log:.3e})x + ({c_pos_log:.3e})")
    axes[0].legend()

    print("\nLog-log mobility fit for +B:")
    print(f"slope = {m_pos_log:.5e} ± {m_err_pos_log:.5e}")
    print(f"intercept = {c_pos_log:.5e} ± {c_err_pos_log:.5e}")
else:
    axes[0].text(0.5, 0.5, "Not enough +B mobility points",
                 ha="center", va="center", transform=axes[0].transAxes)

axes[0].set_xlabel(r"$\ln T$")
axes[0].set_ylabel(r"$\ln \mu$")
axes[0].set_title("+B mobility")
axes[0].grid(True)

# -B
if len(T_neg_log) >= 2:
    x_neg = np.log(T_neg_log)
    y_neg = np.log(mu_neg_log)

    m_neg_log, c_neg_log, m_err_neg_log, c_err_neg_log = fit_hall_voltage(
        x_neg, y_neg)

    xfit = np.linspace(np.min(x_neg), np.max(x_neg), 200)
    yfit = linear_fit(xfit, m_neg_log, c_neg_log)

    axes[1].scatter(x_neg, y_neg, s=70, label="-B data")
    axes[1].plot(
        xfit, yfit, label=f"Fit: y = ({m_neg_log:.3e})x + ({c_neg_log:.3e})")
    axes[1].legend()

    print("\nLog-log mobility fit for -B:")
    print(f"slope = {m_neg_log:.5e} ± {m_err_neg_log:.5e}")
    print(f"intercept = {c_neg_log:.5e} ± {c_err_neg_log:.5e}")
else:
    axes[1].text(0.5, 0.5, "Not enough -B mobility points",
                 ha="center", va="center", transform=axes[1].transAxes)

axes[1].set_xlabel(r"$\ln T$")
axes[1].set_title("-B mobility")
axes[1].grid(True)

fig.suptitle(r"Log-Log Hall Mobility Plots")
plt.tight_layout()
plt.show()

# =========================================================
# FINAL TABLES
# =========================================================
pos_table = results_df[
    ["Label", "T_mean (K)", "rho_mean (ohm m)", "slope m +B (V/AT)",
     "R_H +B (m^3/C)", "n +B (m^-3)", "mu +B (m^2/Vs)"]
]

neg_table = results_df[
    ["Label", "T_mean (K)", "rho_mean (ohm m)", "slope m -B (V/AT)",
     "R_H -B (m^3/C)", "n -B (m^-3)", "mu -B (m^2/Vs)"]
]

print("\n+B Results:")
print(pos_table)

print("\n-B Results:")
print(neg_table)
