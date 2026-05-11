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
sample_thickness = 750.0e-6   # <-- replace with your sample thickness in metres
e = 1.602176634e-19         # electron charge magnitude in C

# =========================================================
# MANUAL CUTS
# =========================================================
# Add cuts only for datasets you want to modify.
# Any dataset not listed here will be left unchanged.
#
# Available cut keys are:
#   "time_min", "time_max"
#   "T_min", "T_max"
#   "B_min", "B_max"
#   "BxI_min", "BxI_max"
#
# Example:
# manual_cuts = {
#     "140K": {"time_min": 200, "time_max": 2200},
#     "250K": {"B_min": 0.1},
#     "350K": {"T_min": 340, "T_max": 360}
# }
manual_cuts = {
    "140K_1": {"time_min": 300},
    "140K_2": {"time_min": 50},
    "77K": {"time_min": 1743, "BxI_min": -0.025, "BxI_max": 0.025},
    "400K_1": {"time_min": 4000},
    "140K": {"BxI_min": -0.025, "BxI_max": 0.025},
    "120K": {"BxI_min": -0.025, "BxI_max": 0.025},

    # "140K": {"B_min": 0.1},
    # "140K": {"T_min": 130, "T_max": 150},
}

# =========================================================
# LOAD DATA
# =========================================================
datasets = {
    "300K": pd.read_csv("halldata_300K.txt", header=None, delimiter=",").to_numpy(),
    "400K_1": pd.read_csv("halldata_400K_1.txt", header=None, delimiter=",").to_numpy(),
    "400K_2": pd.read_csv("halldata_400K_2.txt", header=None, delimiter=",").to_numpy(),
    "77K": pd.read_csv("halldata_77K.txt", header=None, delimiter=",").to_numpy(),
    "140K_1": pd.read_csv("halldata_140K.txt", header=None, delimiter=",").to_numpy(),
    "140K_2": pd.read_csv("halldata_140K_2.txt", header=None, delimiter=",").to_numpy(),
    "350K": pd.read_csv("halldata350K.txt", header=None, delimiter=",").to_numpy(),
    "250K": pd.read_csv("halldata250K.txt", header=None, delimiter=",").to_numpy(),
    "190K": pd.read_csv("halldata190K.txt", header=None, delimiter=",").to_numpy(),
    "120K": pd.read_csv("halldata120K.txt", header=None, delimiter=",").to_numpy(),
}

combined_datasets = {
    "77K": datasets["77K"],
    "120K": datasets["120K"],
    "140K": np.concatenate((datasets["140K_1"], datasets["140K_2"])),
    "190K": datasets["190K"],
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
# HALL COEFFICIENT AND CARRIER DENSITY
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

    # Apply manual cuts here
    time, V_H, I, T, B, BxI = apply_manual_cut(
        label, time, V_H, I, T, B, BxI, manual_cuts
    )

    T_mean = np.mean(T) if len(T) > 0 else np.nan
    fit_results = fit_positive_negative(B, I, V_H)

    BxI_pos = np.array([])
    V_pos = np.array([])
    m_pos = np.nan
    c_pos = np.nan
    m_err_pos = np.nan
    c_err_pos = np.nan
    R_H_pos = np.nan
    n_pos = np.nan

    BxI_neg = np.array([])
    V_neg = np.array([])
    m_neg = np.nan
    c_neg = np.nan
    m_err_neg = np.nan
    c_err_neg = np.nan
    R_H_neg = np.nan
    n_neg = np.nan

    if fit_results["pos"] is not None:
        BxI_pos, V_pos, m_pos, c_pos, m_err_pos, c_err_pos = fit_results["pos"]
        R_H_pos, n_pos = carrier_density_from_slope(m_pos, sample_thickness)

        plt.scatter(BxI_pos, V_pos, s=12, label=f"{label} +B data")
        xfit_pos = np.linspace(np.min(BxI_pos), np.max(BxI_pos), 200)
        yfit_pos = linear_fit(xfit_pos, m_pos, c_pos)
        plt.plot(xfit_pos, yfit_pos, linewidth=2, label=f"{label} +B fit")

    if fit_results["neg"] is not None:
        BxI_neg, V_neg, m_neg, c_neg, m_err_neg, c_err_neg = fit_results["neg"]
        R_H_neg, n_neg = carrier_density_from_slope(m_neg, sample_thickness)

        plt.scatter(BxI_neg, V_neg, s=12, label=f"{label} -B data")
        xfit_neg = np.linspace(np.min(BxI_neg), np.max(BxI_neg), 200)
        yfit_neg = linear_fit(xfit_neg, m_neg, c_neg)
        plt.plot(xfit_neg, yfit_neg, linewidth=2, label=f"{label} -B fit")

    results_table.append({
        "Label": label,
        "T_mean (K)": T_mean,

        "slope m +B (V/AT)": m_pos,
        "slope err +B": m_err_pos,
        "intercept c +B (V)": c_pos,
        "R_H +B (m^3/C)": R_H_pos,
        "n +B (m^-3)": n_pos,

        "slope m -B (V/AT)": m_neg,
        "slope err -B": m_err_neg,
        "intercept c -B (V)": c_neg,
        "R_H -B (m^3/C)": R_H_neg,
        "n -B (m^-3)": n_neg
    })

plt.xlabel("B × I")
plt.ylabel("Hall Voltage $V_H$ (V)")
plt.title("Hall Voltage vs $B I$")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# =========================================================
# PRINT RESULTS
# =========================================================
results_df = pd.DataFrame(results_table)
print(results_df)
results_df.to_csv("hall_analysis_results.csv", index=False)

# =========================================================
# FINAL PLOT: ln(n / T^(3/2)) vs 1/T   FOR +B
# =========================================================
T_vals_pos = results_df["T_mean (K)"].to_numpy(dtype=float)
n_vals_pos = results_df["n +B (m^-3)"].to_numpy(dtype=float)

valid_mask_pos = (
    np.isfinite(T_vals_pos) &
    np.isfinite(n_vals_pos) &
    (T_vals_pos > 0) &
    (n_vals_pos > 0)
)

T_vals_pos = T_vals_pos[valid_mask_pos]
n_vals_pos = n_vals_pos[valid_mask_pos]

x_arr_pos = 1.0 / T_vals_pos
y_arr_pos = np.log(n_vals_pos / (T_vals_pos ** 1.5))

finite_pos = np.isfinite(x_arr_pos) & np.isfinite(y_arr_pos)
x_arr_pos = x_arr_pos[finite_pos]
y_arr_pos = y_arr_pos[finite_pos]

if len(x_arr_pos) >= 2 and len(y_arr_pos) >= 2:
    m_arr_pos, c_arr_pos, m_arr_err_pos, c_arr_err_pos = fit_hall_voltage(
        x_arr_pos, y_arr_pos)

    plt.figure(figsize=(7, 5))
    plt.scatter(x_arr_pos, y_arr_pos, s=50, label="+B Data")

    xfit_pos = np.linspace(np.min(x_arr_pos), np.max(x_arr_pos), 200)
    yfit_pos = linear_fit(xfit_pos, m_arr_pos, c_arr_pos)
    plt.plot(xfit_pos, yfit_pos,
             label=f"+B Fit: y = ({m_arr_pos:.3e})x + ({c_arr_pos:.3e})")

    plt.xlabel(r"$1/T$ (K$^{-1}$)")
    plt.ylabel(r"$\ln(n/T^{3/2})$")
    plt.title(r"$\ln(n_{+B}/T^{3/2})$ vs $1/T$")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("\nArrhenius-style fit for +B:")
    print(f"slope = {m_arr_pos:.5e} ± {m_arr_err_pos:.5e}")
    print(f"intercept = {c_arr_pos:.5e} ± {c_arr_err_pos:.5e}")
else:
    print("\nNot enough valid +B points for Arrhenius-style fit.")

# =========================================================
# FINAL PLOT: ln(n / T^(3/2)) vs 1/T   FOR -B
# =========================================================
T_vals_neg = results_df["T_mean (K)"].to_numpy(dtype=float)
n_vals_neg = results_df["n -B (m^-3)"].to_numpy(dtype=float)

valid_mask_neg = (
    np.isfinite(T_vals_neg) &
    np.isfinite(n_vals_neg) &
    (T_vals_neg > 0) &
    (n_vals_neg > 0)
)

T_vals_neg = T_vals_neg[valid_mask_neg]
n_vals_neg = n_vals_neg[valid_mask_neg]

x_arr_neg = 1.0 / T_vals_neg
y_arr_neg = np.log(n_vals_neg / (T_vals_neg ** 1.5))

finite_neg = np.isfinite(x_arr_neg) & np.isfinite(y_arr_neg)
x_arr_neg = x_arr_neg[finite_neg]
y_arr_neg = y_arr_neg[finite_neg]

if len(x_arr_neg) >= 2 and len(y_arr_neg) >= 2:
    m_arr_neg, c_arr_neg, m_arr_err_neg, c_arr_err_neg = fit_hall_voltage(
        x_arr_neg, y_arr_neg)

    plt.figure(figsize=(7, 5))
    plt.scatter(x_arr_neg, y_arr_neg, s=50, label="-B Data")

    xfit_neg = np.linspace(np.min(x_arr_neg), np.max(x_arr_neg), 200)
    yfit_neg = linear_fit(xfit_neg, m_arr_neg, c_arr_neg)
    plt.plot(xfit_neg, yfit_neg,
             label=f"-B Fit: y = ({m_arr_neg:.3e})x + ({c_arr_neg:.3e})")

    plt.xlabel(r"$1/T$ (K$^{-1}$)")
    plt.ylabel(r"$\ln(n/T^{3/2})$")
    plt.title(r"$\ln(n_{-B}/T^{3/2})$ vs $1/T$")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("\nArrhenius-style fit for -B:")
    print(f"slope = {m_arr_neg:.5e} ± {m_arr_err_neg:.5e}")
    print(f"intercept = {c_arr_neg:.5e} ± {c_arr_err_neg:.5e}")
else:
    print("\nNot enough valid -B points for Arrhenius-style fit.")

pos_table = results_df[
    ["Label", "T_mean (K)", "slope m +B (V/AT)",
     "R_H +B (m^3/C)", "n +B (m^-3)"]
]

neg_table = results_df[
    ["Label", "T_mean (K)", "slope m -B (V/AT)",
     "R_H -B (m^3/C)", "n -B (m^-3)"]
]

print("\n+B Results:")
print(pos_table)

print("\n-B Results:")
print(neg_table)
