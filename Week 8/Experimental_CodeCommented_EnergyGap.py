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
sample_thickness = 850.0e-6  # <-- replace with your sample thickness in metres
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
    "160K": {"BxI_min": -0.025, "BxI_max": 0.025},
    "140K": {"BxI_min": -0.025, "BxI_max": 0.025},
    "130K": {"BxI_min": -0.025, "BxI_max": 0.025},
    "120K": {"BxI_min": -0.025, "BxI_max": 0.025},
    "110K": {"BxI_min": -0.025, "BxI_max": 0.025},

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
    "110K": pd.read_csv("halldata110K.txt", header=None, delimiter=",").to_numpy(),
    "160K": pd.read_csv("halldata160K.txt", header=None, delimiter=",").to_numpy(),
    "220K": pd.read_csv("halldata220K.txt", header=None, delimiter=",").to_numpy(),
    "130K": pd.read_csv("halldata130K.txt", header=None, delimiter=",").to_numpy(),
}

combined_datasets = {
    "77K": datasets["77K"],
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
# OPTIONAL INDIVIDUAL DATASET INSPECTOR
# =========================================================


def get_available_labels():
    """
    Return all currently available labels from datasets and combined_datasets.
    This updates automatically if you add/remove datasets.
    """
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
    """
    Plot one chosen dataset for inspection.

    Parameters
    ----------
    label : str
        Dataset label, e.g. "140K", "77K", "400K", "140K_1"
    source : str
        "auto"     -> prefer combined_datasets, then datasets
        "combined" -> use combined_datasets only
        "raw"      -> use datasets only
    show_time_plot : bool
        If True, also show V_H, B, and T vs time
    save_hall_plot : bool
        If True, save the Hall fit plot
    save_format : str
        File format: "png", "pdf", or "jpg"
    save_filename : str or None
        Output filename without extension
    """

    # -------------------------
    # choose data source
    # -------------------------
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

    # -------------------------
    # extract and clean
    # -------------------------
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

    # apply manual cuts
    time, V_H, I, T, B, BxI = apply_manual_cut(
        label, time, V_H, I, T, B, BxI, manual_cuts
    )

    if len(time) == 0:
        print(f"\nNo data left for {label} after filtering/cuts.")
        return

    # -------------------------
    # summary info
    # -------------------------
    print("\n" + "=" * 60)
    print(f"Inspecting label: {label}")
    print(f"Source used: {source_used}")
    print(f"Points remaining: {len(time)}")
    print(f"Mean T = {np.mean(T):.3f} K")
    print(f"T range = {np.min(T):.3f} to {np.max(T):.3f} K")
    print(f"B range = {np.min(B):.5f} to {np.max(B):.5f} T")
    print(f"BxI range = {np.min(BxI):.5e} to {np.max(BxI):.5e}")
    print("=" * 60)

    # -------------------------
    # diagnostic time plots
    # -------------------------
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

    # -------------------------
    # Hall fit plot
    # -------------------------
    fit_results = fit_positive_negative(B, I, V_H)

    plt.figure(figsize=(8, 6))
    plt.scatter(BxI, V_H, s=14, alpha=0.35, label=f"{label} all data")

    if fit_results["pos"] is not None:
        BxI_pos, V_pos, m_pos, c_pos, m_err_pos, c_err_pos = fit_results["pos"]
        R_H_pos, n_pos = carrier_density_from_slope(m_pos, sample_thickness)

        plt.scatter(BxI_pos, V_pos, s=22, label=f"{label} +B data")
        xfit_pos = np.linspace(np.min(BxI_pos), np.max(BxI_pos), 200)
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
        print(f"  R_H = {R_H_pos:.5e} m^3/C")
        print(f"  n = {n_pos:.5e} m^-3")
    else:
        print(f"\n{label}: not enough +B points to fit.")

    if fit_results["neg"] is not None:
        BxI_neg, V_neg, m_neg, c_neg, m_err_neg, c_err_neg = fit_results["neg"]
        R_H_neg, n_neg = carrier_density_from_slope(m_neg, sample_thickness)

        plt.scatter(BxI_neg, V_neg, s=22, label=f"{label} -B data")
        xfit_neg = np.linspace(np.min(BxI_neg), np.max(BxI_neg), 200)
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
        print(f"  R_H = {R_H_neg:.5e} m^3/C")
        print(f"  n = {n_neg:.5e} m^-3")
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
    """
    Ask the user to choose a dataset label from an automatically updated list,
    then plot it.
    """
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
        "Show time diagnostic plots as well? [Y/n]: ").strip().lower()
    show_time_plot = (time_choice != "n")

    save_choice = input("Save the Hall plot image? [y/N]: ").strip().lower()

    save_hall_plot = save_choice in ["y", "yes"]
    save_format = "png"
    save_filename = None

    if save_hall_plot:
        fmt = input(
            "Choose format [png/pdf/jpg, default=png]: ").strip().lower()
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
    """
    First ask whether the user wants to inspect an individual dataset.
    If yes, launch the selector.
    """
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
results_df.to_csv("hall_analysis_results.csv", index=False)

# =========================================================
# SUMMARY REGIME PLOTS: +B and -B side-by-side
# =========================================================

# -------- helper to prepare clean arrays --------


def prepare_regime_arrays(T_series, n_series):
    T_vals = T_series.to_numpy(dtype=float)
    n_vals = n_series.to_numpy(dtype=float)

    valid_mask = (
        np.isfinite(T_vals) &
        np.isfinite(n_vals) &
        (T_vals > 0) &
        (n_vals > 0)
    )

    T_vals = T_vals[valid_mask]
    n_vals = n_vals[valid_mask]

    order = np.argsort(T_vals)
    T_vals = T_vals[order]
    n_vals = n_vals[order]

    return T_vals, n_vals


# -------- get +B and -B arrays --------
T_pos_all, n_pos_all = prepare_regime_arrays(
    results_df["T_mean (K)"], results_df["n +B (m^-3)"]
)

T_neg_all, n_neg_all = prepare_regime_arrays(
    results_df["T_mean (K)"], results_df["n -B (m^-3)"]
)

# =========================================================
# USER-DEFINED REGIME MASKS
# Adjust these to match your data
# =========================================================
intrinsic_T_min = 150.0
extrinsic_T_min = 70.0
extrinsic_T_max = 148.0

intrinsic_mask_pos = (T_pos_all >= intrinsic_T_min)
extrinsic_mask_pos = (T_pos_all >= extrinsic_T_min) & (
    T_pos_all <= extrinsic_T_max)

intrinsic_mask_neg = (T_neg_all >= intrinsic_T_min)
extrinsic_mask_neg = (T_neg_all >= extrinsic_T_min) & (
    T_neg_all <= extrinsic_T_max)

# =========================================================
# OVERALL PLOT: +B and -B together for reference
# =========================================================
x_pos_all = 1.0 / T_pos_all
y_pos_all = np.log(n_pos_all / (T_pos_all ** 1.5))

x_neg_all = 1.0 / T_neg_all
y_neg_all = np.log(n_neg_all / (T_neg_all ** 1.5))

plt.figure(figsize=(8, 6))
plt.scatter(x_pos_all, y_pos_all, s=55, label="+B all")
plt.scatter(x_neg_all, y_neg_all, s=55, label="-B all")

plt.scatter(x_pos_all[intrinsic_mask_pos], y_pos_all[intrinsic_mask_pos],
            s=80, marker="s", label="+B intrinsic")
plt.scatter(x_neg_all[intrinsic_mask_neg], y_neg_all[intrinsic_mask_neg],
            s=80, marker="s", label="-B intrinsic")

plt.scatter(x_pos_all[extrinsic_mask_pos], y_pos_all[extrinsic_mask_pos],
            s=80, marker="^", label="+B extrinsic")
plt.scatter(x_neg_all[extrinsic_mask_neg], y_neg_all[extrinsic_mask_neg],
            s=80, marker="^", label="-B extrinsic")

plt.xlabel(r"$1/T$ (K$^{-1}$)")
plt.ylabel(r"$\ln(n/T^{3/2})$")
plt.title(r"Overall: $\ln(n/T^{3/2})$ vs $1/T$")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# =========================================================
# INTRINSIC REGION: side-by-side +B and -B
# Plot ln(n/T^(3/2)) vs 1/T
# =========================================================
T_intr_pos = T_pos_all[intrinsic_mask_pos]
n_intr_pos = n_pos_all[intrinsic_mask_pos]
x_intr_pos = 1.0 / T_intr_pos
y_intr_pos = np.log(n_intr_pos / (T_intr_pos ** 1.5))

T_intr_neg = T_neg_all[intrinsic_mask_neg]
n_intr_neg = n_neg_all[intrinsic_mask_neg]
x_intr_neg = 1.0 / T_intr_neg
y_intr_neg = np.log(n_intr_neg / (T_intr_neg ** 1.5))

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

# +B intrinsic
if len(x_intr_pos) >= 2:
    m_intr_pos, c_intr_pos, m_err_intr_pos, c_err_intr_pos = fit_hall_voltage(
        x_intr_pos, y_intr_pos
    )

    xfit = np.linspace(np.min(x_intr_pos), np.max(x_intr_pos), 200)
    yfit = linear_fit(xfit, m_intr_pos, c_intr_pos)

    axes[0].scatter(x_intr_pos, y_intr_pos, s=70, label="+B intrinsic data")
    axes[0].plot(xfit, yfit,
                 label=f"Fit: y = ({m_intr_pos:.3e})x + ({c_intr_pos:.3e})")
    axes[0].legend()

    print("\nIntrinsic-region fit for +B:")
    print(f"slope = {m_intr_pos:.5e} ± {m_err_intr_pos:.5e}")
    print(f"intercept = {c_intr_pos:.5e} ± {c_err_intr_pos:.5e}")
else:
    axes[0].text(0.5, 0.5, "Not enough +B intrinsic points",
                 ha="center", va="center", transform=axes[0].transAxes)

axes[0].set_xlabel(r"$1/T$ (K$^{-1}$)")
axes[0].set_ylabel(r"$\ln(n/T^{3/2})$")
axes[0].set_title("Intrinsic region (+B)")
axes[0].grid(True)

# -B intrinsic
if len(x_intr_neg) >= 2:
    m_intr_neg, c_intr_neg, m_err_intr_neg, c_err_intr_neg = fit_hall_voltage(
        x_intr_neg, y_intr_neg
    )

    xfit = np.linspace(np.min(x_intr_neg), np.max(x_intr_neg), 200)
    yfit = linear_fit(xfit, m_intr_neg, c_intr_neg)

    axes[1].scatter(x_intr_neg, y_intr_neg, s=70, label="-B intrinsic data")
    axes[1].plot(xfit, yfit,
                 label=f"Fit: y = ({m_intr_neg:.3e})x + ({c_intr_neg:.3e})")
    axes[1].legend()

    print("\nIntrinsic-region fit for -B:")
    print(f"slope = {m_intr_neg:.5e} ± {m_err_intr_neg:.5e}")
    print(f"intercept = {c_intr_neg:.5e} ± {c_err_intr_neg:.5e}")
else:
    axes[1].text(0.5, 0.5, "Not enough -B intrinsic points",
                 ha="center", va="center", transform=axes[1].transAxes)

axes[1].set_xlabel(r"$1/T$ (K$^{-1}$)")
axes[1].set_title("Intrinsic region (-B)")
axes[1].grid(True)

fig.suptitle(r"Intrinsic regime: $\ln(n/T^{3/2})$ vs $1/T$")
plt.tight_layout()
plt.show()

# =========================================================
# EXTRINSIC REGION: side-by-side +B and -B
# Plot ln(n/T^(3/2)) vs ln(T)
# =========================================================
T_ext_pos = T_pos_all[extrinsic_mask_pos]
n_ext_pos = n_pos_all[extrinsic_mask_pos]
x_ext_pos = np.log(T_ext_pos)
y_ext_pos = np.log(n_ext_pos / (T_ext_pos ** 1.5))

T_ext_neg = T_neg_all[extrinsic_mask_neg]
n_ext_neg = n_neg_all[extrinsic_mask_neg]
x_ext_neg = np.log(T_ext_neg)
y_ext_neg = np.log(n_ext_neg / (T_ext_neg ** 1.5))

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

# +B extrinsic
if len(x_ext_pos) >= 2:
    m_ext_pos, c_ext_pos, m_err_ext_pos, c_err_ext_pos = fit_hall_voltage(
        x_ext_pos, y_ext_pos
    )

    xfit = np.linspace(np.min(x_ext_pos), np.max(x_ext_pos), 200)
    yfit = linear_fit(xfit, m_ext_pos, c_ext_pos)

    axes[0].scatter(x_ext_pos, y_ext_pos, s=70, label="+B extrinsic data")
    axes[0].plot(xfit, yfit,
                 label=f"Fit: y = ({m_ext_pos:.3e})x + ({c_ext_pos:.3e})")
    axes[0].legend()

    print("\nExtrinsic-region fit for +B:")
    print(f"slope = {m_ext_pos:.5e} ± {m_err_ext_pos:.5e}")
    print(f"intercept = {c_ext_pos:.5e} ± {c_err_ext_pos:.5e}")
else:
    axes[0].text(0.5, 0.5, "Not enough +B extrinsic points",
                 ha="center", va="center", transform=axes[0].transAxes)

axes[0].set_xlabel(r"$\ln T$")
axes[0].set_ylabel(r"$\ln(n/T^{3/2})$")
axes[0].set_title("Extrinsic region (+B)")
axes[0].grid(True)

# -B extrinsic
if len(x_ext_neg) >= 2:
    m_ext_neg, c_ext_neg, m_err_ext_neg, c_err_ext_neg = fit_hall_voltage(
        x_ext_neg, y_ext_neg
    )

    xfit = np.linspace(np.min(x_ext_neg), np.max(x_ext_neg), 200)
    yfit = linear_fit(xfit, m_ext_neg, c_ext_neg)

    axes[1].scatter(x_ext_neg, y_ext_neg, s=70, label="-B extrinsic data")
    axes[1].plot(xfit, yfit,
                 label=f"Fit: y = ({m_ext_neg:.3e})x + ({c_ext_neg:.3e})")
    axes[1].legend()

    print("\nExtrinsic-region fit for -B:")
    print(f"slope = {m_ext_neg:.5e} ± {m_err_ext_neg:.5e}")
    print(f"intercept = {c_ext_neg:.5e} ± {c_err_ext_neg:.5e}")
else:
    axes[1].text(0.5, 0.5, "Not enough -B extrinsic points",
                 ha="center", va="center", transform=axes[1].transAxes)

axes[1].set_xlabel(r"$\ln T$")
axes[1].set_title("Extrinsic region (-B)")
axes[1].grid(True)

fig.suptitle(r"Extrinsic regime: $\ln(n/T^{3/2})$ vs $\ln T$")
plt.tight_layout()
plt.show()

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

plt.scatter(T_vals_pos, n_vals_pos)

maybe_inspect_temperature()
