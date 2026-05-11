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
sample_thickness = 850.0e-6
sample_width = 5.0e-3
contact_spacing = 22.0e-3

# Geometry uncertainties.
# Replace these with measured uncertainties if known.
sample_thickness_uncertainty = 0.0
sample_width_uncertainty = 0.0
contact_spacing_uncertainty = 0.0

e = 1.602176634e-19
k_B_eV = 8.617333262145e-5

# =========================================================
# AGILENT / KEYSIGHT 34401A DMM SETTINGS
# =========================================================
# Your photo showed an Agilent 34401A 6.5 digit multimeter.
# DC voltage accuracy is commonly specified approximately as:
#     ±(0.0035% of reading + 0.0005% of range)
#
# Set the range used for the Hall voltage and longitudinal voltage channels.
# If unsure, 1.0 V is a conservative placeholder for small voltages.
dmm_hall_voltage_range = 1.0
dmm_long_voltage_range = 1.0

dmm_percent_reading = 0.0035
dmm_percent_range = 0.0005

# If False, treats the DMM tolerance as a rectangular bound:
#     sigma = tolerance / sqrt(3)
# If True, treats the datasheet tolerance as already being 1-sigma.
treat_dmm_tolerance_as_1sigma = False

# Current uncertainty.
# If current comes from a current source/setpoint with known uncertainty,
# set these. Otherwise leave as zero and current uncertainty is ignored.
current_percent_reading = 0.0
current_absolute_uncertainty = 0.0
treat_current_tolerance_as_1sigma = False

# Magnetic field uncertainty.
# If B comes from a calibrated magnet/probe with known uncertainty, set these.
# Otherwise leave as zero and B uncertainty is estimated only from repeat scatter.
B_percent_reading = 0.0
B_absolute_uncertainty = 0.0
treat_B_tolerance_as_1sigma = False

# =========================================================
# TEMPERATURE UNCERTAINTY SETTINGS
# =========================================================
thermocouple_type = "T"

# Choose one:
# "ASTM_STANDARD", "ASTM_SPECIAL", "IEC_CLASS_1", "IEC_CLASS_2"
thermocouple_standard = "ASTM_STANDARD"

# Manufacturer tolerances are usually limits, not 1-sigma uncertainties.
# If False, tolerance is treated as rectangular-distribution half-width:
#     sigma = tolerance / sqrt(3)
treat_thermocouple_tolerance_as_1sigma = False

use_sem_for_temperature_scatter = True

# =========================================================
# AVERAGING / OUTLIER SETTINGS
# =========================================================
# Average only repeated measurements with the same B and I individually.
# This avoids merging B=0.1, I=0.3 with B=0.3, I=0.1.
B_tolerance = 5e-4
I_tolerance = 5e-4

sigma_clip = 3.0
use_sem_for_uncertainty = True

minimum_hall_voltage_uncertainty = 3e-6
minimum_long_voltage_uncertainty = 3e-6

# =========================================================
# PLOT SETTINGS
# =========================================================
save_mobility_plot = True
mobility_plot_filename = "mobility_vs_temperature.png"

save_loglog_mobility_plot = True
loglog_mobility_plot_filename = "loglog_mobility.png"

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
    "130K": {"T_min": 130, "T_max": 140, "BxI_min": -0.025, "BxI_max": 0.025},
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
    V_long = data[:, 3]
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
        keep &= time >= cut["time_min"]
    if "time_max" in cut:
        keep &= time <= cut["time_max"]

    if "T_min" in cut:
        keep &= T >= cut["T_min"]
    if "T_max" in cut:
        keep &= T <= cut["T_max"]

    if "B_min" in cut:
        keep &= B >= cut["B_min"]
    if "B_max" in cut:
        keep &= B <= cut["B_max"]

    if "I_min" in cut:
        keep &= I >= cut["I_min"]
    if "I_max" in cut:
        keep &= I <= cut["I_max"]

    if "BxI_min" in cut:
        keep &= BxI >= cut["BxI_min"]
    if "BxI_max" in cut:
        keep &= BxI <= cut["BxI_max"]

    print(f"{label}: kept {np.sum(keep)} / {len(time)} points after manual cut")

    return (
        time[keep],
        V_H[keep],
        V_long[keep],
        I[keep],
        T[keep],
        B[keep],
        BxI[keep]
    )

# =========================================================
# BASIC HELPERS
# =========================================================


def linear_fit(x, m, c):
    return m * x + c


def weighted_linear(x, a, b):
    return a * x + b


def robust_residual_scale(residuals):
    residuals = np.asarray(residuals, dtype=float)
    residuals = residuals[np.isfinite(residuals)]

    if len(residuals) == 0:
        return np.nan

    med = np.median(residuals)
    mad = np.median(np.abs(residuals - med))

    if mad == 0:
        if len(residuals) > 1:
            return np.std(residuals, ddof=1)
        return 0.0

    return 1.4826 * mad


def std_or_sem(values, use_sem=True):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) <= 1:
        return np.nan

    std = np.std(values, ddof=1)
    if use_sem:
        return std / np.sqrt(len(values))
    return std

# =========================================================
# INSTRUMENT UNCERTAINTIES
# =========================================================


def convert_tolerance_to_sigma(tolerance, tolerance_as_1sigma=False):
    tolerance = np.asarray(tolerance, dtype=float)

    if tolerance_as_1sigma:
        return tolerance

    return tolerance / np.sqrt(3.0)


def dmm_34401A_voltage_uncertainty(V, voltage_range):
    V = np.asarray(V, dtype=float)

    tolerance = (
        (dmm_percent_reading / 100.0) * np.abs(V) +
        (dmm_percent_range / 100.0) * voltage_range
    )

    return convert_tolerance_to_sigma(
        tolerance,
        tolerance_as_1sigma=treat_dmm_tolerance_as_1sigma
    )


def current_uncertainty(I):
    I = np.asarray(I, dtype=float)

    tolerance = (
        (current_percent_reading / 100.0) * np.abs(I) +
        current_absolute_uncertainty
    )

    return convert_tolerance_to_sigma(
        tolerance,
        tolerance_as_1sigma=treat_current_tolerance_as_1sigma
    )


def B_uncertainty(B):
    B = np.asarray(B, dtype=float)

    tolerance = (
        (B_percent_reading / 100.0) * np.abs(B) +
        B_absolute_uncertainty
    )

    return convert_tolerance_to_sigma(
        tolerance,
        tolerance_as_1sigma=treat_B_tolerance_as_1sigma
    )


def BxI_uncertainty_from_B_I(B, I):
    B = np.asarray(B, dtype=float)
    I = np.asarray(I, dtype=float)

    sigma_B = B_uncertainty(B)
    sigma_I = current_uncertainty(I)

    return np.sqrt((I * sigma_B) ** 2 + (B * sigma_I) ** 2)

# =========================================================
# TEMPERATURE UNCERTAINTY HELPERS
# =========================================================


def type_t_thermocouple_tolerance_K(T_K, standard="IEC_CLASS_1"):
    T_K = np.asarray(T_K, dtype=float)
    T_C = T_K - 273.15
    abs_TC = np.abs(T_C)

    if standard == "ASTM_STANDARD":
        tol_T = np.where(
            T_C >= 0,
            np.maximum(1.0, 0.0075 * abs_TC),
            np.maximum(1.0, 0.015 * abs_TC)
        )

    elif standard == "ASTM_SPECIAL":
        tol_T = np.where(
            T_C >= 0,
            np.maximum(0.5, 0.004 * abs_TC),
            np.maximum(0.5, 0.008 * abs_TC)
        )

    elif standard == "IEC_CLASS_1":
        tol_T = np.where(
            abs_TC <= 125,
            0.5,
            0.004 * abs_TC
        )

    elif standard == "IEC_CLASS_2":
        tol_T = np.where(
            abs_TC <= 133,
            1.0,
            0.0075 * abs_TC
        )

    else:
        raise ValueError("Unknown Type T thermocouple standard.")

    return tol_T


def type_t_thermocouple_uncertainty_K(
    T_K,
    standard="IEC_CLASS_1",
    tolerance_as_1sigma=False
):
    tol = type_t_thermocouple_tolerance_K(T_K, standard=standard)

    return convert_tolerance_to_sigma(
        tol,
        tolerance_as_1sigma=tolerance_as_1sigma
    )


def temperature_mean_and_uncertainty(
    T,
    thermocouple_standard="IEC_CLASS_1",
    tolerance_as_1sigma=False,
    use_sem=True
):
    T = np.asarray(T, dtype=float)
    T = T[np.isfinite(T)]

    if len(T) == 0:
        return np.nan, np.nan

    T_mean = np.mean(T)

    if len(T) > 1:
        scatter_unc = np.std(T, ddof=1)
        if use_sem:
            scatter_unc = scatter_unc / np.sqrt(len(T))
    else:
        scatter_unc = 0.0

    thermo_unc = type_t_thermocouple_uncertainty_K(
        T_mean,
        standard=thermocouple_standard,
        tolerance_as_1sigma=tolerance_as_1sigma
    )

    T_unc = np.sqrt(scatter_unc**2 + thermo_unc**2)

    return T_mean, T_unc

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

    # Corrected unpacking: extract_columns returns 7 values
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

    # Corrected apply_manual_cut call: now includes V_long
    time, V_H, V_long, I, T, B, BxI = apply_manual_cut(
        label,
        time,
        V_H,
        V_long,
        I,
        T,
        B,
        BxI,
        manual_cuts
    )

    if len(time) == 0:
        print(f"\nNo data left for {label} after filtering/cuts.")
        return

    T_mean, T_unc = temperature_mean_and_uncertainty(
        T,
        thermocouple_standard=thermocouple_standard,
        tolerance_as_1sigma=treat_thermocouple_tolerance_as_1sigma,
        use_sem=use_sem_for_temperature_scatter
    )

    print("\n" + "=" * 60)
    print(f"Inspecting label: {label}")
    print(f"Source used: {source_used}")
    print(f"Points remaining: {len(time)}")
    print(f"Mean T = {T_mean:.3f} ± {T_unc:.3f} K")
    print(f"T range = {np.min(T):.3f} to {np.max(T):.3f} K")
    print(f"B range = {np.min(B):.5f} to {np.max(B):.5f} T")
    print(f"I range = {np.min(I):.5e} to {np.max(I):.5e} A")
    print(f"BxI range = {np.min(BxI):.5e} to {np.max(BxI):.5e}")
    print("=" * 60)

    if show_time_plot:
        fig, axes = plt.subplots(4, 1, figsize=(8, 11), sharex=True)

        axes[0].scatter(time, V_H, s=12)
        axes[0].set_ylabel("V_H (V)")
        axes[0].set_title(f"{label}: Hall voltage vs time")
        axes[0].grid(True)

        axes[1].scatter(time, B, s=12)
        axes[1].set_ylabel("B (T)")
        axes[1].set_title(f"{label}: Magnetic field vs time")
        axes[1].grid(True)

        axes[2].scatter(time, I, s=12)
        axes[2].set_ylabel("I (A)")
        axes[2].set_title(f"{label}: Current vs time")
        axes[2].grid(True)

        axes[3].scatter(time, T, s=12)
        axes[3].set_xlabel("time")
        axes[3].set_ylabel("T (K)")
        axes[3].set_title(f"{label}: Temperature vs time")
        axes[3].grid(True)

        plt.tight_layout()
        plt.show()

    fit_results = fit_positive_negative(
        B,
        I,
        V_H,
        B_tolerance=B_tolerance,
        I_tolerance=I_tolerance,
        sigma_clip=sigma_clip,
        use_sem=use_sem_for_uncertainty
    )

    plt.figure(figsize=(8, 6))
    plt.scatter(BxI, V_H, s=14, alpha=0.25, label=f"{label} all raw data")

    for side_key, side_label in [("pos", "+B"), ("neg", "-B")]:
        if fit_results[side_key] is None:
            print(f"\n{label}: not enough {side_label} points to fit.")
            continue

        res = fit_results[side_key]

        x_avg = res["x_avg"]
        y_avg = res["y_avg"]
        x_unc = res["x_unc"]
        y_unc = res["y_unc"]
        keep = res["keep"]

        x_fit_data = res["x_fit"]

        m = res["m"]
        c = res["c"]
        m_err = res["m_err"]
        c_err = res["c_err"]

        R_H, n, R_H_err, n_err = carrier_density_with_uncertainty(
            m,
            m_err,
            sample_thickness,
            sample_thickness_uncertainty
        )

        plt.errorbar(
            x_avg,
            y_avg,
            xerr=x_unc,
            yerr=y_unc,
            fmt='o',
            capsize=3,
            label=f"{label} {side_label} averaged by B,I"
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
                label=f"{label} {side_label} rejected"
            )

        xfit = np.linspace(np.min(x_fit_data), np.max(x_fit_data), 200)
        yfit = linear_fit(xfit, m, c)

        plt.plot(
            xfit,
            yfit,
            linewidth=2,
            label=f"{side_label} fit: m={m:.3e}, c={c:.3e}"
        )

        print(f"\n{label} {side_label} fit:")
        print(f"  averaged points before clipping = {len(x_avg)}")
        print(f"  points kept after clipping = {np.sum(keep)}")
        print(f"  points rejected = {len(x_avg) - np.sum(keep)}")
        print(f"  slope m = {m:.5e} ± {m_err:.5e}")
        print(f"  intercept c = {c:.5e} ± {c_err:.5e}")
        print(f"  chi2 = {res['chi2']:.5g}")
        print(f"  reduced chi2 = {res['reduced_chi2']:.5g}")
        print(f"  R_H = {R_H:.5e} ± {R_H_err:.5e} m^3/C")
        print(f"  n = {n:.5e} ± {n_err:.5e} m^-3")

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
    print("Examples: 140K, 140K_1, 400K")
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

    show_time_plot = time_choice != "n"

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
# GROUPING BY SPECIFIC B AND I COMBINATIONS
# =========================================================


def average_same_B_I_points(
    B,
    I,
    V_H,
    B_tolerance=5e-4,
    I_tolerance=5e-4,
    use_sem=True
):
    B = np.asarray(B, dtype=float)
    I = np.asarray(I, dtype=float)
    V_H = np.asarray(V_H, dtype=float)

    finite = np.isfinite(B) & np.isfinite(I) & np.isfinite(V_H)
    B = B[finite]
    I = I[finite]
    V_H = V_H[finite]

    if len(B) == 0:
        return (
            np.array([]), np.array([]), np.array([]), np.array([]),
            np.array([]), np.array([]), np.array([])
        )

    order = np.lexsort((I, B))
    B = B[order]
    I = I[order]
    V_H = V_H[order]

    groups = []
    current_indices = [0]

    for idx in range(1, len(B)):
        current_B_mean = np.mean(B[current_indices])
        current_I_mean = np.mean(I[current_indices])

        same_B = abs(B[idx] - current_B_mean) <= B_tolerance
        same_I = abs(I[idx] - current_I_mean) <= I_tolerance

        if same_B and same_I:
            current_indices.append(idx)
        else:
            groups.append(current_indices)
            current_indices = [idx]

    groups.append(current_indices)

    B_mean = []
    I_mean = []
    BxI_mean = []
    BxI_unc = []
    V_H_mean = []
    V_H_unc = []
    counts = []

    for inds in groups:
        Bg = B[inds]
        Ig = I[inds]
        Vg = V_H[inds]
        Xg = Bg * Ig

        n = len(inds)

        Bg_mean = np.mean(Bg)
        Ig_mean = np.mean(Ig)
        Xg_mean = np.mean(Xg)
        Vg_mean = np.mean(Vg)

        B_mean.append(Bg_mean)
        I_mean.append(Ig_mean)
        BxI_mean.append(Xg_mean)
        V_H_mean.append(Vg_mean)
        counts.append(n)

        # Repeat scatter.
        if n > 1:
            x_repeat_unc = np.std(Xg, ddof=1)
            y_repeat_unc = np.std(Vg, ddof=1)

            if use_sem:
                x_repeat_unc = x_repeat_unc / np.sqrt(n)
                y_repeat_unc = y_repeat_unc / np.sqrt(n)
        else:
            x_repeat_unc = 0.0
            y_repeat_unc = np.nan

        # Instrument uncertainty.
        x_inst_unc = BxI_uncertainty_from_B_I(Bg_mean, Ig_mean)
        y_inst_unc = dmm_34401A_voltage_uncertainty(
            Vg_mean,
            dmm_hall_voltage_range
        )

        if not np.isfinite(y_repeat_unc):
            y_total_unc = y_inst_unc
        else:
            y_total_unc = np.sqrt(y_repeat_unc**2 + y_inst_unc**2)

        x_total_unc = np.sqrt(x_repeat_unc**2 + x_inst_unc**2)

        BxI_unc.append(x_total_unc)
        V_H_unc.append(y_total_unc)

    return (
        np.array(B_mean),
        np.array(I_mean),
        np.array(BxI_mean),
        np.array(BxI_unc),
        np.array(V_H_mean),
        np.array(V_H_unc),
        np.array(counts)
    )

# =========================================================
# WEIGHTED LINEAR FITS
# =========================================================


def fit_line_with_yerr(x, y, yerr):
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
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    params, cov = curve_fit(
        weighted_linear,
        x,
        y,
        sigma=yerr,
        absolute_sigma=True
    )

    a, b = params
    a_err, b_err = np.sqrt(np.diag(cov))

    residuals = y - weighted_linear(x, a, b)
    chi2 = np.sum((residuals / yerr) ** 2)
    dof = len(x) - 2
    reduced_chi2 = chi2 / dof if dof > 0 else np.nan

    return a, b, a_err, b_err, chi2, reduced_chi2


def fit_line_with_xyerr_iterative(x, y, yerr, xerr=None, max_iter=10):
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


def fit_with_outlier_rejection_xy(
    x,
    y,
    yerr,
    xerr=None,
    sigma_clip=3.0,
    max_iter=5,
    rejection_mode="robust_scatter"
):
    """
    Linear fit with optional outlier rejection.

    rejection_mode options:

        "robust_scatter":
            Reject using the robust scatter of the residuals.
            This is closest to your old code and avoids excessive rejection
            when the formal propagated uncertainties are very small.

        "uncertainty":
            Reject using propagated uncertainty:
                |residual| / sigma_eff <= sigma_clip
            This is stricter and was causing nearly all 130K points to reject.

        "none":
            No rejection. Fits all averaged points.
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
        return (
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.zeros(len(x), dtype=bool)
        )

    if rejection_mode == "none":
        m, c, m_err, c_err, chi2, red_chi2 = fit_line_with_xyerr_iterative(
            x,
            y,
            yerr,
            xerr=xerr
        )

        keep = np.ones(len(x), dtype=bool)

        return m, c, m_err, c_err, chi2, red_chi2, keep

    keep = np.ones(len(x), dtype=bool)

    for _ in range(max_iter):
        if np.sum(keep) < 2:
            break

        m, c, m_err, c_err, _, _ = fit_line_with_xyerr_iterative(
            x[keep],
            y[keep],
            yerr[keep],
            xerr=xerr[keep]
        )

        if not np.isfinite(m):
            break

        residuals = y - linear_fit(x, m, c)

        if rejection_mode == "robust_scatter":
            robust_scale = robust_residual_scale(residuals[keep])

            if not np.isfinite(robust_scale) or robust_scale <= 0:
                break

            new_keep = np.abs(residuals) <= sigma_clip * robust_scale

        elif rejection_mode == "uncertainty":
            sigma_eff = np.sqrt(yerr**2 + (m * xerr)**2)
            new_keep = np.abs(residuals) <= sigma_clip * sigma_eff

            # Safety fallback only if the uncertainty-based rejection
            # would destroy the fit completely.
            if np.sum(new_keep) < 2:
                robust_scale = robust_residual_scale(residuals[keep])

                if np.isfinite(robust_scale) and robust_scale > 0:
                    new_keep = np.abs(residuals) <= sigma_clip * robust_scale
                else:
                    break

        else:
            raise ValueError(
                "rejection_mode must be 'robust_scatter', 'uncertainty', or 'none'."
            )

        if np.sum(new_keep) < 2:
            break

        if np.array_equal(new_keep, keep):
            keep = new_keep
            break

        keep = new_keep

    if np.sum(keep) >= 2:
        m, c, m_err, c_err, chi2, red_chi2 = fit_line_with_xyerr_iterative(
            x[keep],
            y[keep],
            yerr[keep],
            xerr=xerr[keep]
        )
    else:
        m = c = m_err = c_err = chi2 = red_chi2 = np.nan

    return m, c, m_err, c_err, chi2, red_chi2, keep


# =========================================================
# HALL FITTING BY +B AND -B
# =========================================================


def fit_positive_negative(
    B,
    I,
    V_H,
    B_tolerance=5e-4,
    I_tolerance=5e-4,
    sigma_clip=3.0,
    use_sem=True
):
    results = {}

    masks = {
        "pos": (B > 0) & np.isfinite(B) & np.isfinite(I) & np.isfinite(V_H),
        "neg": (B < 0) & np.isfinite(B) & np.isfinite(I) & np.isfinite(V_H),
    }

    for side, mask in masks.items():
        B_side = B[mask].astype(float)
        I_side = I[mask].astype(float)
        V_side = V_H[mask].astype(float)

        finite = np.isfinite(B_side) & np.isfinite(
            I_side) & np.isfinite(V_side)
        B_side = B_side[finite]
        I_side = I_side[finite]
        V_side = V_side[finite]

        if len(B_side) < 2:
            results[side] = None
            continue

        (
            B_avg,
            I_avg,
            x_avg,
            x_unc,
            y_avg,
            y_unc,
            counts
        ) = average_same_B_I_points(
            B_side,
            I_side,
            V_side,
            B_tolerance=B_tolerance,
            I_tolerance=I_tolerance,
            use_sem=use_sem
        )

        if len(x_avg) < 2:
            results[side] = None
            continue

        y_unc = np.where(
            np.isfinite(y_unc) & (y_unc > 0),
            y_unc,
            minimum_hall_voltage_uncertainty
        )

        x_unc = np.where(
            np.isfinite(x_unc) & (x_unc >= 0),
            x_unc,
            0.0
        )

        m, c, m_err, c_err, chi2, red_chi2, keep = fit_with_outlier_rejection_xy(
            x_avg,
            y_avg,
            y_unc,
            xerr=x_unc,
            sigma_clip=sigma_clip,
            rejection_mode="robust_scatter"
        )

        x_fit = x_avg[keep]
        y_fit = y_avg[keep]
        x_unc_fit = x_unc[keep]
        y_unc_fit = y_unc[keep]
        counts_fit = counts[keep]

        if len(x_fit) < 2:
            results[side] = None
            continue

        results[side] = {
            "B_raw": B_side,
            "I_raw": I_side,
            "x_raw": B_side * I_side,
            "y_raw": V_side,

            "B_avg": B_avg,
            "I_avg": I_avg,
            "x_avg": x_avg,
            "x_unc": x_unc,
            "y_avg": y_avg,
            "y_unc": y_unc,
            "counts": counts,
            "keep": keep,

            "x_fit": x_fit,
            "x_unc_fit": x_unc_fit,
            "y_fit": y_fit,
            "y_unc_fit": y_unc_fit,
            "counts_fit": counts_fit,

            "m": m,
            "c": c,
            "m_err": m_err,
            "c_err": c_err,
            "chi2": chi2,
            "reduced_chi2": red_chi2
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


def carrier_density_with_uncertainty(
    m,
    m_err,
    thickness,
    thickness_err=0.0
):
    R_H, n = carrier_density_from_slope(m, thickness)

    if (
        not np.isfinite(m) or
        not np.isfinite(m_err) or
        not np.isfinite(thickness) or
        not np.isfinite(thickness_err) or
        not np.isfinite(R_H) or
        not np.isfinite(n) or
        thickness <= 0 or
        abs(R_H) == 0
    ):
        return R_H, n, np.nan, np.nan

    R_H_err = np.sqrt((thickness * m_err) ** 2 + (m * thickness_err) ** 2)
    n_err = abs(n) * R_H_err / abs(R_H)

    return R_H, n, R_H_err, n_err


def mean_resistivity_with_uncertainty(
    V_long,
    I,
    width,
    thickness,
    spacing,
    width_err=0.0,
    thickness_err=0.0,
    spacing_err=0.0,
    use_sem=True
):
    """
    rho = (V/I) * (width * thickness / spacing)

    This combines:
        1. scatter of rho values
        2. DMM uncertainty in V_long
        3. optional current uncertainty
        4. optional geometry uncertainties
    """
    V_long = np.asarray(V_long, dtype=float)
    I = np.asarray(I, dtype=float)

    valid = (
        np.isfinite(V_long) &
        np.isfinite(I) &
        (np.abs(I) > 0) &
        np.isfinite(width) &
        np.isfinite(thickness) &
        np.isfinite(spacing) &
        (width > 0) &
        (thickness > 0) &
        (spacing > 0)
    )

    V = V_long[valid]
    I_valid = I[valid]

    if len(V) == 0:
        return np.nan, np.nan

    geom_factor = width * thickness / spacing

    R_vals = V / I_valid
    rho_vals = R_vals * geom_factor
    rho_mean = np.mean(rho_vals)

    # Scatter contribution.
    rho_scatter_unc = std_or_sem(rho_vals, use_sem=use_sem)
    if not np.isfinite(rho_scatter_unc):
        rho_scatter_unc = 0.0

    # Instrument contribution for each point.
    sigma_V = dmm_34401A_voltage_uncertainty(V, dmm_long_voltage_range)
    sigma_I = current_uncertainty(I_valid)

    sigma_R = np.sqrt(
        (sigma_V / I_valid) ** 2 +
        ((V * sigma_I) / (I_valid ** 2)) ** 2
    )

    sigma_rho_inst_vals = np.abs(geom_factor) * sigma_R

    if len(sigma_rho_inst_vals) > 1 and use_sem:
        rho_inst_unc = np.sqrt(
            np.sum(sigma_rho_inst_vals**2)) / len(sigma_rho_inst_vals)
    elif len(sigma_rho_inst_vals) > 1:
        rho_inst_unc = np.sqrt(np.mean(sigma_rho_inst_vals**2))
    else:
        rho_inst_unc = sigma_rho_inst_vals[0]

    # Geometry contribution.
    rel_geom_sq = 0.0

    if np.isfinite(width_err) and width_err > 0:
        rel_geom_sq += (width_err / width) ** 2

    if np.isfinite(thickness_err) and thickness_err > 0:
        rel_geom_sq += (thickness_err / thickness) ** 2

    if np.isfinite(spacing_err) and spacing_err > 0:
        rel_geom_sq += (spacing_err / spacing) ** 2

    rho_geom_unc = abs(rho_mean) * np.sqrt(rel_geom_sq)

    rho_err = np.sqrt(
        rho_scatter_unc**2 +
        rho_inst_unc**2 +
        rho_geom_unc**2
    )

    if not np.isfinite(rho_err) or rho_err <= 0:
        rho_err = np.nan

    return rho_mean, rho_err


def hall_mobility_with_uncertainty(R_H, R_H_err, rho, rho_err):
    """
    mu = |R_H| / rho

    Propagation:
        sigma_mu / mu = sqrt((sigma_RH / R_H)^2 + (sigma_rho / rho)^2)
    """
    if (
        not np.isfinite(R_H) or
        not np.isfinite(R_H_err) or
        not np.isfinite(rho) or
        not np.isfinite(rho_err) or
        R_H == 0 or
        rho == 0
    ):
        return np.nan, np.nan

    mu = abs(R_H) / rho

    rel_err = np.sqrt(
        (R_H_err / abs(R_H)) ** 2 +
        (rho_err / abs(rho)) ** 2
    )

    mu_err = abs(mu) * rel_err

    return mu, mu_err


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
        label,
        time,
        V_H,
        V_long,
        I,
        T,
        B,
        BxI,
        manual_cuts
    )

    if len(T) > 0:
        T_mean, T_err = temperature_mean_and_uncertainty(
            T,
            thermocouple_standard=thermocouple_standard,
            tolerance_as_1sigma=treat_thermocouple_tolerance_as_1sigma,
            use_sem=use_sem_for_temperature_scatter
        )
    else:
        T_mean, T_err = np.nan, np.nan

    rho_mean, rho_err = mean_resistivity_with_uncertainty(
        V_long,
        I,
        sample_width,
        sample_thickness,
        contact_spacing,
        width_err=sample_width_uncertainty,
        thickness_err=sample_thickness_uncertainty,
        spacing_err=contact_spacing_uncertainty,
        use_sem=use_sem_for_uncertainty
    )

    fit_results = fit_positive_negative(
        B,
        I,
        V_H,
        B_tolerance=B_tolerance,
        I_tolerance=I_tolerance,
        sigma_clip=sigma_clip,
        use_sem=use_sem_for_uncertainty
    )

    m_pos = np.nan
    c_pos = np.nan
    m_err_pos = np.nan
    c_err_pos = np.nan
    chi2_pos = np.nan
    red_chi2_pos = np.nan
    R_H_pos = np.nan
    R_H_err_pos = np.nan
    n_pos = np.nan
    n_err_pos = np.nan
    mu_pos = np.nan
    mu_err_pos = np.nan

    m_neg = np.nan
    c_neg = np.nan
    m_err_neg = np.nan
    c_err_neg = np.nan
    chi2_neg = np.nan
    red_chi2_neg = np.nan
    R_H_neg = np.nan
    R_H_err_neg = np.nan
    n_neg = np.nan
    n_err_neg = np.nan
    mu_neg = np.nan
    mu_err_neg = np.nan

    if fit_results["pos"] is not None:
        res = fit_results["pos"]

        m_pos = res["m"]
        c_pos = res["c"]
        m_err_pos = res["m_err"]
        c_err_pos = res["c_err"]
        chi2_pos = res["chi2"]
        red_chi2_pos = res["reduced_chi2"]

        R_H_pos, n_pos, R_H_err_pos, n_err_pos = carrier_density_with_uncertainty(
            m_pos,
            m_err_pos,
            sample_thickness,
            sample_thickness_uncertainty
        )

        mu_pos, mu_err_pos = hall_mobility_with_uncertainty(
            R_H_pos,
            R_H_err_pos,
            rho_mean,
            rho_err
        )

        plt.errorbar(
            res["x_fit"],
            res["y_fit"],
            xerr=res["x_unc_fit"],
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
        chi2_neg = res["chi2"]
        red_chi2_neg = res["reduced_chi2"]

        R_H_neg, n_neg, R_H_err_neg, n_err_neg = carrier_density_with_uncertainty(
            m_neg,
            m_err_neg,
            sample_thickness,
            sample_thickness_uncertainty
        )

        mu_neg, mu_err_neg = hall_mobility_with_uncertainty(
            R_H_neg,
            R_H_err_neg,
            rho_mean,
            rho_err
        )

        plt.errorbar(
            res["x_fit"],
            res["y_fit"],
            xerr=res["x_unc_fit"],
            yerr=res["y_unc_fit"],
            fmt='s',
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
        "T err (K)": T_err,
        "rho_mean (ohm m)": rho_mean,
        "rho err (ohm m)": rho_err,

        "slope m +B (V/AT)": m_pos,
        "slope err +B": m_err_pos,
        "intercept c +B (V)": c_pos,
        "intercept err +B": c_err_pos,
        "chi2 +B": chi2_pos,
        "reduced chi2 +B": red_chi2_pos,
        "R_H +B (m^3/C)": R_H_pos,
        "R_H err +B": R_H_err_pos,
        "n +B (m^-3)": n_pos,
        "n err +B": n_err_pos,
        "mu +B (m^2/Vs)": mu_pos,
        "mu err +B": mu_err_pos,

        "slope m -B (V/AT)": m_neg,
        "slope err -B": m_err_neg,
        "intercept c -B (V)": c_neg,
        "intercept err -B": c_err_neg,
        "chi2 -B": chi2_neg,
        "reduced chi2 -B": red_chi2_neg,
        "R_H -B (m^3/C)": R_H_neg,
        "R_H err -B": R_H_err_neg,
        "n -B (m^-3)": n_neg,
        "n err -B": n_err_neg,
        "mu -B (m^2/Vs)": mu_neg,
        "mu err -B": mu_err_neg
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

print("\nFull Hall, resistivity, and mobility results:")
print(results_df)

print("\nReduced chi-squared values:")
for _, row in results_df.iterrows():
    label = row["Label"]
    print(
        f"  {label}: "
        f"+B chi2_nu = {row['reduced chi2 +B']:.6g}, "
        f"-B chi2_nu = {row['reduced chi2 -B']:.6g}"
    )

results_df.to_csv("hall_analysis_results_with_mobility.csv", index=False)

# =========================================================
# HELPER TO PREPARE CLEAN ARRAYS WITH UNCERTAINTIES
# =========================================================


def prepare_arrays_with_uncertainty(T_series, T_err_series, y_series, y_err_series):
    T_vals = T_series.to_numpy(dtype=float)
    T_err_vals = T_err_series.to_numpy(dtype=float)
    y_vals = y_series.to_numpy(dtype=float)
    y_err_vals = y_err_series.to_numpy(dtype=float)

    valid_mask = (
        np.isfinite(T_vals) &
        np.isfinite(T_err_vals) &
        np.isfinite(y_vals) &
        np.isfinite(y_err_vals) &
        (T_vals > 0) &
        (T_err_vals >= 0) &
        (y_vals > 0) &
        (y_err_vals > 0)
    )

    T_vals = T_vals[valid_mask]
    T_err_vals = T_err_vals[valid_mask]
    y_vals = y_vals[valid_mask]
    y_err_vals = y_err_vals[valid_mask]

    order = np.argsort(T_vals)

    T_vals = T_vals[order]
    T_err_vals = T_err_vals[order]
    y_vals = y_vals[order]
    y_err_vals = y_err_vals[order]

    return T_vals, T_err_vals, y_vals, y_err_vals


# =========================================================
# MOBILITY VS TEMPERATURE
# =========================================================
# =========================================================
# MOBILITY VS TEMPERATURE
# Convert m^2/Vs to cm^2/Vs
# =========================================================
T_pos_mu, T_err_pos_mu, mu_pos_all, mu_err_pos_all = prepare_arrays_with_uncertainty(
    results_df["T_mean (K)"],
    results_df["T err (K)"],
    results_df["mu +B (m^2/Vs)"],
    results_df["mu err +B"]
)

T_neg_mu, T_err_neg_mu, mu_neg_all, mu_err_neg_all = prepare_arrays_with_uncertainty(
    results_df["T_mean (K)"],
    results_df["T err (K)"],
    results_df["mu -B (m^2/Vs)"],
    results_df["mu err -B"]
)

# Convert mobility from m^2/Vs to cm^2/Vs
mu_pos_all_cm2 = mu_pos_all * 1e4
mu_err_pos_all_cm2 = mu_err_pos_all * 1e4

mu_neg_all_cm2 = mu_neg_all * 1e4
mu_err_neg_all_cm2 = mu_err_neg_all * 1e4

plt.figure(figsize=(8, 5), dpi=200)

plt.errorbar(
    T_pos_mu,
    mu_pos_all_cm2,
    xerr=T_err_pos_mu,
    yerr=mu_err_pos_all_cm2,
    fmt='o',
    capsize=4,
    color='tab:blue',
    ecolor='tab:blue',
    markerfacecolor='tab:blue',
    markeredgecolor='none',
    label="+B mobility"
)

plt.errorbar(
    T_neg_mu,
    mu_neg_all_cm2,
    xerr=T_err_neg_mu,
    yerr=mu_err_neg_all_cm2,
    fmt='s',
    capsize=4,
    color='tab:orange',
    ecolor='tab:orange',
    markerfacecolor='tab:orange',
    markeredgecolor='none',
    label="-B mobility"
)

plt.plot(T_pos_mu, mu_pos_all_cm2, linewidth=1.5, color='tab:blue')
plt.plot(T_neg_mu, mu_neg_all_cm2, linewidth=1.5, color='tab:orange')

plt.xlabel("Temperature (K)", fontsize=12)
plt.ylabel(r"Hall mobility $\mu$ (cm$^2$/V s)", fontsize=12)
plt.grid(True)
plt.legend()
plt.tight_layout()

if save_mobility_plot:
    plt.savefig(mobility_plot_filename, dpi=300, bbox_inches="tight")
    print(f"\nSaved mobility plot as: {mobility_plot_filename}")

plt.show()

# =========================================================
# LOG-LOG MOBILITY PLOT
# Weighted fit to ln(mu) vs ln(T)
# Includes:
#     xerr = sigma_T / T
#     yerr = sigma_mu / mu
# =========================================================


def prepare_loglog_mobility(T_vals, T_err_vals, mu_vals, mu_err_vals):
    T_vals = np.asarray(T_vals, dtype=float)
    T_err_vals = np.asarray(T_err_vals, dtype=float)
    mu_vals = np.asarray(mu_vals, dtype=float)
    mu_err_vals = np.asarray(mu_err_vals, dtype=float)

    valid = (
        np.isfinite(T_vals) &
        np.isfinite(T_err_vals) &
        np.isfinite(mu_vals) &
        np.isfinite(mu_err_vals) &
        (T_vals > 0) &
        (T_err_vals >= 0) &
        (mu_vals > 0) &
        (mu_err_vals > 0)
    )

    T_vals = T_vals[valid]
    T_err_vals = T_err_vals[valid]
    mu_vals = mu_vals[valid]
    mu_err_vals = mu_err_vals[valid]

    x = np.log(T_vals)
    xerr = T_err_vals / T_vals

    y = np.log(mu_vals)
    yerr = mu_err_vals / mu_vals

    valid_log = (
        np.isfinite(x) &
        np.isfinite(xerr) &
        np.isfinite(y) &
        np.isfinite(yerr) &
        (xerr >= 0) &
        (yerr > 0)
    )

    return x[valid_log], xerr[valid_log], y[valid_log], yerr[valid_log]


x_pos_log, xerr_pos_log, y_pos_log, yerr_pos_log = prepare_loglog_mobility(
    T_pos_mu,
    T_err_pos_mu,
    mu_pos_all,
    mu_err_pos_all
)

x_neg_log, xerr_neg_log, y_neg_log, yerr_neg_log = prepare_loglog_mobility(
    T_neg_mu,
    T_err_neg_mu,
    mu_neg_all,
    mu_err_neg_all
)

fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=200)

mobility_loglog_fit_summary = {}

# +B log-log fit
if len(x_pos_log) >= 1:
    ax.errorbar(
        x_pos_log,
        y_pos_log,
        xerr=xerr_pos_log,
        yerr=yerr_pos_log,
        fmt='o',
        capsize=4,
        color='tab:blue',
        ecolor='tab:blue',
        markerfacecolor='tab:blue',
        markeredgecolor='none',
        label="+B data"
    )

    if len(x_pos_log) >= 2:
        m_pos_log, c_pos_log, m_err_pos_log, c_err_pos_log, chi2_pos_log, red_chi2_pos_log = (
            fit_line_with_xyerr_iterative(
                x_pos_log,
                y_pos_log,
                yerr_pos_log,
                xerr=xerr_pos_log
            )
        )

        mobility_loglog_fit_summary["+B"] = {
            "slope": m_pos_log,
            "slope_err": m_err_pos_log,
            "intercept": c_pos_log,
            "intercept_err": c_err_pos_log,
            "chi2": chi2_pos_log,
            "reduced_chi2": red_chi2_pos_log
        }

        if np.isfinite(m_pos_log):
            xfit = np.linspace(np.min(x_pos_log), np.max(x_pos_log), 200)
            yfit = linear_fit(xfit, m_pos_log, c_pos_log)

            ax.plot(
                xfit,
                yfit,
                linewidth=2,
                color='tab:blue',
                label=fr"+B fit: slope={m_pos_log:.3e} $\pm$ {m_err_pos_log:.1e}"
            )
else:
    print("\nNot enough +B mobility points for log-log plot.")

# -B log-log fit
if len(x_neg_log) >= 1:
    ax.errorbar(
        x_neg_log,
        y_neg_log,
        xerr=xerr_neg_log,
        yerr=yerr_neg_log,
        fmt='s',
        capsize=4,
        color='tab:orange',
        ecolor='tab:orange',
        markerfacecolor='tab:orange',
        markeredgecolor='none',
        label="-B data"
    )

    if len(x_neg_log) >= 2:
        m_neg_log, c_neg_log, m_err_neg_log, c_err_neg_log, chi2_neg_log, red_chi2_neg_log = (
            fit_line_with_xyerr_iterative(
                x_neg_log,
                y_neg_log,
                yerr_neg_log,
                xerr=xerr_neg_log
            )
        )

        mobility_loglog_fit_summary["-B"] = {
            "slope": m_neg_log,
            "slope_err": m_err_neg_log,
            "intercept": c_neg_log,
            "intercept_err": c_err_neg_log,
            "chi2": chi2_neg_log,
            "reduced_chi2": red_chi2_neg_log
        }

        if np.isfinite(m_neg_log):
            xfit = np.linspace(np.min(x_neg_log), np.max(x_neg_log), 200)
            yfit = linear_fit(xfit, m_neg_log, c_neg_log)

            ax.plot(
                xfit,
                yfit,
                linewidth=2,
                color='tab:orange',
                label=fr"-B fit: slope={m_neg_log:.3e} $\pm$ {m_err_neg_log:.1e}"
            )
else:
    print("\nNot enough -B mobility points for log-log plot.")

ax.set_xlabel(r"$\ln T$")
ax.set_ylabel(r"$\ln \mu$")
ax.set_title(r"Log-log Hall mobility: $\ln \mu$ vs $\ln T$")
ax.grid(True)
ax.legend(fontsize=8)

plt.tight_layout()

if save_loglog_mobility_plot:
    plt.savefig(loglog_mobility_plot_filename, dpi=300, bbox_inches="tight")
    print(f"\nSaved log-log mobility plot as: {loglog_mobility_plot_filename}")

plt.show()

mobility_loglog_fit_summary_df = pd.DataFrame(mobility_loglog_fit_summary).T

print("\nLog-log mobility fit summary:")
print(mobility_loglog_fit_summary_df)

print("\nLog-log mobility reduced chi-squared values:")
if "+B" in mobility_loglog_fit_summary:
    print(
        f"  +B reduced chi-squared = {mobility_loglog_fit_summary['+B']['reduced_chi2']:.6g}")
else:
    print("  +B reduced chi-squared = unavailable")

if "-B" in mobility_loglog_fit_summary:
    print(
        f"  -B reduced chi-squared = {mobility_loglog_fit_summary['-B']['reduced_chi2']:.6g}")
else:
    print("  -B reduced chi-squared = unavailable")

mobility_loglog_fit_summary_df.to_csv(
    "mobility_loglog_fit_summary.csv",
    index=True
)

# =========================================================
# FINAL TABLES
# =========================================================
pos_table = results_df[
    [
        "Label",
        "T_mean (K)",
        "T err (K)",
        "rho_mean (ohm m)",
        "rho err (ohm m)",
        "slope m +B (V/AT)",
        "slope err +B",
        "reduced chi2 +B",
        "R_H +B (m^3/C)",
        "R_H err +B",
        "n +B (m^-3)",
        "n err +B",
        "mu +B (m^2/Vs)",
        "mu err +B"
    ]
]

neg_table = results_df[
    [
        "Label",
        "T_mean (K)",
        "T err (K)",
        "rho_mean (ohm m)",
        "rho err (ohm m)",
        "slope m -B (V/AT)",
        "slope err -B",
        "reduced chi2 -B",
        "R_H -B (m^3/C)",
        "R_H err -B",
        "n -B (m^-3)",
        "n err -B",
        "mu -B (m^2/Vs)",
        "mu err -B"
    ]
]

print("\n+B Results:")
print(pos_table)

print("\n-B Results:")
print(neg_table)

pos_table.to_csv("mobility_pos_results.csv", index=False)
neg_table.to_csv("mobility_neg_results.csv", index=False)

maybe_inspect_temperature()
