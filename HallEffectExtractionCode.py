# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ===========================
# Extraction code
# ===========================

extractionRoom = pd.read_csv('halldata_300K.txt', header=None, delimiter=",")
extraction400K_1 = pd.read_csv(
    'halldata_400K_1.txt', header=None, delimiter=",")
extraction400K_2 = pd.read_csv(
    'halldata_400K_2.txt', header=None, delimiter=",")
extraction77K = pd.read_csv('halldata_77K.txt', header=None, delimiter=",")
extraction140K = pd.read_csv('halldata_140K.txt', header=None, delimiter=",")
extraction140K_2 = pd.read_csv(
    'halldata_140K_2.txt', header=None, delimiter=",")
extraction250K_1 = pd.read_csv(
    "halldata250K_1.txt", header=None, delimiter=",")
extraction250K_2 = pd.read_csv(
    "halldata250K.txt", header=None, delimiter=",")
extraction120K = pd.read_csv(
    "halldata120K.txt", header=None, delimiter=",")

hall_dataRoom = np.array(extractionRoom)
hall_data400K_1 = np.array(extraction400K_1)
hall_data400K_2 = np.array(extraction400K_2)
hall_data400K = np.concatenate((hall_data400K_1, hall_data400K_2))

hall_data77K = np.array(extraction77K)

hall_data140K = np.array(extraction140K)
hall_data140K_2 = np.array(extraction140K_2)
hall_data140K_all = np.concatenate((hall_data140K, hall_data140K_2))

hall_data250K_1 = np.array(extraction250K_1)
hall_data250K_2 = np.array(extraction250K_2)
hall_data250K = np.concatenate((hall_data250K_1, hall_data250K_2))

hall_data120K = np.array(extraction120K)


hall_data_all = np.concatenate((hall_dataRoom, hall_data400K, hall_data77K))

hall_data = hall_data140K_all

#hall_data_all = np.array(extraction)

#hall_data_cut = hall_data[hall_data[:, 0] <= 6600]


hall_data_cut = hall_data

time = hall_data_cut[:, 0]
hall_voltage = hall_data_cut[:, 1]
sample_temp = hall_data_cut[:, 6]
voltage = hall_data_cut[:, 3]

magnetic_field = hall_data_cut[:, 8]
current = hall_data_cut[:, 2]

BIcrossproduct = magnetic_field * current


voltage_uncertainty = 0.0011
#voltage_uncertainty = 0.01

sample_temp_all = hall_data_all[:, 6]
hall_voltage_all = hall_data_all[:, 1]


def hall_voltage_against_bxi(dataset):
    '''


    Parameters
    ----------
    v_H : TYPE
        DESCRIPTION.
    B_field : TYPE
        DESCRIPTION.
    I : TYPE
        DESCRIPTION.

    Returns
    -------
    None.

    '''
    set_of_data = dataset

    v_H = set_of_data[:, 1]
    B_field = set_of_data[:, 8]
    I = set_of_data[:, 2]
    T_sample = set_of_data[:, 6]

    BxI = B_field * I
    return v_H, BxI, T_sample


hall_voltageRoom, BIcrossproductRoom, sample_tempRoom = hall_voltage_against_bxi(
    hall_dataRoom)

hall_voltage400K, BIcrossproduct400K, sample_temp400K = hall_voltage_against_bxi(
    hall_data400K)

hall_voltage77K, BIcrossproduct77K, sample_temp77K = hall_voltage_against_bxi(
    hall_data77K)

hall_voltage140K, BIcrossproduct140K, sample_temp140K = hall_voltage_against_bxi(
    hall_data140K)

# ===========================
# CLEAN R VS T EXTRACTION
# ===========================


def resistance_vs_temperature(dataset):
    """
    Extracts temperature and resistance from one dataset, applies
    basic cleaning cuts, and returns matched arrays for plotting R vs T.
    """
    data = dataset

    T_sample = data[:, 6]
    V_long = data[:, 3]
    I = data[:, 2]

    # avoid divide-by-zero and bad points
    valid = (
        np.isfinite(T_sample) &
        np.isfinite(V_long) &
        np.isfinite(I) &
        (T_sample > 0) &
        (T_sample < 450) &
        (np.abs(I) > 1e-8)
    )

    T_sample = T_sample[valid]
    V_long = V_long[valid]
    I = I[valid]

    R = V_long / I

    # keep only finite, positive resistances
    keep = np.isfinite(R) & (R > 0)

    T_clean = T_sample[keep]
    R_clean = R[keep]

    # sort by temperature for neat plotting
    order = np.argsort(T_clean)
    T_clean = T_clean[order]
    R_clean = R_clean[order]

    return T_clean, R_clean


# Extract clean T and R for each dataset
sample_tempRoom, resistanceRoom = resistance_vs_temperature(hall_dataRoom)
sample_temp400K, resistance400K = resistance_vs_temperature(hall_data400K)
sample_temp77K, resistance77K = resistance_vs_temperature(hall_data77K)
sample_temp140K, resistance140K = resistance_vs_temperature(hall_data140K_all)
sample_temp250K, resistance250K = resistance_vs_temperature(hall_data250K)
sample_temp120K, resistance120K = resistance_vs_temperature(hall_data120K)

# ===========================
# CLEAN RESISTANCE VS TEMPERATURE PLOT
# ===========================


def remove_resistance_outliers(T, R, nsigma=3.0):
    """
    Remove large resistance outliers using a robust MAD-based cut.
    """
    T = np.asarray(T, dtype=float)
    R = np.asarray(R, dtype=float)

    valid = np.isfinite(T) & np.isfinite(R)
    T = T[valid]
    R = R[valid]

    if len(R) < 5:
        return T, R

    median_R = np.median(R)
    mad = np.median(np.abs(R - median_R))

    if mad == 0:
        keep = np.abs(R - median_R) < nsigma * \
            np.std(R) if np.std(R) > 0 else np.ones_like(R, dtype=bool)
    else:
        robust_sigma = 1.4826 * mad
        keep = np.abs(R - median_R) < nsigma * robust_sigma

    return T[keep], R[keep]


def bin_temperature_data(T, R, bin_width=2.0):
    """
    Bin resistance by temperature and return bin centers, mean R, and std error.
    """
    T = np.asarray(T, dtype=float)
    R = np.asarray(R, dtype=float)

    valid = np.isfinite(T) & np.isfinite(R)
    T = T[valid]
    R = R[valid]

    if len(T) == 0:
        return np.array([]), np.array([]), np.array([])

    Tmin = np.min(T)
    Tmax = np.max(T)
    bins = np.arange(Tmin, Tmax + bin_width, bin_width)

    T_centers = []
    R_means = []
    R_errs = []

    for i in range(len(bins) - 1):
        if i < len(bins) - 2:
            mask = (T >= bins[i]) & (T < bins[i + 1])
        else:
            mask = (T >= bins[i]) & (T <= bins[i + 1])

        if np.sum(mask) > 0:
            T_centers.append(np.mean(T[mask]))
            R_means.append(np.mean(R[mask]))

            if np.sum(mask) > 1:
                R_errs.append(np.std(R[mask], ddof=1) / np.sqrt(np.sum(mask)))
            else:
                R_errs.append(0.0)

    return np.array(T_centers), np.array(R_means), np.array(R_errs)


datasets_RT = {
    "77 K": (sample_temp77K, resistance77K),
    "120 K": (sample_temp120K, resistance120K),
    "140 K": (sample_temp140K, resistance140K),
    "250 K": (sample_temp250K, resistance250K),
    "300 K": (sample_tempRoom, resistanceRoom),
    "400 K": (sample_temp400K, resistance400K),
}

plt.figure(figsize=(9, 6))

for label, (T, R) in datasets_RT.items():
    # remove outliers first
    T_clean, R_clean = remove_resistance_outliers(T, R, nsigma=3.0)

    # raw scatter in background
    plt.scatter(T_clean, R_clean, s=10, alpha=0.25)

    # binned mean + error bars
    T_bin, R_bin, R_err = bin_temperature_data(T_clean, R_clean, bin_width=2.0)

    if len(T_bin) > 0:
        plt.errorbar(
            T_bin, R_bin, yerr=R_err,
            marker='o', markersize=4, linewidth=1.5,
            capsize=2, label=label
        )

plt.xlabel("Sample Temperature (K)")
plt.ylabel("Resistance (Ω)")
plt.title("Resistance vs Temperature")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ===========================
# Saving code to file
# ===========================

#A = np.unique(BIcrossproduct)
# print(A)


data_save = pd.DataFrame({
    "BxI": BIcrossproduct,
    "V_H": hall_voltage,
    "Uncertainty in V_H": voltage_uncertainty
})

data_save.to_csv("V_HAgainstBxIRoom.csv", index=False)

data_save = pd.DataFrame({
    "Sample Temperature (K)": sample_temp_all,
    "V_H": hall_voltage_all,
    "Uncertainty in V_H": voltage_uncertainty
})

data_save.to_csv("V_HAgainstSampleTemp.csv", index=False)

# ===========================
# Doing Least Squares Fit
# ===========================


def linear_fit(x, m, c):
    '''


    Parameters
    ----------
    x : TYPE
        DESCRIPTION.
    m : TYPE
        DESCRIPTION.
    c : TYPE
        DESCRIPTION.

    Returns
    -------
    None.

    '''

    return m*x + c


def fit_B_positive_negative(B, I, V, min_points=2, atol=1e-2):
    """
    Separates data into +B and -B, computes BxI, fits each independently.

    Returns:
        (BxI_pos, V_pos, params_pos), (BxI_neg, V_neg, params_neg)
    """
    # Positive B
    mask_pos = B > 0
    BxI_pos = B[mask_pos] * I[mask_pos]
    V_pos = V[mask_pos]

    if np.sum(mask_pos) >= min_points:
        params_pos, cov_pos = curve_fit(linear_fit, BxI_pos, V_pos)
    else:
        params_pos = None

    # Negative B
    mask_neg = B < 0
    BxI_neg = B[mask_neg] * I[mask_neg]
    V_neg = V[mask_neg]

    if np.sum(mask_neg) >= min_points:
        params_neg, cov_neg = curve_fit(linear_fit, BxI_neg, V_neg)
    else:
        params_neg = None

    return (BxI_pos, V_pos, params_pos), (BxI_neg, V_neg, params_neg)


# Run the fitting function
(pos_data, neg_data) = fit_B_positive_negative(
    magnetic_field, current, hall_voltage)
BxI_pos, V_pos, params_pos = pos_data
BxI_neg, V_neg, params_neg = neg_data

# Plot
plt.figure(figsize=(8, 5))

# +B data
plt.scatter(BxI_pos, V_pos, color='blue', label='+B data')
if params_pos is not None:
    B_fit_pos = np.linspace(min(BxI_pos), max(BxI_pos), 200)
    plt.plot(B_fit_pos, linear_fit(
        B_fit_pos, *params_pos), 'b--', label='+B fit')

# -B data
plt.scatter(BxI_neg, V_neg, color='red', label='-B data')
if params_neg is not None:
    B_fit_neg = np.linspace(min(BxI_neg), max(BxI_neg), 200)
    plt.plot(B_fit_neg, linear_fit(
        B_fit_neg, *params_neg), 'r--', label='-B fit')

plt.xlabel('B × I (AT)')
plt.ylabel('Hall Voltage V_H (V)')
plt.title('Hall Voltage vs B×I (+B and -B separated)')
plt.grid(True)
plt.legend()
plt.show()

# Print slopes and intercepts
if params_pos is not None:
    print("Fit +B: slope = {:.5e}, intercept = {:.5e}".format(*params_pos))
if params_neg is not None:
    print("Fit -B: slope = {:.5e}, intercept = {:.5e}".format(*params_neg))


# ===========================
# CURVATURE FIT: ODD CUBIC MODEL
# V_H = a1 * (B*I) + a3 * (B*I)^3 + c
# ===========================

def cubic_hall_fit(x, a1, a3, c):
    return a1 * x + a3 * x**3 + c


def fit_B_positive_negative_cubic(B, I, V, min_points=4):
    """
    Separates data into +B and -B, computes BxI, and fits
    V_H = a1*(BxI) + a3*(BxI)^3 + c to each branch.
    """
    # +B branch
    mask_pos = np.isfinite(B) & np.isfinite(I) & np.isfinite(V) & (B > 0)
    BxI_pos = B[mask_pos] * I[mask_pos]
    V_pos = V[mask_pos]

    if len(BxI_pos) >= min_points:
        order = np.argsort(BxI_pos)
        BxI_pos = BxI_pos[order]
        V_pos = V_pos[order]

        # initial guess: mostly linear, weak cubic, small offset
        p0_pos = [1.0, 0.0, np.median(V_pos)]
        params_pos, cov_pos = curve_fit(
            cubic_hall_fit, BxI_pos, V_pos, p0=p0_pos)
    else:
        params_pos, cov_pos = None, None

    # -B branch
    mask_neg = np.isfinite(B) & np.isfinite(I) & np.isfinite(V) & (B < 0)
    BxI_neg = B[mask_neg] * I[mask_neg]
    V_neg = V[mask_neg]

    if len(BxI_neg) >= min_points:
        order = np.argsort(BxI_neg)
        BxI_neg = BxI_neg[order]
        V_neg = V_neg[order]

        p0_neg = [1.0, 0.0, np.median(V_neg)]
        params_neg, cov_neg = curve_fit(
            cubic_hall_fit, BxI_neg, V_neg, p0=p0_neg)
    else:
        params_neg, cov_neg = None, None

    return (BxI_pos, V_pos, params_pos, cov_pos), (BxI_neg, V_neg, params_neg, cov_neg)


# Run cubic curvature fit
(pos_cubic, neg_cubic) = fit_B_positive_negative_cubic(
    magnetic_field, current, hall_voltage
)

BxI_pos_c, V_pos_c, params_pos_c, cov_pos_c = pos_cubic
BxI_neg_c, V_neg_c, params_neg_c, cov_neg_c = neg_cubic

# Plot cubic fit
plt.figure(figsize=(9, 6))

# +B data and fit
plt.scatter(BxI_pos_c, V_pos_c, color='blue',
            s=20, alpha=0.75, label='+B data')
if params_pos_c is not None:
    xfit_pos = np.linspace(np.min(BxI_pos_c), np.max(BxI_pos_c), 300)
    yfit_pos = cubic_hall_fit(xfit_pos, *params_pos_c)
    plt.plot(xfit_pos, yfit_pos, 'b--', linewidth=2, label='+B cubic fit')

# -B data and fit
plt.scatter(BxI_neg_c, V_neg_c, color='red', s=20, alpha=0.75, label='-B data')
if params_neg_c is not None:
    xfit_neg = np.linspace(np.min(BxI_neg_c), np.max(BxI_neg_c), 300)
    yfit_neg = cubic_hall_fit(xfit_neg, *params_neg_c)
    plt.plot(xfit_neg, yfit_neg, 'r--', linewidth=2, label='-B cubic fit')

plt.xlabel('B × I (AT)')
plt.ylabel('Hall Voltage V_H (V)')
plt.title('Hall Voltage vs B×I with Cubic Curvature Fit')
plt.grid(True)
plt.legend()
plt.show()

# Print cubic-fit parameters
if params_pos_c is not None:
    print("\n+B cubic fit:")
    print("a1 = {:.5e}".format(params_pos_c[0]))
    print("a3 = {:.5e}".format(params_pos_c[1]))
    print("c  = {:.5e}".format(params_pos_c[2]))

if params_neg_c is not None:
    print("\n-B cubic fit:")
    print("a1 = {:.5e}".format(params_neg_c[0]))
    print("a3 = {:.5e}".format(params_neg_c[1]))
    print("c  = {:.5e}".format(params_neg_c[2]))

# ===========================
# Plotting Figure
# ===========================

fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(10, 5))
fig.subplots_adjust(wspace=0.3, hspace=0.3)
ax = ax.flatten()


ax[0].scatter(time, BIcrossproduct, label="Dataset", marker='.')
ax[0].set_xlabel("Time (s)")
ax[0].set_ylabel("BxI (AT)")
ax[1].scatter(BIcrossproduct, voltage, label="Dataset", marker='.')
ax[1].set_xlabel("I (A)")
ax[1].set_ylabel("Voltage (V)")
ax[2].scatter(time, sample_temp)
ax[2].set_xlabel("Time (s)")
ax[2].set_ylabel("Sample Temperature (K)")
ax[3].scatter(BIcrossproduct, hall_voltage, label="Dataset", marker='.')
ax[3].set_xlabel("B")
ax[3].set_ylabel("Hall Voltage (V)")


plt.savefig('Test.png')

for a in ax:
    a.legend()

plt.rcParams['figure.figsize'] = [9, 4]
plt.show()
