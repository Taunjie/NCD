# ============================================================
# FULL KURHI-LIKE LONGITUDINAL DATA SIMULATION
# Bayesian Hierarchical Missing Data Framework
# ------------------------------------------------------------
# This script:
# 1. Simulates latent AR(1) longitudinal trajectories
# 2. Generates direct and collateral datasets
# 3. Introduces monotone MAR missingness
# 4. Produces summary statistics
# 5. Creates clean analysis-ready datasets
# ------------------------------------------------------------
# Author: Thesis Simulation Framework
# ============================================================

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import numpy as np
import pandas as pd

# Reproducibility
np.random.seed(123)

# ============================================================
# 2. SIMULATION PARAMETERS
# ============================================================

# ------------------------------------------------------------
# Longitudinal structure
# ------------------------------------------------------------

T = 3   # Baseline, Midline, Endline

# ------------------------------------------------------------
# Sample sizes
# ------------------------------------------------------------
# Larger collateral dataset to support borrowing strength
# ------------------------------------------------------------

N_direct = 1200
N_collateral = 2500

# ------------------------------------------------------------
# Latent process parameters
# ------------------------------------------------------------

# Moderate positive latent mean
mu = 0.5

# Innovation standard deviation
sigma = 1.0

# Strong temporal dependence
rho = 0.85

# ------------------------------------------------------------
# Observation-level standard deviations
# ------------------------------------------------------------

# Direct dataset noisier
sigma_direct = 1.20

# Collateral dataset cleaner
sigma_collateral = 0.80

# ------------------------------------------------------------
# Missingness mechanism parameters
# ------------------------------------------------------------

# Higher missingness in direct dataset
alpha_direct = -0.90
beta_direct= 0.85

# Lower missingness in collateral dataset
alpha_collateral = -2.40
beta_collateral = 0.60

# ============================================================
# 3. LATENT AR(1) PROCESS
# ============================================================

def simulate_latent(n, T, mu, sigma, rho):

    """
    Simulate latent longitudinal trajectories using
    an autoregressive AR(1) process.

    Parameters
    ----------
    n : int
        Number of individuals

    T : int
        Number of time points

    mu : float
        Population latent mean

    sigma : float
        Innovation standard deviation

    rho : float
        AR(1) temporal dependence parameter

    Returns
    -------
    omega : ndarray
        n x T latent trajectory matrix
    """

    omega = np.zeros((n, T))

    # Baseline latent state
    omega[:, 0] = np.random.normal(
        loc=mu,
        scale=sigma,
        size=n
    )

    # Longitudinal latent process
    for t in range(1, T):

        omega[:, t] = (
            rho * omega[:, t-1]
            +
            np.random.normal(
                loc=0,
                scale=sigma,
                size=n
            )
        )

    return omega


# ============================================================
# 4. GENERATE LATENT TRAJECTORIES
# ============================================================

omega_direct = simulate_latent(
    n=N_direct,
    T=T,
    mu=mu,
    sigma=sigma,
    rho=rho
)

omega_collateral = simulate_latent(
    n=N_collateral,
    T=T,
    mu=mu,
    sigma=sigma,
    rho=rho
)

# ============================================================
# 5. GENERATE OBSERVED LONGITUDINAL DATA
# ============================================================

# ------------------------------------------------------------
# Direct dataset
# ------------------------------------------------------------

Y_direct_full = (
    omega_direct
    +
    np.random.normal(
        loc=0,
        scale=sigma_direct,
        size=(N_direct, T)
    )
)

# ------------------------------------------------------------
# Collateral dataset
# ------------------------------------------------------------

C_collateral_full = (
    omega_collateral
    +
    np.random.normal(
        loc=0,
        scale=sigma_collateral,
        size=(N_collateral, T)
    )
)

# ============================================================
# 6. MONOTONE MAR MISSINGNESS
# ============================================================

def monotone_mar(Y, alpha, beta):

    """
    Generate monotone MAR dropout.

    Missingness at time t depends on
    observed outcome at time t-1.

    Parameters
    ----------
    Y : ndarray
        Complete longitudinal dataset

    alpha : float
        Logistic intercept

    beta : float
        Dependence on previous observed value

    Returns
    -------
    Y_obs : ndarray
        Dataset with monotone MAR missingness
    """

    Y_obs = Y.copy()

    n, T = Y.shape

    for i in range(n):

        for t in range(1, T):

            # Once missing -> always missing
            if np.isnan(Y_obs[i, t-1]):

                Y_obs[i, t:] = np.nan
                break

            # Logistic dropout probability
            logit_p = alpha + beta * Y_obs[i, t-1]

            p_drop = 1 / (1 + np.exp(-logit_p))

            # Apply dropout
            if np.random.rand() < p_drop:

                Y_obs[i, t:] = np.nan
                break

    return Y_obs

# ============================================================
# 7. APPLY MISSINGNESS
# ============================================================

Y_direct_obs = monotone_mar(
    Y_direct_full,
    alpha=alpha_direct,
    beta=beta_direct
)

C_collateral_obs = monotone_mar(
    C_collateral_full,
    alpha=alpha_collateral,
    beta=beta_collateral
)

# ============================================================
# 8. CREATE DATAFRAMES
# ============================================================

direct_df = pd.DataFrame({

    "ID": np.arange(1, N_direct + 1),

    "Y_t1": Y_direct_obs[:, 0],
    "Y_t2": Y_direct_obs[:, 1],
    "Y_t3": Y_direct_obs[:, 2]
})

collateral_df = pd.DataFrame({

    "ID": np.arange(1, N_collateral + 1),

    "C_t1": C_collateral_obs[:, 0],
    "C_t2": C_collateral_obs[:, 1],
    "C_t3": C_collateral_obs[:, 2]
})

# ============================================================
# 9. SUMMARY STATISTICS
# ============================================================

print("\n================================================")
print("DIRECT DATASET SUMMARY")
print("================================================\n")

print("Dataset shape:")
print(direct_df.shape)

print("\nMissing values per variable:")
print(direct_df.isna().sum())

direct_missing_prop = (
    direct_df.iloc[:, 1:].isna().sum().sum()
    /
    (N_direct * T)
)

print("\nOverall missing proportion:")
print(round(direct_missing_prop, 3))

print("\nFirst 10 rows:")
print(direct_df.head(10))

# ------------------------------------------------------------

print("\n================================================")
print("COLLATERAL DATASET SUMMARY")
print("================================================\n")

print("Dataset shape:")
print(collateral_df.shape)

print("\nMissing values per variable:")
print(collateral_df.isna().sum())

collateral_missing_prop = (
    collateral_df.iloc[:, 1:].isna().sum().sum()
    /
    (N_collateral * T)
)

print("\nOverall missing proportion:")
print(round(collateral_missing_prop, 3))

print("\nFirst 10 rows:")
print(collateral_df.head(10))

# ============================================================
# 10. TRUE SIMULATION PARAMETERS
# ============================================================

true_parameters = pd.DataFrame({

    "Parameter": [
        "mu",
        "sigma",
        "rho",
        "sigma_direct",
        "sigma_collateral",
        "alpha_direct",
        "beta_direct",
        "alpha_collateral",
        "beta_collateral"
    ],

    "Value": [
        mu,
        sigma,
        rho,
        sigma_direct,
        sigma_collateral,
        alpha_direct,
        beta_direct,
        alpha_collateral,
        beta_collateral
    ]
})

print("\n================================================")
print("TRUE SIMULATION PARAMETERS")
print("================================================\n")

print(true_parameters)

# ============================================================
# 11. OPTIONAL: SAVE DATASETS
# ============================================================

# Save simulated datasets
direct_df.to_csv(
    "direct_dataset_simulated.csv",
    index=False
)

collateral_df.to_csv(
    "collateral_dataset_simulated.csv",
    index=False
)

print("\n================================================")
print("FILES SAVED SUCCESSFULLY")
print("================================================")

print("\nSaved files:")
print("- direct_dataset_simulated.csv")
print("- collateral_dataset_simulated.csv")

# ============================================================
# 12. VALIDATION CHECKS
# ============================================================

print("\n================================================")
print("VALIDATION CHECKS")
print("================================================")

# Check monotone missingness
def check_monotone(df):

    cols = df.columns[1:]

    monotone = True

    for _, row in df[cols].iterrows():

        missing_found = False

        for val in row:

            if pd.isna(val):
                missing_found = True

            elif missing_found and not pd.isna(val):

                monotone = False
                break

    return monotone

print("\ndirect monotone missingness:")
print(check_monotone(direct_df))

print("\nCollateral monotone missingness:")
print(check_monotone(collateral_df))

print("\n================================================")
print("SIMULATION COMPLETED SUCCESSFULLY")
print("================================================")