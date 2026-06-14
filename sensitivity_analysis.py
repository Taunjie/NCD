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
from pathlib import Path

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

import pandas as pd
import numpy as np

# Load datasets
direct = pd.read_csv("direct_dataset_simulated.csv")
collateral = pd.read_csv("collateral_dataset_simulated.csv")

# Complete cases only
direct_complete = direct.dropna()

collateral_complete = collateral.dropna()

# Longitudinal matrices
Y = direct_complete[
    ["Y_t1", "Y_t2", "Y_t3"]
].values

C = collateral_complete[
    ["C_t1", "C_t2", "C_t3"]
].values

print(Y.shape)
print(C.shape)

print(np.corrcoef(Y.T))
print(np.corrcoef(C.T))

Y.shape
C.shape

#Verifying Empirical AR(1) structure
import numpy as np

print("Direct correlations")

print(
    np.corrcoef(
        Y.T
    )
)

print("\nCollateral correlations")

print(
    np.corrcoef(
        C.T
    )
)


import pymc as pm
import arviz as az
import pandas as pd
import numpy as np


# ============================================================
# PROGRAM 1
# INDEPENDENT LATENT STRUCTURE SENSITIVITY ANALYSIS
# ============================================================

# ============================================================
# LOAD DATA
# ============================================================

direct = pd.read_csv(
    "direct_dataset_simulated.csv"
)

collateral = pd.read_csv(
    "collateral_dataset_simulated.csv"
)

# ============================================================
# SENSITIVITY SAMPLE
# ============================================================

direct = (
    direct
    .dropna()
    .sample(
        n=300,
        random_state=123
    )
    .reset_index(drop=True)
)

collateral = (
    collateral
    .dropna()
    .sample(
        n=300,
        random_state=123
    )
    .reset_index(drop=True)
)

Y = direct[
    ["Y_t1","Y_t2","Y_t3"]
].values

C = collateral[
    ["C_t1","C_t2","C_t3"]
].values

# ============================================================
# TRUE VALUES
# ============================================================

TRUE_VALUES = {

    "mu_theta":0.5,

    "tau":1.0,

    "sigma_direct":1.2,

    "sigma_collateral":0.8

}

# ============================================================
# PRIOR SCENARIOS
# ============================================================

mu_priors = [2,5,10]

tau_priors = [1,2.5,5]

z_priors = [

    (1,1),

    (2,2)

]

# ============================================================
# STORAGE
# ============================================================

PROGRESS_FILE = Path(
    "Independent_Sensitivity_AllScenarios_Progress.csv"
)

FINAL_FILE = Path(
    "Independent_Sensitivity_AllScenarios_Final.csv"
)

SEED_FILE = Path(
    "Independent_Sensitivity_Final_diagnostic.csv"
)

LEGACY_PROGRESS_FILE = Path(
    "Independent_Sensitivity_Progress_diagnostic.csv"
)

result_frames = []

for result_file in [
    PROGRESS_FILE,
    LEGACY_PROGRESS_FILE,
    SEED_FILE
]:

    if result_file.exists():

        result_frames.append(
            pd.read_csv(result_file)
        )

if result_frames:

    results_seed_df = (
        pd.concat(
            result_frames,
            ignore_index=True
        )
        .drop_duplicates(
            subset=[
                "MuPrior",
                "TauPrior",
                "ZPrior",
                "Parameter"
            ],
            keep="last"
        )
    )

    all_results = results_seed_df.to_dict("records")

    results_seed_df.to_csv(
        PROGRESS_FILE,
        index=False
    )

else:

    all_results = []

for row in all_results:

    row["MuPrior"] = (
        str(row["MuPrior"])
        .replace("Ã‚Â²", "^2")
        .replace("Â²", "^2")
        .replace("²", "^2")
    )

completed_scenarios = {
    (
        row["MuPrior"],
        row["TauPrior"],
        row["ZPrior"]
    )
    for row in all_results
}

completed_scenarios.update({
    (
        str(row["MuPrior"]).replace("Â²", "^2").replace("²", "^2"),
        row["TauPrior"],
        row["ZPrior"]
    )
    for row in all_results
})

completed_scenarios = set()

if all_results:

    history_df = pd.DataFrame(
        all_results
    )

    history_df["MuPrior"] = (
        history_df["MuPrior"]
        .astype(str)
        .str.replace("Ãƒâ€šÃ‚Â²", "^2", regex=False)
        .str.replace("Ã‚Â²", "^2", regex=False)
        .str.replace("Â²", "^2", regex=False)
        .str.replace("²", "^2", regex=False)
    )

    history_df["ESS"] = pd.to_numeric(
        history_df["ESS"],
        errors="coerce"
    )

    history_df["Rhat"] = pd.to_numeric(
        history_df["Rhat"],
        errors="coerce"
    )

    history_df.to_csv(
        PROGRESS_FILE,
        index=False
    )

    for scenario_key, scenario_df in history_df.groupby(
        [
            "MuPrior",
            "TauPrior",
            "ZPrior"
        ]
    ):

        has_all_parameters = (
            scenario_df["Parameter"].nunique() >= 5
        )

        diagnostics_ok = (
            scenario_df["ESS"].min() >= 1000
            and scenario_df["Rhat"].max() <= 1.01
        )

        if has_all_parameters and diagnostics_ok:

            completed_scenarios.add(
                scenario_key
            )

# ============================================================
# LOOP
# ============================================================

for mu_sd in mu_priors:

    for tau_scale in tau_priors:

        for alpha_z,beta_z in z_priors:

            mu_label = f"N(0,{mu_sd}^2)"
            tau_label = f"HC({tau_scale})"
            z_label = f"Beta({alpha_z},{beta_z})"

            scenario_key = (
                mu_label,
                tau_label,
                z_label
            )

            if scenario_key in completed_scenarios:

                print(
                    f"\nSkipping completed "
                    f"{mu_label} "
                    f"{tau_label} "
                    f"{z_label}"
                )

                continue

            print(
                f"\nRunning "
                f"{mu_label} "
                f"{tau_label} "
                f"{z_label}"
            )

            with pm.Model() as independent_model:

                # ------------------------------------
                # Hyperparameters
                # ------------------------------------

                mu_theta = pm.Normal(
                    "mu_theta",
                    mu=0,
                    sigma=mu_sd
                )

                tau = pm.HalfCauchy(
                    "tau",
                    beta=tau_scale
                )

                sigma_direct = pm.HalfCauchy(
                    "sigma_direct",
                    beta=5
                )

                sigma_collateral = pm.HalfCauchy(
                    "sigma_collateral",
                    beta=5
                )

                Z = pm.Beta(
                    "Z",
                    alpha=alpha_z,
                    beta=beta_z
                )

                # ------------------------------------
                # Marginal Weighted Likelihood
                # ------------------------------------

                sigma_d_eff = pm.math.sqrt(
                    tau**2 +
                    sigma_direct**2 / Z
                )

                sigma_c_eff = pm.math.sqrt(
                    tau**2 +
                    sigma_collateral**2 /
                    (1 - Z + 1e-6)
                )

                pm.Normal(
                    "Y_obs",
                    mu=mu_theta,
                    sigma=sigma_d_eff,
                    observed=Y
                )

                pm.Normal(
                    "C_obs",
                    mu=mu_theta,
                    sigma=sigma_c_eff,
                    observed=C
                )

                trace = pm.sample(
                    draws=2000,
                    tune=2000,
                    chains=4,
                    cores=1,
                    target_accept=0.95,
                    random_seed=123,
                    return_inferencedata=True
                )

            # ========================================
            # SUMMARY
            # ========================================

            summary = az.summary(
                trace,
                var_names=[
                    "mu_theta",
                    "tau",
                    "sigma_direct",
                    "sigma_collateral",
                    "Z"
                ],
                ci_prob=0.95
            )

            summary = summary.apply(
                pd.to_numeric,
                errors="coerce"
            )

            interval_cols = [
                col for col in summary.columns
                if col.startswith(("hdi_", "eti_", "ci_"))
                or ("_lb" in col or "_ub" in col)
            ]

            if len(interval_cols) < 2:
                raise RuntimeError(
                    f"Could not find interval columns in ArviZ summary: "
                    f"{summary.columns.tolist()}"
                )

            lower_col, upper_col = interval_cols[:2]

            # ========================================
            # RECOVERY METRICS
            # ========================================

            for param,true_val in TRUE_VALUES.items():

                mean_est = summary.loc[param,"mean"]

                lower = summary.loc[
                    param,
                    lower_col
                ]

                upper = summary.loc[
                    param,
                    upper_col
                ]

                bias = mean_est - true_val

                mse = bias**2

                rmse = np.sqrt(mse)

                coverage = (
                    lower <= true_val <= upper
                )

                ess = summary.loc[
                    param,
                    "ess_bulk"
                ]

                rhat = summary.loc[
                    param,
                    "r_hat"
                ]

                all_results.append({

                    "Structure":
                    "Independent",

                    "MuPrior":
                    mu_label,

                    "TauPrior":
                    tau_label,

                    "ZPrior":
                    z_label,

                    "Parameter":
                    param,

                    "True":
                    true_val,

                    "PosteriorMean":
                    mean_est,

                    "Bias":
                    bias,

                    "MSE":
                    mse,

                    "RMSE":
                    rmse,

                    "Lower95CrI":
                    lower,

                    "Upper95CrI":
                    upper,

                    "Coverage":
                    coverage,

                    "ESS":
                    ess,

                    "Rhat":
                    rhat

                })

            # ========================================
            # Z SUMMARY
            # ========================================

            all_results.append({

                "Structure":
                "Independent",

                "MuPrior":
                mu_label,

                "TauPrior":
                tau_label,

                "ZPrior":
                z_label,

                "Parameter":
                "Z",

                "True":
                np.nan,

                "PosteriorMean":
                summary.loc["Z","mean"],

                "Bias":
                np.nan,

                "MSE":
                np.nan,

                "RMSE":
                np.nan,

                "Lower95CrI":
                summary.loc["Z",lower_col],

                "Upper95CrI":
                summary.loc["Z",upper_col],

                "Coverage":
                np.nan,

                "ESS":
                summary.loc["Z","ess_bulk"],

                "Rhat":
                summary.loc["Z","r_hat"]

            })

            # ========================================
            # SAVE PROGRESS
            # ========================================

            pd.DataFrame(
                all_results
            ).to_csv(
                PROGRESS_FILE,
                index=False
            )

            completed_scenarios.add(
                scenario_key
            )

# ============================================================
# FINAL OUTPUT
# ============================================================

results_df = pd.DataFrame(
    all_results
)

results_df.to_csv(
    FINAL_FILE,
    index=False
)

print(
    "\nSaved:"
)

print(
    FINAL_FILE
)

print(
    results_df.head()
)

