# ============================================================
# PROGRAM 2
# AR(1) LATENT STRUCTURE SENSITIVITY ANALYSIS
# ============================================================

import pymc as pm
import arviz as az
import pandas as pd
import numpy as np
from multiprocessing import freeze_support


def main():
    
    # ============================================================
    # LOAD DATA
    # ============================================================
    
    direct = pd.read_csv("F:/gacheri's documents/research NCDs/BIBTEX/New folder/Simulated Datasets/direct_dataset_simulated.csv")
    collateral = pd.read_csv("F:/gacheri's documents/research NCDs/BIBTEX/New folder/Simulated Datasets/collateral_dataset_simulated.csv")
    
    # ============================================================
    # SENSITIVITY SAMPLE
    # ============================================================
    
    N_DIRECT = 300
    N_COLLATERAL = 300
    
    direct = (
        direct
        .sample(n=N_DIRECT, random_state=123)
        .reset_index(drop=True)
    )
    
    collateral = (
        collateral
        .sample(n=N_COLLATERAL, random_state=123)
        .reset_index(drop=True)
    )
    
    Y = direct[["Y_t1", "Y_t2", "Y_t3"]].values
    C = collateral[["C_t1", "C_t2", "C_t3"]].values
    
    print("Direct shape:", Y.shape)
    print("Collateral shape:", C.shape)
    
    # ============================================================
    # TRUE SIMULATION VALUES
    # ============================================================
    
    TRUE_VALUES = {
        "mu_theta": 0.50,
        "tau": 1.00,
        "rho": 0.85,
        "sigma_direct": 1.20,
        "sigma_collateral": 0.80
    }
    
    # ============================================================
    # PRIOR SCENARIOS
    # ============================================================
    
    mu_priors = [2, 5, 10]
    
    tau_priors = [1, 2.5, 5]
    
    z_priors = [
        (1, 1),
        (2, 2)
    ]
    
    # ============================================================
    # HELPER FUNCTION FOR HDI COLUMNS
    # ============================================================
    
    def get_hdi_columns(summary):
        if "hdi_3%" in summary.columns and "hdi_97%" in summary.columns:
            return "hdi_3%", "hdi_97%"
        elif "hdi_2.5%" in summary.columns and "hdi_97.5%" in summary.columns:
            return "hdi_2.5%", "hdi_97.5%"
        elif "eti95_lb" in summary.columns and "eti95_ub" in summary.columns:
            return "eti95_lb", "eti95_ub"
        else:
            interval_cols = [
                col for col in summary.columns
                if col.startswith(("hdi_", "eti_", "ci_"))
                or ("_lb" in col or "_ub" in col)
            ]
    
            if len(interval_cols) >= 2:
                return interval_cols[:2]
    
            raise ValueError(f"Interval columns not found. Available columns: {summary.columns}")
    
    # ============================================================
    # STORAGE
    # ============================================================
    
    all_results = []
    
    # ============================================================
    # SENSITIVITY LOOP
    # ============================================================
    
    for mu_sd in mu_priors:
    
        for tau_scale in tau_priors:
    
            for alpha_z, beta_z in z_priors:
    
                print("\n================================================")
                print(f"Running AR(1): N(0,{mu_sd}²), HC({tau_scale}), Beta({alpha_z},{beta_z})")
                print("================================================")
    
                with pm.Model() as ar1_model:
    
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
    
                    rho = pm.Uniform(
                        "rho",
                        lower=-1,
                        upper=1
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
                    # Weighted likelihood standard deviations
                    # ------------------------------------
    
                    sigma_direct_eff = pm.math.sqrt(
                        sigma_direct**2 / Z
                    )
    
                    sigma_collateral_eff = pm.math.sqrt(
                        sigma_collateral**2 / (1 - Z + 1e-6)
                    )
    
                    # ------------------------------------
                    # Direct latent AR(1) process
                    # ------------------------------------
    
                    omega_d_raw = pm.Normal(
                        "omega_d_raw",
                        mu=0,
                        sigma=1,
                        shape=(Y.shape[0], 3)
                    )
    
                    omega_d1 = (
                        mu_theta
                        +
                        tau * omega_d_raw[:, 0]
                    )
    
                    omega_d2 = (
                        mu_theta
                        +
                        rho * (omega_d1 - mu_theta)
                        +
                        tau * omega_d_raw[:, 1]
                    )
    
                    omega_d3 = (
                        mu_theta
                        +
                        rho * (omega_d2 - mu_theta)
                        +
                        tau * omega_d_raw[:, 2]
                    )
    
                    omega_direct = pm.math.stack(
                        [omega_d1, omega_d2, omega_d3],
                        axis=1
                    )
    
                    # ------------------------------------
                    # Collateral latent AR(1) process
                    # ------------------------------------
    
                    omega_c_raw = pm.Normal(
                        "omega_c_raw",
                        mu=0,
                        sigma=1,
                        shape=(C.shape[0], 3)
                    )
    
                    omega_c1 = (
                        mu_theta
                        +
                        tau * omega_c_raw[:, 0]
                    )
    
                    omega_c2 = (
                        mu_theta
                        +
                        rho * (omega_c1 - mu_theta)
                        +
                        tau * omega_c_raw[:, 1]
                    )
    
                    omega_c3 = (
                        mu_theta
                        +
                        rho * (omega_c2 - mu_theta)
                        +
                        tau * omega_c_raw[:, 2]
                    )
    
                    omega_collateral = pm.math.stack(
                        [omega_c1, omega_c2, omega_c3],
                        axis=1
                    )
    
                    # ------------------------------------
                    # Weighted observation likelihoods
                    # ------------------------------------
    
                    pm.Normal(
                        "Y_obs",
                        mu=omega_direct,
                        sigma=sigma_direct_eff,
                        observed=Y
                    )
    
                    pm.Normal(
                        "C_obs",
                        mu=omega_collateral,
                        sigma=sigma_collateral_eff,
                        observed=C
                    )
    
                    # ------------------------------------
                    # Sampling
                    # ------------------------------------
    
                    trace = pm.sample(
                        draws=3000,
                        tune=5000,
                        chains=4,
                        cores=1,
                        target_accept=0.995,
                        random_seed=123,
                        return_inferencedata=True
                    )
    
                # ====================================================
                # POSTERIOR SUMMARY
                # ====================================================
    
                summary = az.summary(
                    trace,
                    var_names=[
                        "mu_theta",
                        "tau",
                        "rho",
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
    
                lower_col, upper_col = get_hdi_columns(summary)
    
                # ====================================================
                # PARAMETER RECOVERY METRICS
                # ====================================================
    
                for param, true_val in TRUE_VALUES.items():
    
                    mean_est = summary.loc[param, "mean"]
    
                    lower = summary.loc[param, lower_col]
    
                    upper = summary.loc[param, upper_col]
    
                    bias = mean_est - true_val
    
                    mse = bias**2
    
                    rmse = np.sqrt(mse)
    
                    coverage = lower <= true_val <= upper
    
                    ess = summary.loc[param, "ess_bulk"]
    
                    rhat = summary.loc[param, "r_hat"]
    
                    all_results.append({
    
                        "Structure": "AR(1)",
    
                        "MuPrior": f"N(0,{mu_sd}²)",
    
                        "TauPrior": f"HC({tau_scale})",
    
                        "ZPrior": f"Beta({alpha_z},{beta_z})",
    
                        "Parameter": param,
    
                        "True": true_val,
    
                        "PosteriorMean": mean_est,
    
                        "Bias": bias,
    
                        "MSE": mse,
    
                        "RMSE": rmse,
    
                        "Lower95CrI": lower,
    
                        "Upper95CrI": upper,
    
                        "Coverage": coverage,
    
                        "ESS": ess,
    
                        "Rhat": rhat
                    })
    
                # ====================================================
                # Z SUMMARY
                # ====================================================
    
                all_results.append({
    
                    "Structure": "AR(1)",
    
                    "MuPrior": f"N(0,{mu_sd}²)",
    
                    "TauPrior": f"HC({tau_scale})",
    
                    "ZPrior": f"Beta({alpha_z},{beta_z})",
    
                    "Parameter": "Z",
    
                    "True": np.nan,
    
                    "PosteriorMean": summary.loc["Z", "mean"],
    
                    "Bias": np.nan,
    
                    "MSE": np.nan,
    
                    "RMSE": np.nan,
    
                    "Lower95CrI": summary.loc["Z", lower_col],
    
                    "Upper95CrI": summary.loc["Z", upper_col],
    
                    "Coverage": np.nan,
    
                    "ESS": summary.loc["Z", "ess_bulk"],
    
                    "Rhat": summary.loc["Z", "r_hat"]
                })
    
                # ====================================================
                # SAVE PROGRESS AFTER EACH SCENARIO
                # ====================================================
    
                progress_df = pd.DataFrame(all_results)
    
                progress_df.to_csv(
                    "AR1_Sensitivity_Progress.csv",
                    index=False
                )
    
                print("\nScenario completed and progress saved.")
                print("AR1_Sensitivity_Progress.csv")
    
    # ============================================================
    # FINAL OUTPUT
    # ============================================================
    
    results_df = pd.DataFrame(all_results)
    
    results_df.to_csv(
        "AR1_Sensitivity_AllScenarios_Final.csv",
        index=False
    )
    
    print("\n================================================")
    print("AR(1) sensitivity analysis completed.")
    print("Saved final table to:")
    print("AR1_Sensitivity_AllScenarios_Final.csv")
    print("================================================")
    
    print(results_df.head())


if __name__ == "__main__":
    freeze_support()
    main()
