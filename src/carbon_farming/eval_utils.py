"""
Evaluation utilities: per-farmer data collection and experiment management.
"""
import json
import os
from dataclasses import replace
from typing import cast

import numpy as np
import pandas as pd
from sb3_contrib import TQC

from carbon_farming.config import FarmerParams, EnvConfig, DEFAULT_CONFIG, RUNS_DIR, MRV_REGIMES
from carbon_farming.contract_search import ContractPolicy, share_contract_policy
from carbon_farming.training_utils import make_eval_env
from carbon_farming.carbon_environment_gym import CarbonFarmingEnv
from carbon_farming.utils import unscale_action_dict, scale_action_dict, experiment_name, make_env_config


# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------
NUM_FARMERS    = DEFAULT_CONFIG.num_farmers
NUM_SEASONS    = DEFAULT_CONFIG.num_seasons
CARBON_OBS_STD = DEFAULT_CONFIG.carbon_obs_std

ABLATIONS = {
    "MH+AS":   FarmerParams(),
    "MH only": FarmerParams(adoption_cost_low=0.5, adoption_cost_high=0.5),
    "AS only": FarmerParams(effort_low=1.0, effort_high=1.0),
    "neither": FarmerParams(adoption_cost_low=0.5, adoption_cost_high=0.5,
                            effort_low=1.0, effort_high=1.0),
}


# ---------------------------------------------------------------------------
# Per-farmer data collection
# ---------------------------------------------------------------------------

def collect_per_farmer_data(
    model: TQC | None = None,
    seed: int = 2018,
    config: EnvConfig = DEFAULT_CONFIG,
    static_contract: dict | None = None,
    noise_seed: int | None = None,
) -> list[dict]:
    """Run one deterministic episode and return per-farmer-per-season records.

    Each record contains farmer attributes, acceptance decision, carbon
    sequestered, payments, MRV costs, and per-practice action payments.

    Either ``model`` or ``static_contract`` must be provided.
    ``static_contract`` is a pre-scaled dict (e.g. from build_static_action).

    ``seed`` fixes the farmer population (drawn once at env construction).
    ``noise_seed``, if given, seeds the reset/noise RNG independently of the
    population.
    """
    reset_seed = noise_seed if noise_seed is not None else seed
    if static_contract is not None:
        base_env = CarbonFarmingEnv(seed=seed, config=config)
        base_env.reset(seed=reset_seed)
        raw_action = unscale_action_dict(static_contract, config)
        env = None
    else:
        env = make_eval_env(seed=seed, config=config)
        base_env = cast(CarbonFarmingEnv, env.unwrapped)
        obs, _ = env.reset(seed=reset_seed)

    prev_socs = np.array([f.soc for f in base_env.farmers])
    action_keys = list(base_env.action_space.spaces.keys())  # type: ignore[attr-defined]
    records: list[dict] = []

    for season in range(config.num_seasons):
        if static_contract is not None:
            _, reward, done, _, info = base_env.step(raw_action) # type: ignore[attr-defined]
            contract_terms = dict(static_contract)
        else:
            assert model is not None and env is not None
            action, _ = model.predict(obs.reshape(1, -1), deterministic=True) # type: ignore[attr-defined]
            flat = action.flatten()
            raw_dict = {k: np.array([flat[i]], dtype=np.float32) for i, k in enumerate(action_keys)}
            contract_terms = scale_action_dict(raw_dict, config)
            obs, reward, done, _, info = env.step(flat)  # type: ignore[assignment]

        accepted_mask = info["acceptances"].astype(bool)
        farmer_utilities = info["farmer_utilities"]
        current_socs = np.array([f.soc for f in base_env.farmers])
        contract_R = float(contract_terms.get("R", 0.0))
        mrv_split = float(contract_terms.get("mrv_split", 0.0))

        for i, f in enumerate(base_env.farmers):
            soc_before = float(prev_socs[i])
            sat_deficit = max(0.0, 1.0 - soc_before / f.soc_saturation)
            carbon_sequestered = (current_socs[i] - prev_socs[i]) * f.farm_size

            # Contract-dependent terms needed for counterfactual computation
            carbon_seq = f._carbon_effects * sat_deficit
            carbon_payments = carbon_seq * contract_R
            ap = np.array([float(contract_terms.get(name, 0.0)) for name in f._practice_names])

            participating_profit_sum = f._last_part_sum
            not_participating_profit_sum = f._last_not_part_sum
            decomp_deduction = f.fp.h * soc_before * contract_R * f.farm_size

            # Per-practice payment and effort tracking
            total_action_payment = 0.0
            practice_action_payments: dict[str, float] = {}

            if accepted_mask[i]:
                practice_action_payments = {
                    name: float(contract_terms.get(name, 0.0))
                    for name in f.participating_actions
                }

                total_action_payment += f.farm_size * sum(practice_action_payments.values())

            # Counterfactual: what would profit be with forced effort=1.0?
            part_forced = (1.0 * (f._last_yields * f.fp.selling_price - f._last_costs + carbon_payments) + ap) * f.farm_size
            counterfactual_part_sum = float(part_forced[part_forced > 0].sum())
            mh_benefit = participating_profit_sum - counterfactual_part_sum

            base_mrv = float(base_env._mrv_costs[i])
            farmer_mrv_cost = base_mrv * mrv_split if accepted_mask[i] else 0.0
            counterfactual_utility = counterfactual_part_sum - not_participating_profit_sum - decomp_deduction - farmer_mrv_cost

            records.append({
                "season":                   season + 1,
                "farmer_id":                i,
                "farm_size":                f.farm_size,
                "adoption_cost_multiplier": f.adoption_cost_multiplier,
                "soc_before":               soc_before,
                "soc_after":                float(current_socs[i]),
                "accepted":                 bool(accepted_mask[i]),
                "farmer_utility":           float(farmer_utilities[i]),
                "carbon_sequestered":       float(carbon_sequestered),
                "total_action_payment":     total_action_payment,
                "farmer_mrv_cost":          farmer_mrv_cost,
                "agg_mrv_cost":             base_mrv * (1.0 - mrv_split) if accepted_mask[i] else 0.0,
                "contract_R":               contract_R,
                "contract_mrv_split":       mrv_split,
                "practice_action_payments": practice_action_payments,
                "reward":                   float(reward),
                "mh_benefit":               mh_benefit,
                "counterfactual_utility":   counterfactual_utility,
            })

        prev_socs = current_socs.copy()
        if done:
            break

    if env is not None:
        env.close()
    else:
        base_env.close()
    return records


# ---------------------------------------------------------------------------
# Experiment loading helpers
# ---------------------------------------------------------------------------

def experiment_suffix(farm_size_min: float, farm_size_max: float, mrv: str = "default") -> str:
    """Name suffix encoding the farm-size range and MRV regime of an experiment row."""
    suffix = ""
    if farm_size_min != farm_size_max:
        suffix += "_var_fs"
    if mrv != "default":
        suffix += f"_{mrv}_mrv"
    return suffix


def build_experiment(contract_type: str, ablation: str,
                     farm_size_min: float, farm_size_max: float,
                     mrv: str = "default") -> tuple[str, EnvConfig]:
    """Return (experiment_name, EnvConfig) for one row of the experiment grid."""
    name = experiment_name(contract_type, ablation) + experiment_suffix(farm_size_min, farm_size_max, mrv)
    fp = replace(ABLATIONS[ablation], farm_size_min=farm_size_min, farm_size_max=farm_size_max)
    cfg = make_env_config(fp, NUM_FARMERS, NUM_SEASONS, CARBON_OBS_STD,
                          contract_type=contract_type, mrv=MRV_REGIMES[mrv])
    return name, cfg


def experiment_save_path(contract_type: str, ablation: str, train_seed: int,
                         farm_size_min: float = 5.5, farm_size_max: float = 5.5,
                         method: str = "", mrv: str = "default",
                         runs_dir: str | None = None) -> tuple[str, str]:
    """Return (experiment_name, save_path) for a given experiment config.

    ``method`` is appended to the directory name: ``""`` for TQC runs, ``"_opt"``
    for the contract search. ``runs_dir`` defaults to this module's ``RUNS_DIR``,
    read at call time so notebooks can still repoint it.
    """
    name = experiment_name(contract_type, ablation) + experiment_suffix(
        farm_size_min, farm_size_max, mrv=mrv) + method
    save_path = os.path.join(runs_dir if runs_dir is not None else RUNS_DIR, name, f"seed_{train_seed}")
    return name, save_path


def load_policy(save_path: str, device: str = "cuda") -> TQC:
    """Load the TQC model in a run directory (``best_model``, falling back to ``final_model``)."""
    model_path = os.path.join(save_path, "best_model")
    if not os.path.exists(model_path + ".zip"):
        model_path = os.path.join(save_path, "final_model")
    if not os.path.exists(model_path + ".zip"):
        raise FileNotFoundError(f"No policy found in {save_path}")
    return TQC.load(model_path, device=device)


# Unoptimised contract as used in practice: (farmer share of carbon revenue, farmer MRV share).
# A profit share splits MRV in the same proportion as revenue, so the farmer receives that
# share of carbon revenue net of MRV.
SHARE_CONTRACTS = {
    "Profit share 70%": (0.70, 0.70),
}

# Searched contracts -> result file stem under {name}_opt/seed_X/ (contract_search.SEARCHES).
SEARCH_METHODS = {"Profit share (optimised)": "share", "Grid search": "grid_fine"}

COMPARISON_METHODS = ("First-Best", *SHARE_CONTRACTS, *SEARCH_METHODS, "TQC")


def first_best_policy(config: EnvConfig) -> ContractPolicy:
    """The first-best contract (R = P, no action payments, farmer bears all MRV) as a policy."""
    return share_contract_policy(config, farmer_share=1.0, mrv_split=1.0)


def comparison_policy(method: str, contract_type: str, ablation: str, seed: int,
                      farm_size_min: float, farm_size_max: float, mrv: str = "default",
                      tqc_runs_dir: str = "runs/main", runs_dir: str | None = None,
                      device: str = "cuda"):
    """Policy for one of COMPARISON_METHODS on one experiment row and seed; None if not run.

    Searched contracts (grid, optimised profit share) live under ``runs_dir``
    (default RUNS_DIR) as ``{name}_opt``.
    TQC lives under ``tqc_runs_dir`` with no MRV suffix, since those runs used one
    runs directory per MRV regime (runs/main, runs/no_fixed_mrv).
    """
    if method == "First-Best" or method in SHARE_CONTRACTS:
        _, cfg = build_experiment(contract_type, ablation, farm_size_min, farm_size_max, mrv=mrv)
        if method == "First-Best":
            return first_best_policy(cfg)
        share, mrv_split = SHARE_CONTRACTS[method]
        return share_contract_policy(cfg, farmer_share=share, mrv_split=mrv_split)
    if method in SEARCH_METHODS:
        _, sp = experiment_save_path(contract_type, ablation, seed, farm_size_min, farm_size_max,
                                     method="_opt", mrv=mrv, runs_dir=runs_dir)
        result = os.path.join(sp, f"{SEARCH_METHODS[method]}_result.json")
        if not os.path.exists(result):
            return None
        with open(result) as f:
            return ContractPolicy(json.load(f)["raw_action"])
    if method != "TQC":
        raise ValueError(f"Unknown method {method!r}; expected one of {COMPARISON_METHODS}")
    _, sp = experiment_save_path(contract_type, ablation, seed, farm_size_min, farm_size_max,
                                 runs_dir=tqc_runs_dir)
    try:
        return load_policy(sp, device=device)
    except FileNotFoundError:
        return None


# ---------------------------------------------------------------------------
# Outcome summaries
# ---------------------------------------------------------------------------

def no_contract_policy(config: EnvConfig) -> ContractPolicy:
    """A contract no farmer accepts (R = 0, no payments, farmer bears all MRV): business as usual."""
    return share_contract_policy(config, farmer_share=0.0, mrv_split=1.0)


def per_farm_outcomes(policy, seed: int, config: EnvConfig, noise_seed: int | None = None) -> pd.DataFrame:
    """Episode totals per farm (index ``farmer_id``) under ``policy``.

    - ``adoption``: share of seasons the farm was enrolled
    - ``farmer_surplus``: summed ``farmer_utility`` while enrolled (surplus over the outside option)
    - ``landscape_carbon``: net SOC change over all seasons, enrolled or not
    - ``additional_carbon``: expected carbon beyond business as usual, i.e. noise-free landscape
      carbon under ``policy`` minus under ``no_contract_policy``. Zero for a farm that never enrols.
    """
    def totals(pol, cfg: EnvConfig) -> pd.DataFrame:
        df = pd.DataFrame(collect_per_farmer_data(pol, seed=seed, config=cfg, noise_seed=noise_seed))
        df = df.assign(farmer_surplus=df["farmer_utility"] * df["accepted"])
        return df.groupby("farmer_id").agg(
            farm_size=("farm_size", "first"), adoption=("accepted", "mean"),
            farmer_surplus=("farmer_surplus", "sum"), landscape_carbon=("carbon_sequestered", "sum"),
        )

    out = totals(policy, config)
    quiet = replace(config, carbon_obs_std=0.0)
    out["additional_carbon"] = (totals(policy, quiet)["landscape_carbon"]
                                - totals(no_contract_policy(quiet), quiet)["landscape_carbon"])
    return out
