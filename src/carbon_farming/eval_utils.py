"""
Evaluation utilities: per-farmer data collection and experiment management.
"""
import os
from typing import cast

import numpy as np
from sb3_contrib import TQC

from carbon_farming.config import FarmerParams, EnvConfig, DEFAULT_CONFIG, RUNS_DIR
from carbon_farming.training_utils import make_eval_env
from carbon_farming.carbon_environment_gym import CarbonFarmingEnv
from carbon_farming.utils import unscale_action_dict, scale_action_dict, calculate_mrv_costs, experiment_name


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

            base_mrv = calculate_mrv_costs(f.farm_size)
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

def experiment_save_path(contract_type: str, ablation: str, train_seed: int,
                         farm_size_min: float = 5.5, farm_size_max: float = 5.5) -> tuple[str, str]:
    """Return (experiment_name, save_path) for a given experiment config."""
    name = experiment_name(contract_type, ablation)
    if farm_size_min != farm_size_max:
        name = f"{name}_var_fs"
    save_path = os.path.join(RUNS_DIR, name, f"seed_{train_seed}")
    return name, save_path
