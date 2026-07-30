"""Farmer agent: myopic per-season best response and SOC dynamics.

Equation numbers in this file refer to the paper (`cf_v17.pdf`). See the
"Paper-code mapping" section of the README for the full table.
"""
import logging
import numpy as np
from typing import Dict

from carbon_farming.config import EnvConfig, PracticeParams, FarmerParams, DEFAULT_CONFIG, PRACTICES, FARMER
from carbon_farming.models import FarmerResponse

logger = logging.getLogger(__name__)
_LOG = False

class Farmer:
    def __init__(
        self,
        farm_size: float,
        soc: float,
        adoption_cost_multiplier: float,
        config: EnvConfig = DEFAULT_CONFIG,
        practices: Dict[str, PracticeParams] = PRACTICES,
        farmer_params: FarmerParams = FARMER,
        farmer_id: int = 0,
    ) -> None:
        self.farmer_id = farmer_id
        self.farm_size = farm_size
        self.initial_soc = soc
        self.soc = soc
        self.soc_saturation = farmer_params.soc_saturation
        self.cfg = config
        self.practices = practices
        self.fp = farmer_params
        self.adoption_cost_multiplier = adoption_cost_multiplier

        # Pre-compute practice parameter arrays for vectorized profit calculation
        self._practice_names = list(practices.keys())
        self._n_practices = len(self._practice_names)
        self._base_costs = np.array([practices[a].adoption_cost for a in self._practice_names], dtype=np.float64)
        self._yield_effects = np.array([practices[a].yield_effect for a in self._practice_names], dtype=np.float64)
        self._carbon_effects = np.array([practices[a].carbon_effect for a in self._practice_names], dtype=np.float64)

        # Track how many seasons each action has been continuously active (numpy array)
        self._seasons_active = np.zeros(self._n_practices, dtype=np.float64)

        # Output state (kept as dicts for compatibility with env/aggregator code)
        self.participating_actions: Dict[str, float] = {}
        self.not_participating_actions: Dict[str, float] = {}
        self.changed_actions: Dict[str, float] = {}
        # Numpy version of efforts for update_soil
        self._efforts_array = np.ones(self._n_practices, dtype=np.float64)
        # Last computed costs/yields (set by _compute_profits, read by eval_utils and tests)
        self._last_costs = np.zeros(self._n_practices, dtype=np.float64)
        self._last_yields = np.zeros(self._n_practices, dtype=np.float64)
        # Last profit sums (set by best_response, read by eval_utils)
        self._last_part_sum = 0.0
        self._last_not_part_sum = 0.0

        if _LOG:
            logger.debug(f"[Farmer] __init__: farm_size={farm_size:.4f}, soc={soc:.4f}, adoption_cost_multiplier={adoption_cost_multiplier:.4f}")

    def _compute_profits(self, R: float, action_payments: np.ndarray | None):
        """Vectorized profit calculation across all practices.

        Returns (participating_profits, not_participating_profits, efforts) as numpy arrays.
        """
        # Saturation deficit (1 - C/C_m): the diminishing-returns factor shared by the
        # SOC update, Eq. (12), and the seasonal adoption condition, Eq. (15).
        sat_deficit = max(0.0, 1.0 - self.soc / self.soc_saturation)
        carbon_seq = self._carbon_effects * sat_deficit  # (K,)

        # Adoption cost with ramp-down over t_equilibrium seasons.
        # Eq. (11): cost decays linearly toward its type-scaled equilibrium over T_L seasons.
        # k_star is the effective cost of Eq. (9), theta_j * k_i, with theta_j drawn per
        # farmer in CarbonFarmingEnv.__init__.
        t_eq = 3.0
        ramp = np.maximum(1.0 - self._seasons_active / t_eq, 0.0)
        k_star = self._base_costs * self.adoption_cost_multiplier
        costs = k_star + 0.5 * np.abs(k_star) * ramp  # (K,)

        # Yield: negative yields don't ramp up, positive ones ramp over t_eq
        # Eq. (10): yield ramp-up, y_i * min(t/T_L, 1) for positive effects only.
        ratio = np.clip(self._seasons_active / t_eq, 0.0, 1.0)
        yields = np.where(self._yield_effects < 0, self._yield_effects, self._yield_effects * ratio)  # (K,)

        self._last_costs = costs
        self._last_yields = yields

        # Not-participating profits (baseline: no carbon/action payments).
        # This is the outside-option set S_0 and reservation utility u_0 accompanying Eq. (3).
        not_part = (yields * self.fp.selling_price - costs) * self.farm_size  # (K,)

        # Participating profits
        carbon_payments = carbon_seq * R  # (K,)
        # Eq. (7): effort best response is a threshold policy — full effort when the
        # practice covers its own cost, otherwise the floor effort_low.
        efforts = np.where(yields * self.fp.selling_price + carbon_payments - costs >= 0, self.fp.effort_high, self.fp.effort_low)  # (K,)

        ap = action_payments if action_payments is not None else np.zeros(self._n_practices)
        # Eq. (6), in the seasonal form of Eq. (15). Effort scales yield, cost and carbon,
        # but not the action payment `ap` — it sits outside the `efforts *` product.
        part = (efforts * (yields * self.fp.selling_price - costs + carbon_payments) + ap) * self.farm_size  # (K,)

        return part, not_part, efforts

    def best_response(self, contract: dict, farmer_mrv_cost: float = 0.0) -> FarmerResponse:
        if _LOG:
            logger.debug(f"[Farmer] best_response: evaluating contract keys={list(contract.keys())}")

        # Extract action payments as numpy array (0 if not in contract)
        has_action_payments = False
        ap_array = np.zeros(self._n_practices)
        for idx, name in enumerate(self._practice_names):
            if name in contract:
                ap_array[idx] = float(contract[name])
                has_action_payments = True
        action_payments = ap_array if has_action_payments else None

        R = float(contract['R']) if 'R' in contract else 0.0

        # Vectorized profit computation
        part_profits, not_part_profits, efforts = self._compute_profits(R, action_payments)

        # Build action dicts from arrays (only profitable actions).
        # Eq. (15) (seasonal form of Eq. (3)): practice i is adopted iff it contributes
        # non-negatively. `not_part_mask` is the outside-option set S_0.
        part_mask = part_profits >= 0
        not_part_mask = not_part_profits >= 0
        changed_mask = part_mask & ~not_part_mask

        self.participating_actions = {
            self._practice_names[i]: float(part_profits[i])
            for i in range(self._n_practices) if part_mask[i]
        }
        self.not_participating_actions = {
            self._practice_names[i]: float(not_part_profits[i])
            for i in range(self._n_practices) if not_part_mask[i]
        }
        self.changed_actions = {
            self._practice_names[i]: float(part_profits[i])
            for i in range(self._n_practices) if changed_mask[i]
        }

        participating_profit_sum = float(part_profits[part_mask].sum())
        not_participating_profit_sum = float(not_part_profits[not_part_mask].sum())
        self._last_part_sum = participating_profit_sum
        self._last_not_part_sum = not_participating_profit_sum

        # Farmer is paid on net carbon = gross sequestration - SOC decay.
        # The decomp term (h * soc) is a portfolio-level deduction applied once,
        # not per-action, since decay happens to the total SOC pool.
        #
        # Eq. (16): together with the per-practice carbon payments folded into
        # `part_profits` above, this reconstructs the (C^{t+1} - C^t) * f_j * R^t term.
        # Note Eq. (16) is written with realised carbon, but the *decision* here uses
        # expected carbon (paper: "Farmers make decisions based on the expected carbon
        # sequestered"); realised carbon drives payment via Eq. (17). Not a mismatch.
        decomp_deduction = self.fp.h * self.soc * R * self.farm_size
        overall_utility = participating_profit_sum - not_participating_profit_sum - decomp_deduction - farmer_mrv_cost
        # Individual rationality: accept iff participation weakly beats the outside option
        # (utility is already net of u_0, so the threshold is 0).
        accepted = overall_utility >= 0

        # Store efforts for update_soil
        if accepted:
            self._efforts_array = efforts.copy()
        else:
            self._efforts_array = np.ones(self._n_practices, dtype=np.float64)

        if _LOG:
            action_payments_str = "  ".join(
                f"{self._practice_names[i]}={ap_array[i]:.2f}" for i in range(self._n_practices) if ap_array[i] != 0
            )
            logger.info(
                "[Farmer %d] contract  R=%.2f  farmer_mrv_cost=%.2f  payments=[%s]",
                self.farmer_id, R, farmer_mrv_cost, action_payments_str,
            )
            logger.info(
                "[Farmer %d] response  accepted=%-5s  utility=%+.4f  cost_mult=%.2f  farm_size=%.2f  actions=%s",
                self.farmer_id, accepted, overall_utility,
                self.adoption_cost_multiplier, self.farm_size,
                list(self.participating_actions.keys()) if accepted else [],
            )
            logger.debug(
                f"[Farmer] best_response: not_participating={not_participating_profit_sum:.4f}, "
                f"participating={participating_profit_sum:.4f}, decomp_deduction={decomp_deduction:.4f}, "
                f"mrv={farmer_mrv_cost:.4f}, utility={overall_utility:.4f}, accepted={accepted}"
            )

        # Update consecutive-season streak counters (vectorized)
        final_actions = self.participating_actions if accepted else self.not_participating_actions
        active_mask = np.array([self._practice_names[i] in final_actions for i in range(self._n_practices)])
        self._seasons_active = np.where(active_mask, self._seasons_active + 1, 0.0)

        if _LOG:
            logger.debug(f"[Farmer] best_response: seasons_active={self._seasons_active}")

        return FarmerResponse(
            accepted=accepted,
            actions=self.participating_actions if accepted else self.not_participating_actions,
            changed_actions=self.changed_actions,
            overall_utility=overall_utility,
            farmer_mrv_cost=farmer_mrv_cost,
        )

    def update_soil(self, farmer_actions: Dict[str, float] | None, rng, carbon_obs_std: float) -> float:
        """Stochastic SOC update (Stewart et al. 2007) — Eq. (12).

        C_{t+1} = C_t + I_t * (1 - C_t / C_max) - h * C_t

        Noise is applied to the raw total input before the saturation deficit,
        consistent with the noise-free planning function in first_best_baseline.
        Returns net farm-level SOC change (tCO2e).
        """
        decomp_per_ha = self.fp.h * self.soc
        sat_deficit = max(0.0, 1.0 - self.soc / self.soc_saturation)

        if farmer_actions:
            # Vectorized: sum carbon_effect * effort for active actions.
            # Eq. (13): realised input I_j^t is the effort-weighted practice contributions
            # plus a Gaussian shock. The shock is what breaks the effort->outcome link and
            # makes effort non-contractible.
            active_mask = np.array([name in farmer_actions for name in self._practice_names])
            true_input_per_ha = float((self._carbon_effects * self._efforts_array * active_mask).sum())
            actual_input_per_ha = float(true_input_per_ha + rng.normal(0.0, carbon_obs_std))
            delta_soc = actual_input_per_ha * sat_deficit - decomp_per_ha
            if _LOG:
                logger.debug(
                    f"[Farmer] update_soil: true_input/ha={true_input_per_ha:.4f}, "
                    f"actual_input/ha={actual_input_per_ha:.4f}, "
                    f"noise={actual_input_per_ha - true_input_per_ha:.4f}, "
                    f"sat_deficit={sat_deficit:.4f}, decomp/ha={decomp_per_ha:.4f}, "
                    f"delta_soc={delta_soc:.4f}"
                )
        else:
            delta_soc = -decomp_per_ha
            if _LOG:
                logger.debug(f"[Farmer] update_soil: no actions, decomp/ha={decomp_per_ha:.4f}")

        old_soc = self.soc
        # Eq. (12): the max(0, .) floor keeps the SOC stock non-negative.
        self.soc = max(0.0, self.soc + delta_soc)
        # (C_j^{t+1} - C_j^t) * f_j — the net farm-level carbon that Eq. (17) prices.
        actual_seq = (self.soc - old_soc) * self.farm_size

        if _LOG:
            logger.debug(f"[Farmer] update_soil: soc {old_soc:.4f} -> {self.soc:.4f}")
        return actual_seq

    def reset(self) -> None:
        if _LOG:
            logger.debug(f"[Farmer] reset: soc {self.soc:.4f} -> {self.initial_soc:.4f}")
        self.soc = self.initial_soc
        self._seasons_active = np.zeros(self._n_practices, dtype=np.float64)
        self.participating_actions = {}
        self.not_participating_actions = {}
        self.changed_actions = {}
        self._efforts_array = np.ones(self._n_practices, dtype=np.float64)
        self._last_costs = np.zeros(self._n_practices, dtype=np.float64)
        self._last_yields = np.zeros(self._n_practices, dtype=np.float64)
        self._last_part_sum = 0.0
        self._last_not_part_sum = 0.0

