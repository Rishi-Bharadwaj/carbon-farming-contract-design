"""Aggregator: RL observation/action spaces and the per-season reward.

Equation numbers in this file refer to the paper (`cf_v17.pdf`). See the
"Paper-code mapping" section of the README for the full table.
"""
import logging
import numpy as np
from gymnasium import spaces

from carbon_farming.config import EnvConfig, DEFAULT_CONFIG, PRACTICES
from carbon_farming.models import RewardBreakdown
from carbon_farming.utils import scale_reward

logger = logging.getLogger(__name__)
_LOG = False


class Aggregator:

    def __init__(self, config: EnvConfig = DEFAULT_CONFIG) -> None:
        self.cfg = config
        self.utility = 0.0
        if _LOG:
            logger.debug(f"[Aggregator] __init__: contract_type={config.contract_type}, num_farmers={config.num_farmers}")

    def get_observation_space(self, num_practices: int) -> spaces.Dict:
        """Eq. (14): the aggregate observation o^t.

        Keys map to paper symbols as: season -> tau^t, farm_size -> f_bar,
        soil_carbon -> SOC_bar^t, carbon_seq_prev -> c_bar^t, prev_actions -> d_bar^t,
        prev_accepted -> rho_bar^t. Farmer types theta_j are deliberately absent,
        which is what makes the setting adverse-selection.
        """
        K = num_practices
        obs_space = spaces.Dict({
            "farm_size":         spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32),
            "soil_carbon":       spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32),
            "carbon_seq_prev":   spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32),
            "season":            spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32),
            "prev_actions":      spaces.Box(low=0, high=1, shape=(K,), dtype=np.float32),
            "prev_accepted":     spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32),
        })
        return obs_space

    def get_action_space(self) -> spaces.Dict:
        """The pooled contract the aggregator offers each season.

        `hybrid` is the paper's (a, alpha, R); `action` is the action-based contract
        (a, alpha) of the Action-Based Contract definition; `result-based` drops the
        per-practice payments. Raw [-1, 1] outputs are mapped to contract ranges by
        utils.scale_action.
        """
        action_space: dict[str, spaces.Space] = {a: spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32) for a in PRACTICES}
        split_spaces: dict[str, spaces.Space] = {
            "mrv_split": spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
        }
        if self.cfg.contract_type == "hybrid":
            action_space["R"] = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
            action_space.update(split_spaces)
            result = spaces.Dict(action_space)
        elif self.cfg.contract_type == "action":
            action_space.update(split_spaces)
            result = spaces.Dict(action_space)
        else:
            result = spaces.Dict({
                "R": spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
                **split_spaces,
            })
        return result

    def reward(
        self,
        contract: dict,
        accepted: np.ndarray,
        adopted_actions: np.ndarray,
        carbon_sequestered: np.ndarray,
        farm_sizes: np.ndarray,
        mrv_costs: np.ndarray,
        practice_list: list[str],
    ) -> tuple[float, RewardBreakdown]:
        if _LOG:
            logger.debug(f"[Aggregator] reward: num_accepted={int(accepted.sum())}, carbon_sequestered={carbon_sequestered}")

        # Eq. (17), term by term. The single-season antecedents are Eq. (8) (with moral
        # hazard) and Eq. (4) (without); this is the multi-season form, priced on net
        # carbon after saturation and decomposition and summed over the population.

        # (1 - alpha^t) * m_j, summed over accepting farmers only.
        mrv_split      = float(contract.get('mrv_split', 0.0))
        aggregator_mrv = float((mrv_costs * accepted).sum()) * (1 - mrv_split)
        if _LOG:
            logger.debug(f"[Aggregator] reward: mrv_split={mrv_split:.4f}, aggregator_mrv={aggregator_mrv:.4f}")

        # P * sum_j f_j (C_j^{t+1} - C_j^t); carbon_sequestered already carries the f_j factor.
        total_carbon = float(carbon_sequestered.sum())
        revenue      = self.cfg.carbon_market_price * total_carbon
        R = float(contract.get('R', 0.0))
        # R^t * sum_j f_j (C_j^{t+1} - C_j^t); with `revenue` this forms the f_j(P - R^t)(.) term.
        # Floored at 0: negative net sequestration should never turn into the
        # aggregator collecting a payment from farmers (there is no such transfer).
        # The floor is an implementation guard with no counterpart in Eq. (17).
        carbon_costs = max(R * total_carbon, 0.0)

        # Vectorized action costs: payment * farm_size for each adopted action of accepted farmers
        # f_j * sum_{i in S_j^t} a_i^t, summed over accepting farmers.
        action_payments = np.array([float(contract.get(p, 0.0)) for p in practice_list])  # (K,)
        # (N, K) * (K,) * (N, 1) * (N, 1) -> (N, K) -> scalar
        action_costs = float(((adopted_actions * action_payments) * farm_sizes[:, None] * accepted[:, None]).sum())

        # r^t, the assembled Eq. (17) reward.
        profit = revenue - aggregator_mrv - carbon_costs - action_costs
        self.utility = scale_reward(profit)

        breakdown = RewardBreakdown(
            revenue=revenue,
            aggregator_mrv_cost=aggregator_mrv,
            carbon_payment_cost=carbon_costs,
            action_payment_cost=action_costs,
            profit=profit,
            utility=self.utility,
            n_accepted=int(accepted.sum()),
        )

        if _LOG:
            logger.debug(
                f"[Aggregator] reward: revenue={revenue:.4f}, aggregator_mrv={aggregator_mrv:.4f}, "
                f"R={R:.4f}, carbon_costs={carbon_costs:.4f}, action_costs={action_costs:.4f}"
            )
            logger.debug(f"[Aggregator] reward: profit={profit:.4f}, utility={self.utility:.4f}")
            logger.info(
                "reward_breakdown: revenue=%.2f mrv=%.2f carbon_cost=%.2f "
                "action_cost=%.2f profit=%.2f utility=%.4f accepted=%d",
                revenue, aggregator_mrv, carbon_costs,
                action_costs, profit, self.utility, int(accepted.sum()),
            )
        return self.utility, breakdown
