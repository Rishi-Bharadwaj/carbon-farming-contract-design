import logging
import numpy as np
from gymnasium import spaces
from typing import Dict, List

from carbon_farming.config import EnvConfig, DEFAULT_CONFIG, PRACTICES
from carbon_farming.models import RewardBreakdown
from carbon_farming.utils import scale_reward, calculate_mrv_costs

logger = logging.getLogger(__name__)
_LOG = False


class Aggregator:

    def __init__(self, config: EnvConfig = DEFAULT_CONFIG) -> None:
        self.cfg = config
        self.utility = 0.0
        if _LOG:
            logger.debug(f"[Aggregator] __init__: contract_type={config.contract_type}, num_farmers={config.num_farmers}")

    def get_observation_space(self, num_practices: int) -> spaces.Dict:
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

        mrv_split      = float(contract.get('mrv_split', 0.0))
        aggregator_mrv = float((mrv_costs * accepted).sum()) * (1 - mrv_split)
        if _LOG:
            logger.debug(f"[Aggregator] reward: mrv_split={mrv_split:.4f}, aggregator_mrv={aggregator_mrv:.4f}")

        total_carbon = float(carbon_sequestered.sum())
        revenue      = self.cfg.carbon_market_price * total_carbon
        R = float(contract.get('R', 0.0))
        # Floored at 0: negative net sequestration should never turn into the
        # aggregator collecting a payment from farmers (there is no such transfer).
        carbon_costs = max(R * total_carbon, 0.0)

        # Vectorized action costs: payment * farm_size for each adopted action of accepted farmers
        action_payments = np.array([float(contract.get(p, 0.0)) for p in practice_list])  # (K,)
        # (N, K) * (K,) * (N, 1) * (N, 1) -> (N, K) -> scalar
        action_costs = float(((adopted_actions * action_payments) * farm_sizes[:, None] * accepted[:, None]).sum())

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
