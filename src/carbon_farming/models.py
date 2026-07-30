from dataclasses import dataclass
from typing import Dict


@dataclass
class FarmerResponse:
    accepted:        bool
    actions:         Dict[str, float]   # actions taken this season
    changed_actions: Dict[str, float]   # additionality: only taken due to contract
    overall_utility: float              # utility net of the outside option; negative iff rejected
    farmer_mrv_cost: float


@dataclass
class RewardBreakdown:
    revenue:             float
    aggregator_mrv_cost: float
    carbon_payment_cost: float
    action_payment_cost: float
    profit:              float
    utility:             float    # = profit / 1e3
    n_accepted:          int

    @property
    def total_cost(self) -> float:
        return self.aggregator_mrv_cost + self.carbon_payment_cost + self.action_payment_cost


@dataclass
class SeasonSummary:
    episode:       int
    season:        int
    adoption_rate: float
    total_carbon:  float
    reward:        float
    breakdown:     RewardBreakdown
