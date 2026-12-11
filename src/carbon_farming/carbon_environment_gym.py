"""Gymnasium environment wiring the farmer population and aggregator into the season loop.

Equation numbers in this file refer to the paper (`cf_v17.pdf`). See the
"Paper-code mapping" section of the README for the full table.
"""
import logging
import gymnasium as gym
import numpy as np

from carbon_farming.config import EnvConfig, DEFAULT_CONFIG, PRACTICES
from carbon_farming.aggregator import Aggregator
from carbon_farming.farmer import Farmer
from carbon_farming.models import SeasonSummary
from carbon_farming.utils import scale_action_dict, calculate_mrv_costs

logger = logging.getLogger(__name__)
_LOG = False

_PRACTICE_LIST = list(PRACTICES.keys())
_NUM_PRACTICES  = len(PRACTICES)


class CarbonFarmingEnv(gym.Env):

    def __init__(self, seed: int | None = None, config: EnvConfig = DEFAULT_CONFIG) -> None:
        self.cfg = config
        if _LOG:
            logger.debug(
                f"[GymEnv] __init__: num_farmers={config.num_farmers}, "
                f"contract_type={config.contract_type}, seed={seed}"
            )
        fp = config.farmer_params
        rng = np.random.default_rng(seed=seed)

        self._episode_count = 0
        self.season_count   = 0

        self.aggregator = Aggregator(config=config)
        # Population draw, fixed for the episode: farm size f_j, initial SOC C_j^0, and the
        # private cost type theta_j ~ U[0,1] of Eq. (9). theta_j is never revealed to the
        # aggregator, which is the adverse-selection friction.
        self.farmers = [
            Farmer(
                farm_size=float(rng.uniform(fp.farm_size_min, fp.farm_size_max)),
                soc=float(rng.uniform(fp.farmer_soc_min, fp.farmer_soc_max)),
                adoption_cost_multiplier=float(rng.uniform(fp.adoption_cost_low, fp.adoption_cost_high)),
                config=config,
                farmer_params=fp,
                farmer_id=i,
            )
            for i in range(config.num_farmers)
        ]
        self.farm_sizes = np.array([f.farm_size for f in self.farmers])
        # Eq. (1): per-farm MRV cost m_j, fixed by farm size and so precomputed once.
        self._mrv_costs = np.array([calculate_mrv_costs(s, config.mrv) for s in self.farm_sizes])
        if _LOG:
            logger.debug(f"[GymEnv] __init__: created {len(self.farmers)} farmers, farm_sizes={self.farm_sizes}")

        # State tracking for observations
        self._prev_carbon_seq      = np.zeros(config.num_farmers, dtype=np.float32)
        self._prev_adopted_actions = np.zeros((config.num_farmers, _NUM_PRACTICES), dtype=np.float32)
        self._prev_accepted        = np.zeros(config.num_farmers, dtype=np.float32)

        self.observation_space = self.aggregator.get_observation_space(num_practices=_NUM_PRACTICES)
        self.action_space      = self.aggregator.get_action_space()
        if _LOG:
            logger.debug(f"[GymEnv] __init__: observation_space={self.observation_space}, action_space={self.action_space}")

    def _get_obs(self) -> dict:
        """Eq. (14): the aggregate observation o^t.

        The divisions by 10, soc_sat and 50 are the paper's "normalised to approximately
        [0,1] for training stability"; they carry no modelling content.
        """
        soc_sat = self.cfg.farmer_params.soc_saturation  # 200
        obs = {
            "farm_size":         np.array([self.farm_sizes.mean() / 10.0], dtype=np.float32),
            "soil_carbon":       np.array([np.mean([f.soc for f in self.farmers]) / soc_sat], dtype=np.float32),
            "carbon_seq_prev":   np.clip(np.array([self._prev_carbon_seq.mean() / 50.0], dtype=np.float32), 0.0, 1.0),
            "season":            np.array([self.season_count / self.cfg.num_seasons], dtype=np.float32),
            "prev_actions":      self._prev_adopted_actions.mean(axis=0).astype(np.float32),
            "prev_accepted":     np.array([self._prev_accepted.mean()], dtype=np.float32),
        }
        if _LOG:
            logger.debug(
                f"[GymEnv] _get_obs: soil_carbon={obs['soil_carbon'].flatten().tolist()}, "
                f"season={self.season_count}, carbon_seq_prev={self._prev_carbon_seq.tolist()}"
            )
        return obs

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        super().reset(seed=seed, options=options)
        self._episode_count += 1
        for farmer in self.farmers:
            farmer.reset()
        self.season_count          = 0
        self._prev_carbon_seq      = np.zeros(self.cfg.num_farmers, dtype=np.float32)
        self._prev_adopted_actions = np.zeros((self.cfg.num_farmers, _NUM_PRACTICES), dtype=np.float32)
        self._prev_accepted        = np.zeros(self.cfg.num_farmers, dtype=np.float32)
        if _LOG:
            logger.debug(f"[GymEnv] reset: episode={self._episode_count}")
            logger.info("episode_start ep=%d", self._episode_count, extra={"episode": self._episode_count})
        return self._get_obs(), {}

    def step(self, action: dict) -> tuple[dict, float, bool, bool, dict]:
        action = scale_action_dict(action, self.cfg)
        if _LOG:
            logger.debug(f"[GymEnv] step: season={self.season_count}, action={action}")

        N, K = self.cfg.num_farmers, _NUM_PRACTICES
        accepted        = np.zeros(N, dtype=np.float32)
        adopted_actions = np.zeros((N, K), dtype=np.float32)
        carbon_seq_arr  = np.zeros(N, dtype=np.float32)
        utilities       = np.zeros(N, dtype=np.float32)

        mrv_split = action.get('mrv_split', 0.0)

        # Farmers best-respond myopically to the pooled contract: adoption set per Eq. (15),
        # participation per Eq. (16). alpha^t * m_j is the farmer's MRV share.
        for i, farmer in enumerate(self.farmers):
            response = farmer.best_response(action, farmer_mrv_cost=self._mrv_costs[i] * mrv_split)
            utilities[i] = response.overall_utility

            if response.accepted:
                accepted[i] = 1.0
                adopted_actions[i] = [p in response.actions for p in _PRACTICE_LIST]
                carbon_seq_arr[i] = farmer.update_soil(response.actions, self.np_random, self.cfg.carbon_obs_std)
            else:
                farmer.update_soil(response.actions, self.np_random, self.cfg.carbon_obs_std)

            if _LOG:
                logger.debug(
                    f"[GymEnv] step: farmer_{i} accepted={response.accepted}, "
                    f"actions={list(response.actions.keys())}, carbon_seq={carbon_seq_arr[i]:.4f}"
                )

        if _LOG:
            logger.debug(
                f"[GymEnv] step: adoption_rate={int(accepted.sum())}/{N}, "
                f"total_carbon={carbon_seq_arr.sum():.4f}"
            )

        # Eq. (17): per-season aggregator reward r^t.
        reward, breakdown = self.aggregator.reward(
            action, accepted, adopted_actions, carbon_seq_arr,
            self.farm_sizes, self._mrv_costs, _PRACTICE_LIST,
        )

        # Reward shaping: penalise rejections so the agent gets gradient signal.
        # Training-only shaping with no counterpart in Eq. (17) — it is annealed to 0 by
        # the final curriculum phase, so reported results are on the unshaped reward.
        n_rejected = N - int(accepted.sum())
        if n_rejected > 0:
            reward -= self.cfg.rejection_penalty * n_rejected

        if _LOG:
            logger.debug(f"[GymEnv] step: reward={reward:.4f}")

        # --- Update per-step state for next observation ---
        self._prev_carbon_seq      = carbon_seq_arr
        self._prev_adopted_actions = adopted_actions
        self._prev_accepted        = accepted

        self.season_count += 1
        obs  = self._get_obs()
        done = self.season_count >= self.cfg.num_seasons

        adoption_rate = float(accepted.mean())
        total_carbon  = float(carbon_seq_arr.sum())

        summary = SeasonSummary(
            episode=self._episode_count,
            season=self.season_count,
            adoption_rate=adoption_rate,
            total_carbon=total_carbon,
            reward=reward,
            breakdown=breakdown,
        )

        if _LOG:
            logger.info(
                "season_end ep=%d s=%d adopted=%.0f%% carbon=%.3f reward=%.4f",
                self._episode_count, self.season_count,
                adoption_rate * 100, total_carbon, reward,
                extra={
                    "episode":       self._episode_count,
                    "season":        self.season_count,
                    "adoption_rate": adoption_rate,
                    "total_carbon":  total_carbon,
                    "reward":        reward,
                },
            )

        info = {
            "adoption_rate":  adoption_rate,
            "total_carbon":   total_carbon,
            "acceptances":    accepted,
            "farmer_utilities": utilities,
            "season_summary": summary,
        }
        if _LOG:
            logger.debug(f"[GymEnv] step: done={done}, info keys={list(info.keys())}")
        return obs, reward, done, False, info
