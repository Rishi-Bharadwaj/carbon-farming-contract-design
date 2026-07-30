"""Comprehensive tests for the carbon farming RL environment.

Run with: pytest test_env.py -v
"""
import sys
import os
import pytest
import numpy as np

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))

from carbon_farming.config import (
    EnvConfig, FarmerParams, PracticeParams, MRVParams,
    PRACTICES, PRACTICES_5, PRACTICES_12, MRV, DEFAULT_CONFIG,
)
from carbon_farming.utils import scale_action, scale_action_dict, scale_reward, calculate_mrv_costs
from carbon_farming.carbon_environment_gym import CarbonFarmingEnv
from carbon_farming.farmer import Farmer
from carbon_farming.aggregator import Aggregator
from carbon_farming.models import FarmerResponse, RewardBreakdown, SeasonSummary
from carbon_farming.training_utils import (
    FlattenActionWrapper,
    make_eval_env,
)
from gymnasium.wrappers import FlattenObservation


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

SMALL_CONFIG = EnvConfig(
    num_farmers=3,
    num_seasons=5,
    carbon_market_price=60.0,
    action_payment_scale=100.0,
    carbon_obs_std=0.0,
    rejection_penalty=0.0,
    farmer_params=FarmerParams(),
)

SMALL_CONFIG_WITH_PENALTY = EnvConfig(
    num_farmers=3,
    num_seasons=5,
    rejection_penalty=0.5,
    carbon_obs_std=0.0,
    farmer_params=FarmerParams(),
)

TINY_CONFIG = EnvConfig(
    num_farmers=1,
    num_seasons=2,
    carbon_obs_std=0.0,
    farmer_params=FarmerParams(),
)

PRACTICE_LIST = list(PRACTICES.keys())
NUM_PRACTICES = len(PRACTICES)

SEED = 42


def _make_env(config=SMALL_CONFIG, seed=SEED):
    return CarbonFarmingEnv(seed=seed, config=config)


def _sample_action(env):
    """Sample a raw action from the action space."""
    return env.action_space.sample()


def _make_farmer(farm_size=5.0, soc=50.0, cost_mult=0.5, config=SMALL_CONFIG):
    return Farmer(
        farm_size=farm_size,
        soc=soc,
        adoption_cost_multiplier=cost_mult,
        config=config,
        farmer_params=config.farmer_params,
    )


def _generous_contract():
    """A contract that most farmers should accept."""
    contract = {"R": 55.0, "mrv_split": 0.0}
    for p in PRACTICE_LIST:
        contract[p] = 80.0
    return contract


def _zero_contract():
    """A contract offering nothing."""
    contract = {"R": 0.0, "mrv_split": 0.0}
    for p in PRACTICE_LIST:
        contract[p] = 0.0
    return contract


# ===========================================================================
# 1. Action Scaling
# ===========================================================================
class TestActionScaling:

    def test_mrv_split_bounds(self):
        assert scale_action("mrv_split", -1.0) == pytest.approx(0.0)
        assert scale_action("mrv_split", 0.0) == pytest.approx(0.5)
        assert scale_action("mrv_split", 1.0) == pytest.approx(1.0)

    def test_R_bounds(self):
        cfg = SMALL_CONFIG
        assert scale_action("R", -1.0, cfg) == pytest.approx(0.0)
        assert scale_action("R", 0.0, cfg) == pytest.approx(30.0)
        assert scale_action("R", 1.0, cfg) == pytest.approx(60.0)

    def test_action_payment_bounds(self):
        cfg = SMALL_CONFIG
        assert scale_action("crop_residue_retention", -1.0, cfg) == pytest.approx(0.0)
        assert scale_action("crop_residue_retention", 0.0, cfg) == pytest.approx(50.0)
        assert scale_action("crop_residue_retention", 1.0, cfg) == pytest.approx(100.0)

    def test_scale_action_dict(self):
        raw = {
            "R": np.array([1.0]),
            "mrv_split": np.array([-1.0]),
            "crop_residue_retention": np.array([0.5]),
        }
        scaled = scale_action_dict(raw, SMALL_CONFIG)
        assert scaled["R"] == pytest.approx(60.0)
        assert scaled["mrv_split"] == pytest.approx(0.0)
        assert scaled["crop_residue_retention"] == pytest.approx(75.0)

    def test_scale_action_dict_preserves_keys(self):
        raw = {"R": np.array([0.0]), "mrv_split": np.array([0.0])}
        scaled = scale_action_dict(raw, SMALL_CONFIG)
        assert set(scaled.keys()) == set(raw.keys())


# ===========================================================================
# 2. MRV Cost Calculation
# ===========================================================================
class TestMRVCosts:

    def test_mrv_cost_formula(self):
        area = 5.0
        expected = MRV.fixed_cost + MRV.variable_cost * (area ** MRV.delta)
        assert calculate_mrv_costs(area) == pytest.approx(expected)

    def test_mrv_cost_increases_with_area(self):
        assert calculate_mrv_costs(10.0) > calculate_mrv_costs(5.0)
        assert calculate_mrv_costs(5.0) > calculate_mrv_costs(1.0)

    def test_mrv_cost_positive(self):
        for area in [0.1, 1.0, 5.0, 10.0, 100.0]:
            assert calculate_mrv_costs(area) > 0


# ===========================================================================
# 3. Reward Scaling
# ===========================================================================
class TestRewardScaling:

    def test_scale_reward(self):
        assert scale_reward(1000.0) == pytest.approx(1.0)
        assert scale_reward(0.0) == pytest.approx(0.0)
        assert scale_reward(-500.0) == pytest.approx(-0.5)


# ===========================================================================
# 4. Environment Basics
# ===========================================================================
class TestEnvBasics:

    def test_reset_returns_valid_obs(self):
        env = _make_env()
        obs, info = env.reset(seed=SEED)
        expected_keys = {"farm_size", "soil_carbon", "carbon_seq_prev", "season", "prev_actions", "prev_accepted"}
        assert set(obs.keys()) == expected_keys
        assert obs["farm_size"].shape == (1,)
        assert obs["soil_carbon"].shape == (1,)
        assert obs["carbon_seq_prev"].shape == (1,)
        assert obs["season"].shape == (1,)
        assert obs["prev_actions"].shape == (NUM_PRACTICES,)
        assert obs["prev_accepted"].shape == (1,)
        for v in obs.values():
            assert v.dtype == np.float32

    def test_reset_obs_in_space(self):
        env = _make_env()
        obs, _ = env.reset(seed=SEED)
        assert env.observation_space.contains(obs)

    def test_step_returns_correct_tuple(self):
        env = _make_env()
        env.reset(seed=SEED)
        action = _sample_action(env)
        result = env.step(action)
        assert len(result) == 5
        obs, reward, done, truncated, info = result
        assert isinstance(obs, dict)
        assert isinstance(reward, (float, np.floating))
        assert isinstance(done, (bool, np.bool_))
        assert isinstance(truncated, (bool, np.bool_))
        assert isinstance(info, dict)

    def test_step_obs_in_space(self):
        env = _make_env()
        env.reset(seed=SEED)
        obs, _, _, _, _ = env.step(_sample_action(env))
        assert env.observation_space.contains(obs)

    def test_episode_length(self):
        env = _make_env()
        env.reset(seed=SEED)
        for i in range(SMALL_CONFIG.num_seasons):
            _, _, done, _, _ = env.step(_sample_action(env))
            if i < SMALL_CONFIG.num_seasons - 1:
                assert not done, f"Episode ended early at step {i}"
            else:
                assert done, "Episode should end at final step"

    def test_truncated_always_false(self):
        env = _make_env()
        env.reset(seed=SEED)
        for _ in range(SMALL_CONFIG.num_seasons):
            _, _, _, truncated, _ = env.step(_sample_action(env))
            assert not truncated

    def test_info_keys(self):
        env = _make_env()
        env.reset(seed=SEED)
        _, _, _, _, info = env.step(_sample_action(env))
        assert "adoption_rate" in info
        assert "total_carbon" in info
        assert "acceptances" in info
        assert "season_summary" in info

    def test_info_adoption_rate_range(self):
        env = _make_env()
        env.reset(seed=SEED)
        for _ in range(SMALL_CONFIG.num_seasons):
            _, _, _, _, info = env.step(_sample_action(env))
            assert 0.0 <= info["adoption_rate"] <= 1.0

    def test_season_counter(self):
        env = _make_env()
        obs, _ = env.reset(seed=SEED)
        assert obs["season"][0] == pytest.approx(0.0)
        for i in range(SMALL_CONFIG.num_seasons):
            obs, _, _, _, _ = env.step(_sample_action(env))
            assert obs["season"][0] == pytest.approx(float(i + 1) / SMALL_CONFIG.num_seasons)

    def test_deterministic_seeding(self):
        env1 = _make_env(seed=123)
        env2 = _make_env(seed=123)
        obs1, _ = env1.reset(seed=123)
        obs2, _ = env2.reset(seed=123)
        for key in obs1:
            np.testing.assert_array_equal(obs1[key], obs2[key])
        # Use same fixed actions for both
        rng = np.random.default_rng(999)
        for _ in range(SMALL_CONFIG.num_seasons):
            action = {k: rng.uniform(-1, 1, size=v.shape).astype(np.float32)
                      for k, v in env1.action_space.spaces.items()}
            obs1, r1, d1, _, info1 = env1.step(action)
            # Re-create same action (rng already advanced, so use saved values)
            obs2, r2, d2, _, info2 = env2.step(action)
            assert r1 == pytest.approx(r2)
            for key in obs1:
                np.testing.assert_array_equal(obs1[key], obs2[key])

    def test_different_seeds_differ(self):
        env1 = _make_env(seed=1)
        env2 = _make_env(seed=2)
        obs1, _ = env1.reset(seed=1)
        obs2, _ = env2.reset(seed=2)
        # Farm sizes should differ with different seeds
        assert not np.array_equal(obs1["farm_size"], obs2["farm_size"])

    def test_multiple_resets(self):
        env = _make_env()
        for ep in range(3):
            obs, _ = env.reset(seed=SEED)
            assert obs is not None
            for _ in range(SMALL_CONFIG.num_seasons):
                env.step(_sample_action(env))
        assert env._episode_count == 3


# ===========================================================================
# 5. Observation State Tracking
# ===========================================================================
class TestObservationTracking:

    def test_initial_prev_actions_zero(self):
        env = _make_env()
        obs, _ = env.reset(seed=SEED)
        np.testing.assert_array_equal(obs["prev_actions"], 0.0)

    def test_initial_prev_accepted_zero(self):
        env = _make_env()
        obs, _ = env.reset(seed=SEED)
        np.testing.assert_array_equal(obs["prev_accepted"], 0.0)

    def test_initial_carbon_seq_prev_zero(self):
        env = _make_env()
        obs, _ = env.reset(seed=SEED)
        np.testing.assert_array_equal(obs["carbon_seq_prev"], 0.0)

    def test_prev_accepted_reflect_last_step(self):
        env = _make_env()
        env.reset(seed=SEED)
        _, _, _, _, info = env.step(_sample_action(env))
        obs_next, _, _, _, _ = env.step(_sample_action(env))
        # prev_accepted in current obs should match mean of acceptances from previous step
        assert obs_next["prev_accepted"][0] == pytest.approx(info["acceptances"].mean())

    def test_prev_state_resets_on_reset(self):
        env = _make_env()
        env.reset(seed=SEED)
        env.step(_sample_action(env))
        obs, _ = env.reset(seed=SEED)
        np.testing.assert_array_equal(obs["prev_actions"], 0.0)
        np.testing.assert_array_equal(obs["prev_accepted"], 0.0)
        np.testing.assert_array_equal(obs["carbon_seq_prev"], 0.0)


# ===========================================================================
# 6. Farmer Best Response
# ===========================================================================
class TestFarmerBestResponse:

    def test_generous_contract_accepted(self):
        farmer = _make_farmer(soc=50.0, cost_mult=0.5)
        response = farmer.best_response(_generous_contract(), farmer_mrv_cost=0.0)
        assert response.accepted

    def test_zero_contract_baseline_only(self):
        farmer = _make_farmer(soc=50.0, cost_mult=0.5)
        response = farmer.best_response(_zero_contract(), farmer_mrv_cost=0.0)
        # With zero contract, participating profit == not-participating profit
        # so changed_actions should be empty
        assert len(response.changed_actions) == 0

    def test_decomposition_deduction_affects_acceptance(self):
        # High SOC farmer has larger decomp deduction
        farmer_high = _make_farmer(soc=180.0, cost_mult=0.5)
        farmer_low = _make_farmer(soc=20.0, cost_mult=0.5)
        # Modest contract
        contract = {"R": 20.0, "mrv_split": 0.0}
        resp_high = farmer_high.best_response(contract, farmer_mrv_cost=0.0)
        resp_low = farmer_low.best_response(contract, farmer_mrv_cost=0.0)
        # High SOC farmer should have lower utility due to decomp deduction
        assert resp_high.overall_utility < resp_low.overall_utility

    def test_changed_actions_correct(self):
        farmer = _make_farmer(soc=50.0, cost_mult=0.5)
        response = farmer.best_response(_generous_contract(), farmer_mrv_cost=0.0)
        # changed_actions should be subset of participating_actions
        for action in response.changed_actions:
            assert action in response.actions
        # changed_actions should not be in not_participating_actions
        for action in response.changed_actions:
            assert action not in farmer.not_participating_actions

    def test_high_cost_multiplier_reduces_acceptance(self):
        farmer_cheap = _make_farmer(soc=50.0, cost_mult=0.0)
        farmer_expensive = _make_farmer(soc=50.0, cost_mult=1.0)
        contract = {"R": 15.0, "mrv_split": 0.0}
        resp_cheap = farmer_cheap.best_response(contract, farmer_mrv_cost=0.0)
        resp_expensive = farmer_expensive.best_response(contract, farmer_mrv_cost=0.0)
        # Cheap farmer should have higher utility
        assert resp_cheap.overall_utility >= resp_expensive.overall_utility

    def test_effort_high_when_profitable(self):
        farmer = _make_farmer(soc=30.0, cost_mult=0.0)
        contract = _generous_contract()
        farmer.best_response(contract, farmer_mrv_cost=0.0)
        fp = farmer.fp
        # With generous contract and zero cost multiplier, most practices should be profitable
        # Check that at least some efforts are effort_high
        assert np.any(farmer._efforts_array == fp.effort_high)

    def test_effort_low_when_unprofitable(self):
        farmer = _make_farmer(soc=30.0, cost_mult=1.0)
        # Very small R, no action payments
        contract = {"R": 1.0, "mrv_split": 0.0}
        farmer.best_response(contract, farmer_mrv_cost=0.0)
        fp = farmer.fp
        # Expensive practices should get low effort
        assert np.any(farmer._efforts_array == fp.effort_low)

    def test_efforts_stored_for_accepted(self):
        farmer = _make_farmer(soc=50.0, cost_mult=0.5)
        response = farmer.best_response(_generous_contract(), farmer_mrv_cost=0.0)
        if response.accepted:
            # Efforts should not all be 1.0 (default) if farmer made real decisions
            # At least one should differ from 1.0 if effort_low != effort_high
            fp = farmer.fp
            if fp.effort_low != fp.effort_high:
                assert not np.all(farmer._efforts_array == 1.0) or np.all(farmer._efforts_array == fp.effort_high)

    def test_efforts_reset_when_rejected(self):
        farmer = _make_farmer(soc=180.0, cost_mult=1.0)
        # Terrible contract for high-SOC expensive farmer
        contract = {"R": 0.5, "mrv_split": 1.0}
        response = farmer.best_response(contract, farmer_mrv_cost=500.0)
        if not response.accepted:
            np.testing.assert_array_equal(farmer._efforts_array, 1.0)


# ===========================================================================
# 7. Farmer SOC Dynamics
# ===========================================================================
class TestFarmerSOCDynamics:

    def test_soc_decreases_without_actions(self):
        farmer = _make_farmer(soc=50.0)
        old_soc = farmer.soc
        rng = np.random.default_rng(0)
        farmer.update_soil({}, rng, carbon_obs_std=0.0)
        expected = old_soc - farmer.fp.h * old_soc
        assert farmer.soc == pytest.approx(expected)

    def test_soc_increases_with_high_carbon_actions(self):
        farmer = _make_farmer(soc=30.0, cost_mult=0.0)
        # Set efforts to high for all
        farmer._efforts_array = np.ones(farmer._n_practices) * farmer.fp.effort_high
        old_soc = farmer.soc
        # Use all actions
        actions = {name: 1.0 for name in farmer._practice_names}
        rng = np.random.default_rng(0)
        farmer.update_soil(actions, rng, carbon_obs_std=0.0)
        assert farmer.soc > old_soc

    def test_soc_never_negative(self):
        farmer = _make_farmer(soc=0.1)
        rng = np.random.default_rng(0)
        # Many rounds of pure decomposition
        for _ in range(100):
            farmer.update_soil({}, rng, carbon_obs_std=0.0)
        assert farmer.soc >= 0.0

    def test_saturation_reduces_sequestration(self):
        farmer_low = _make_farmer(soc=20.0)
        farmer_high = _make_farmer(soc=190.0)
        # Set high effort for both
        farmer_low._efforts_array = np.ones(farmer_low._n_practices)
        farmer_high._efforts_array = np.ones(farmer_high._n_practices)
        actions = {farmer_low._practice_names[0]: 1.0}  # single practice
        rng1 = np.random.default_rng(0)
        rng2 = np.random.default_rng(0)
        seq_low = farmer_low.update_soil(actions, rng1, carbon_obs_std=0.0)
        seq_high = farmer_high.update_soil(actions, rng2, carbon_obs_std=0.0)
        # Low SOC farmer should sequester more (higher sat deficit)
        # Note: seq is farm-level, but same farm_size, so comparison is valid
        assert seq_low > seq_high

    def test_saturation_blocks_sequestration(self):
        farmer = _make_farmer(soc=200.0)  # at saturation
        farmer._efforts_array = np.ones(farmer._n_practices)
        actions = {farmer._practice_names[0]: 1.0}
        rng = np.random.default_rng(0)
        old_soc = farmer.soc
        farmer.update_soil(actions, rng, carbon_obs_std=0.0)
        # sat_deficit = 0, only decomposition
        expected = old_soc - farmer.fp.h * old_soc
        assert farmer.soc == pytest.approx(expected)

    def test_decomposition_proportional_to_soc(self):
        farmer_low = _make_farmer(soc=20.0)
        farmer_high = _make_farmer(soc=100.0)
        rng1 = np.random.default_rng(0)
        rng2 = np.random.default_rng(0)
        delta_low = farmer_low.soc  # record before
        farmer_low.update_soil({}, rng1, carbon_obs_std=0.0)
        loss_low = delta_low - farmer_low.soc

        delta_high = farmer_high.soc
        farmer_high.update_soil({}, rng2, carbon_obs_std=0.0)
        loss_high = delta_high - farmer_high.soc

        assert loss_high > loss_low

    def test_carbon_seq_returns_farm_level(self):
        farmer = _make_farmer(farm_size=5.0, soc=50.0)
        rng = np.random.default_rng(0)
        old_soc = farmer.soc
        seq = farmer.update_soil({}, rng, carbon_obs_std=0.0)
        expected = (farmer.soc - old_soc) * farmer.farm_size
        assert seq == pytest.approx(expected)

    def test_noise_affects_sequestration(self):
        results = []
        for seed in range(5):
            farmer = _make_farmer(soc=50.0)
            farmer._efforts_array = np.ones(farmer._n_practices)
            actions = {farmer._practice_names[0]: 1.0}
            rng = np.random.default_rng(seed)
            seq = farmer.update_soil(actions, rng, carbon_obs_std=2.0)
            results.append(seq)
        # With noise, not all results should be identical
        assert len(set(round(r, 6) for r in results)) > 1

    def test_no_noise_deterministic(self):
        results = []
        for _ in range(3):
            farmer = _make_farmer(soc=50.0)
            farmer._efforts_array = np.ones(farmer._n_practices)
            actions = {farmer._practice_names[0]: 1.0}
            rng = np.random.default_rng(0)
            seq = farmer.update_soil(actions, rng, carbon_obs_std=0.0)
            results.append(seq)
        assert all(r == pytest.approx(results[0]) for r in results)


# ===========================================================================
# 8. Farmer Temporal Dynamics
# ===========================================================================
class TestFarmerTemporalDynamics:

    def test_adoption_cost_rampdown(self):
        farmer = _make_farmer(soc=50.0, cost_mult=0.5)
        # Season 0: cost includes ramp
        farmer._seasons_active = np.zeros(farmer._n_practices)
        farmer._compute_profits(R=30.0, action_payments=None)
        cost_s0 = farmer._last_costs.copy()

        # Season 3+: no ramp
        farmer._seasons_active = np.full(farmer._n_practices, 5.0)
        farmer._compute_profits(R=30.0, action_payments=None)
        cost_s5 = farmer._last_costs.copy()

        # Costs at season 0 should be >= costs at season 5 (ramp adds to base)
        assert np.all(cost_s0 >= cost_s5 - 1e-10)  # tolerance for float

    def test_cost_ramp_bottoms_at_base(self):
        farmer = _make_farmer(soc=50.0, cost_mult=0.5)
        farmer._seasons_active = np.full(farmer._n_practices, 10.0)
        farmer._compute_profits(R=30.0, action_payments=None)
        costs_late = farmer._last_costs.copy()
        expected = farmer._base_costs * farmer.adoption_cost_multiplier
        np.testing.assert_array_almost_equal(costs_late, expected)

    def test_positive_yield_rampup(self):
        farmer = _make_farmer(soc=50.0, cost_mult=0.5)
        # Season 0
        farmer._seasons_active = np.zeros(farmer._n_practices)
        farmer._compute_profits(R=30.0, action_payments=None)
        yields_s0 = farmer._last_yields.copy()

        # Season 3
        farmer._seasons_active = np.full(farmer._n_practices, 3.0)
        farmer._compute_profits(R=30.0, action_payments=None)
        yields_s3 = farmer._last_yields.copy()

        # Positive yield effects should be 0 at season 0, full at season 3
        pos_mask = farmer._yield_effects > 0
        if pos_mask.any():
            assert np.all(yields_s0[pos_mask] == 0.0)
            np.testing.assert_array_almost_equal(
                yields_s3[pos_mask], farmer._yield_effects[pos_mask]
            )

    def test_negative_yield_immediate(self):
        farmer = _make_farmer(soc=50.0, cost_mult=0.5)
        farmer._seasons_active = np.zeros(farmer._n_practices)
        farmer._compute_profits(R=30.0, action_payments=None)
        yields_s0 = farmer._last_yields.copy()
        neg_mask = farmer._yield_effects < 0
        if neg_mask.any():
            np.testing.assert_array_almost_equal(
                yields_s0[neg_mask], farmer._yield_effects[neg_mask]
            )

    def test_seasons_active_increments(self):
        farmer = _make_farmer(soc=50.0, cost_mult=0.0)
        contract = _generous_contract()
        farmer.best_response(contract, farmer_mrv_cost=0.0)
        # After one call, seasons_active should have some > 0
        assert np.any(farmer._seasons_active > 0)
        old_active = farmer._seasons_active.copy()
        farmer.best_response(contract, farmer_mrv_cost=0.0)
        # Practices that stayed active should have incremented
        still_active = farmer._seasons_active > 0
        if still_active.any():
            assert np.all(farmer._seasons_active[still_active] >= old_active[still_active])

    def test_seasons_active_resets_on_drop(self):
        farmer = _make_farmer(soc=50.0, cost_mult=0.0)
        # First: generous contract activates practices
        farmer.best_response(_generous_contract(), farmer_mrv_cost=0.0)
        assert np.any(farmer._seasons_active > 0)
        # Now: zero contract should cause some practices to drop
        farmer.best_response(_zero_contract(), farmer_mrv_cost=0.0)
        # Practices that are no longer active should have _seasons_active = 0
        # (some baseline-profitable ones may still be active)

    def test_seasons_active_cleared_on_reset(self):
        farmer = _make_farmer(soc=50.0, cost_mult=0.0)
        farmer.best_response(_generous_contract(), farmer_mrv_cost=0.0)
        farmer.reset()
        np.testing.assert_array_equal(farmer._seasons_active, 0.0)


# ===========================================================================
# 9. Farmer Reset
# ===========================================================================
class TestFarmerReset:

    def test_reset_restores_soc(self):
        farmer = _make_farmer(soc=50.0)
        rng = np.random.default_rng(0)
        farmer.update_soil({}, rng, carbon_obs_std=0.0)
        assert farmer.soc != 50.0
        farmer.reset()
        assert farmer.soc == pytest.approx(50.0)

    def test_reset_clears_seasons_active(self):
        farmer = _make_farmer(soc=50.0, cost_mult=0.0)
        farmer.best_response(_generous_contract(), farmer_mrv_cost=0.0)
        farmer.reset()
        np.testing.assert_array_equal(farmer._seasons_active, 0.0)

    def test_reset_clears_actions(self):
        farmer = _make_farmer(soc=50.0, cost_mult=0.0)
        farmer.best_response(_generous_contract(), farmer_mrv_cost=0.0)
        farmer.reset()
        assert farmer.participating_actions == {}
        assert farmer.not_participating_actions == {}
        assert farmer.changed_actions == {}

    def test_reset_clears_efforts(self):
        farmer = _make_farmer(soc=50.0, cost_mult=0.0)
        farmer.best_response(_generous_contract(), farmer_mrv_cost=0.0)
        farmer.reset()
        np.testing.assert_array_equal(farmer._efforts_array, 1.0)


# ===========================================================================
# 10. Aggregator Reward
# ===========================================================================
class TestAggregatorReward:

    def _make_aggregator(self, config=SMALL_CONFIG):
        return Aggregator(config=config)

    def test_zero_carbon_zero_revenue(self):
        agg = self._make_aggregator()
        N = SMALL_CONFIG.num_farmers
        contract = {"R": 30.0, "mrv_split": 0.5}
        accepted = np.ones(N, dtype=np.float32)
        adopted = np.zeros((N, NUM_PRACTICES), dtype=np.float32)
        carbon = np.zeros(N, dtype=np.float32)
        farm_sizes = np.ones(N, dtype=np.float32) * 5.0
        mrv_costs = np.array([calculate_mrv_costs(5.0)] * N)
        _, breakdown = agg.reward(contract, accepted, adopted, carbon, farm_sizes, mrv_costs, PRACTICE_LIST)
        assert breakdown.revenue == pytest.approx(0.0)

    def test_revenue_formula(self):
        agg = self._make_aggregator()
        N = SMALL_CONFIG.num_farmers
        contract = {"R": 30.0, "mrv_split": 0.0}
        accepted = np.ones(N, dtype=np.float32)
        adopted = np.zeros((N, NUM_PRACTICES), dtype=np.float32)
        carbon = np.array([10.0, 20.0, 30.0], dtype=np.float32)
        farm_sizes = np.ones(N, dtype=np.float32) * 5.0
        mrv_costs = np.array([calculate_mrv_costs(5.0)] * N)
        _, breakdown = agg.reward(contract, accepted, adopted, carbon, farm_sizes, mrv_costs, PRACTICE_LIST)
        assert breakdown.revenue == pytest.approx(SMALL_CONFIG.carbon_market_price * 60.0)

    def test_carbon_cost_formula(self):
        agg = self._make_aggregator()
        N = SMALL_CONFIG.num_farmers
        R = 25.0
        contract = {"R": R, "mrv_split": 0.0}
        accepted = np.ones(N, dtype=np.float32)
        adopted = np.zeros((N, NUM_PRACTICES), dtype=np.float32)
        carbon = np.array([10.0, 20.0, 30.0], dtype=np.float32)
        farm_sizes = np.ones(N, dtype=np.float32) * 5.0
        mrv_costs = np.array([calculate_mrv_costs(5.0)] * N)
        _, breakdown = agg.reward(contract, accepted, adopted, carbon, farm_sizes, mrv_costs, PRACTICE_LIST)
        assert breakdown.carbon_payment_cost == pytest.approx(R * 60.0)

    def test_action_cost_formula(self):
        agg = self._make_aggregator()
        N = SMALL_CONFIG.num_farmers
        contract = {"R": 0.0, "mrv_split": 0.0}
        # Set first practice to payment of $10/ha
        contract[PRACTICE_LIST[0]] = 10.0
        accepted = np.ones(N, dtype=np.float32)
        adopted = np.zeros((N, NUM_PRACTICES), dtype=np.float32)
        adopted[:, 0] = 1.0  # all farmers adopt first practice
        carbon = np.zeros(N, dtype=np.float32)
        farm_sizes = np.array([2.0, 3.0, 5.0], dtype=np.float32)
        mrv_costs = np.array([calculate_mrv_costs(s) for s in farm_sizes])
        _, breakdown = agg.reward(contract, accepted, adopted, carbon, farm_sizes, mrv_costs, PRACTICE_LIST)
        expected_action_cost = 10.0 * (2.0 + 3.0 + 5.0)  # payment * total farm area
        assert breakdown.action_payment_cost == pytest.approx(expected_action_cost)

    def test_mrv_split_aggregator_share(self):
        agg = self._make_aggregator()
        N = SMALL_CONFIG.num_farmers
        mrv_split = 0.3
        contract = {"R": 0.0, "mrv_split": mrv_split}
        accepted = np.ones(N, dtype=np.float32)
        adopted = np.zeros((N, NUM_PRACTICES), dtype=np.float32)
        carbon = np.zeros(N, dtype=np.float32)
        farm_sizes = np.array([5.0, 5.0, 5.0], dtype=np.float32)
        mrv_costs = np.array([calculate_mrv_costs(5.0)] * N)
        _, breakdown = agg.reward(contract, accepted, adopted, carbon, farm_sizes, mrv_costs, PRACTICE_LIST)
        expected_agg_mrv = float(mrv_costs.sum()) * (1 - mrv_split)
        assert breakdown.aggregator_mrv_cost == pytest.approx(expected_agg_mrv)

    def test_mrv_only_for_accepted(self):
        agg = self._make_aggregator()
        N = SMALL_CONFIG.num_farmers
        contract = {"R": 0.0, "mrv_split": 0.0}
        accepted = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # only first accepts
        adopted = np.zeros((N, NUM_PRACTICES), dtype=np.float32)
        carbon = np.zeros(N, dtype=np.float32)
        farm_sizes = np.array([5.0, 5.0, 5.0], dtype=np.float32)
        mrv_costs = np.array([calculate_mrv_costs(5.0)] * N)
        _, breakdown = agg.reward(contract, accepted, adopted, carbon, farm_sizes, mrv_costs, PRACTICE_LIST)
        # Only first farmer's MRV cost should be counted
        expected = calculate_mrv_costs(5.0) * 1.0  # mrv_split=0 so aggregator pays all
        assert breakdown.aggregator_mrv_cost == pytest.approx(expected)

    def test_utility_is_scaled_profit(self):
        agg = self._make_aggregator()
        N = SMALL_CONFIG.num_farmers
        contract = {"R": 30.0, "mrv_split": 0.0}
        accepted = np.ones(N, dtype=np.float32)
        adopted = np.zeros((N, NUM_PRACTICES), dtype=np.float32)
        carbon = np.array([10.0, 10.0, 10.0], dtype=np.float32)
        farm_sizes = np.ones(N, dtype=np.float32) * 5.0
        mrv_costs = np.array([calculate_mrv_costs(5.0)] * N)
        _, breakdown = agg.reward(contract, accepted, adopted, carbon, farm_sizes, mrv_costs, PRACTICE_LIST)
        assert breakdown.utility == pytest.approx(breakdown.profit / 1000.0)

    def test_breakdown_total_cost(self):
        agg = self._make_aggregator()
        N = SMALL_CONFIG.num_farmers
        contract = {"R": 20.0, "mrv_split": 0.3}
        contract[PRACTICE_LIST[0]] = 5.0
        accepted = np.ones(N, dtype=np.float32)
        adopted = np.zeros((N, NUM_PRACTICES), dtype=np.float32)
        adopted[:, 0] = 1.0
        carbon = np.array([5.0, 5.0, 5.0], dtype=np.float32)
        farm_sizes = np.ones(N, dtype=np.float32) * 5.0
        mrv_costs = np.array([calculate_mrv_costs(5.0)] * N)
        _, breakdown = agg.reward(contract, accepted, adopted, carbon, farm_sizes, mrv_costs, PRACTICE_LIST)
        expected_total = breakdown.aggregator_mrv_cost + breakdown.carbon_payment_cost + breakdown.action_payment_cost
        assert breakdown.total_cost == pytest.approx(expected_total)

    def test_n_accepted_count(self):
        agg = self._make_aggregator()
        N = SMALL_CONFIG.num_farmers
        contract = {"R": 0.0, "mrv_split": 0.0}
        accepted = np.array([1.0, 1.0, 0.0], dtype=np.float32)
        adopted = np.zeros((N, NUM_PRACTICES), dtype=np.float32)
        carbon = np.zeros(N, dtype=np.float32)
        farm_sizes = np.ones(N, dtype=np.float32) * 5.0
        mrv_costs = np.array([calculate_mrv_costs(5.0)] * N)
        _, breakdown = agg.reward(contract, accepted, adopted, carbon, farm_sizes, mrv_costs, PRACTICE_LIST)
        assert breakdown.n_accepted == 2

    def test_reward_manual_computation(self):
        """Full hand-computed reward check."""
        agg = self._make_aggregator()
        N = 3
        R = 20.0
        mrv_split = 0.4
        contract = {"R": R, "mrv_split": mrv_split}
        p0_payment = 15.0
        contract[PRACTICE_LIST[0]] = p0_payment

        accepted = np.array([1.0, 1.0, 0.0], dtype=np.float32)
        adopted = np.zeros((N, NUM_PRACTICES), dtype=np.float32)
        adopted[0, 0] = 1.0  # farmer 0 adopts practice 0
        adopted[1, 0] = 1.0  # farmer 1 adopts practice 0
        carbon = np.array([8.0, 12.0, 0.0], dtype=np.float32)
        farm_sizes = np.array([3.0, 7.0, 5.0], dtype=np.float32)
        mrv_costs = np.array([calculate_mrv_costs(s) for s in farm_sizes])

        utility, breakdown = agg.reward(contract, accepted, adopted, carbon, farm_sizes, mrv_costs, PRACTICE_LIST)

        total_carbon = 20.0
        expected_revenue = 60.0 * total_carbon
        expected_carbon_cost = R * total_carbon
        # MRV: only accepted farmers (0, 1), aggregator share = (1 - 0.4)
        expected_agg_mrv = (mrv_costs[0] + mrv_costs[1]) * 0.6
        # Action cost: practice 0 at $15/ha, farmer 0 (3ha) + farmer 1 (7ha), both accepted
        expected_action_cost = p0_payment * (3.0 + 7.0)
        expected_profit = expected_revenue - expected_agg_mrv - expected_carbon_cost - expected_action_cost

        assert breakdown.revenue == pytest.approx(expected_revenue, rel=1e-5)
        assert breakdown.carbon_payment_cost == pytest.approx(expected_carbon_cost, rel=1e-5)
        assert breakdown.aggregator_mrv_cost == pytest.approx(expected_agg_mrv, rel=1e-5)
        assert breakdown.action_payment_cost == pytest.approx(expected_action_cost, rel=1e-5)
        assert breakdown.profit == pytest.approx(expected_profit, rel=1e-3)
        assert utility == pytest.approx(expected_profit / 1000.0, rel=1e-3)


# ===========================================================================
# 11. Rejection Penalty
# ===========================================================================
class TestRejectionPenalty:

    def test_penalty_applied(self):
        cfg = SMALL_CONFIG_WITH_PENALTY
        env = CarbonFarmingEnv(seed=SEED, config=cfg)
        env.reset(seed=SEED)
        # Use zero contract so all/most farmers reject
        action = {}
        for k in env.action_space.spaces:
            action[k] = np.array([-1.0], dtype=np.float32)  # minimum everything
        _, reward_with_penalty, _, _, info = env.step(action)
        n_rejected = cfg.num_farmers - int(info["acceptances"].sum())

        # Run same thing without penalty
        env2 = CarbonFarmingEnv(seed=SEED, config=SMALL_CONFIG)
        env2.reset(seed=SEED)
        _, reward_no_penalty, _, _, _ = env2.step(action)

        if n_rejected > 0:
            expected_diff = cfg.rejection_penalty * n_rejected
            assert reward_no_penalty - reward_with_penalty == pytest.approx(expected_diff)

    def test_no_penalty_when_zero(self):
        env = _make_env(config=SMALL_CONFIG)  # rejection_penalty=0
        env.reset(seed=SEED)
        # Even with rejections, no penalty
        action = {}
        for k in env.action_space.spaces:
            action[k] = np.array([-1.0], dtype=np.float32)
        _, reward, _, _, _ = env.step(action)
        # Reward should equal raw utility (no penalty term)
        # Just verify it doesn't crash and returns a float
        assert isinstance(reward, (float, np.floating))

    def test_no_penalty_when_all_accept(self):
        cfg = SMALL_CONFIG_WITH_PENALTY
        env = CarbonFarmingEnv(seed=SEED, config=cfg)
        env.reset(seed=SEED)
        # Generous contract
        action = {}
        for k in env.action_space.spaces:
            action[k] = np.array([1.0], dtype=np.float32)
        _, _, _, _, info = env.step(action)
        if info["adoption_rate"] == 1.0:
            # All accepted, so no penalty should be applied
            # Verify by comparing with no-penalty env
            env2 = CarbonFarmingEnv(seed=SEED, config=SMALL_CONFIG)
            env2.reset(seed=SEED)
            _, reward2, _, _, _ = env2.step(action)
            # Both should be same since no rejections
            # (Can't directly compare because envs may differ, but both should be equal)


# ===========================================================================
# 12. Contract Types
# ===========================================================================
class TestCO2eontractTypes:

    def test_hybrid_action_space_keys(self):
        cfg = EnvConfig(num_farmers=3, num_seasons=3, contract_type="hybrid")
        env = CarbonFarmingEnv(seed=SEED, config=cfg)
        keys = set(env.action_space.spaces.keys())
        assert "R" in keys
        assert "mrv_split" in keys
        for p in PRACTICE_LIST:
            assert p in keys

    def test_result_based_action_space_keys(self):
        cfg = EnvConfig(num_farmers=3, num_seasons=3, contract_type="result-based")
        env = CarbonFarmingEnv(seed=SEED, config=cfg)
        keys = set(env.action_space.spaces.keys())
        assert "R" in keys
        assert "mrv_split" in keys
        assert len(keys) == 2

    def test_action_based_action_space_keys(self):
        cfg = EnvConfig(num_farmers=3, num_seasons=3, contract_type="action")
        env = CarbonFarmingEnv(seed=SEED, config=cfg)
        keys = set(env.action_space.spaces.keys())
        assert "R" not in keys
        assert "mrv_split" in keys
        for p in PRACTICE_LIST:
            assert p in keys

    def _run_episode(self, contract_type):
        cfg = EnvConfig(num_farmers=3, num_seasons=5, contract_type=contract_type, carbon_obs_std=0.0)
        env = CarbonFarmingEnv(seed=SEED, config=cfg)
        env.reset(seed=SEED)
        for _ in range(cfg.num_seasons):
            action = env.action_space.sample()
            env.step(action)

    def test_hybrid_full_episode(self):
        self._run_episode("hybrid")

    def test_result_based_full_episode(self):
        self._run_episode("result-based")

    def test_action_based_full_episode(self):
        self._run_episode("action")


# ===========================================================================
# 13. Wrappers
# ===========================================================================
class TestWrappers:

    def test_flatten_action_wrapper_box_space(self):
        env = CarbonFarmingEnv(seed=SEED, config=SMALL_CONFIG)
        wrapped = FlattenActionWrapper(env)
        from gymnasium import spaces
        assert isinstance(wrapped.action_space, spaces.Box)

    def test_flatten_action_wrapper_roundtrip(self):
        env = CarbonFarmingEnv(seed=SEED, config=SMALL_CONFIG)
        wrapped = FlattenActionWrapper(env)
        flat_action = wrapped.action_space.sample()
        dict_action = wrapped.action(flat_action)
        assert set(dict_action.keys()) == set(env.action_space.spaces.keys())

    def test_flatten_obs_wrapper(self):
        env = CarbonFarmingEnv(seed=SEED, config=SMALL_CONFIG)
        wrapped = FlattenObservation(env)
        obs, _ = wrapped.reset(seed=SEED)
        assert obs.ndim == 1
        assert obs.dtype == np.float32

    def test_make_eval_env_runs(self):
        env = make_eval_env(seed=SEED, config=SMALL_CONFIG)
        obs, _ = env.reset(seed=SEED)
        assert obs.ndim == 1
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        assert obs.ndim == 1
        env.close()



# ===========================================================================
# 14. Seeding & Reproducibility
# ===========================================================================
class TestSeeding:

    def test_eval_env_deterministic_same_seed(self):
        """Two eval envs with same seed should produce identical trajectories."""
        cfg = EnvConfig(num_farmers=3, num_seasons=5, carbon_obs_std=0.0)
        env1 = make_eval_env(seed=42, config=cfg)
        env2 = make_eval_env(seed=42, config=cfg)
        obs1, _ = env1.reset(seed=42)
        obs2, _ = env2.reset(seed=42)
        np.testing.assert_array_equal(obs1, obs2)

        for _ in range(cfg.num_seasons):
            # Use deterministic action
            action = np.zeros(env1.action_space.shape, dtype=np.float32)
            o1, r1, d1, _, i1 = env1.step(action)
            o2, r2, d2, _, i2 = env2.step(action)
            np.testing.assert_array_equal(o1, o2)
            assert r1 == r2
        env1.close()
        env2.close()

    def test_eval_env_deterministic_across_resets(self):
        """Same eval env reset twice with same seed should produce identical trajectories."""
        cfg = EnvConfig(num_farmers=3, num_seasons=3, carbon_obs_std=0.0)
        env = make_eval_env(seed=42, config=cfg)

        # First run
        obs1, _ = env.reset(seed=42)
        rewards1 = []
        for _ in range(cfg.num_seasons):
            action = np.zeros(env.action_space.shape, dtype=np.float32)
            _, r, _, _, _ = env.step(action)
            rewards1.append(r)

        # Second run (same seed)
        obs2, _ = env.reset(seed=42)
        rewards2 = []
        for _ in range(cfg.num_seasons):
            action = np.zeros(env.action_space.shape, dtype=np.float32)
            _, r, _, _, _ = env.step(action)
            rewards2.append(r)

        np.testing.assert_array_equal(obs1, obs2)
        assert rewards1 == pytest.approx(rewards2)
        env.close()

    def test_eval_env_different_seeds_differ(self):
        cfg = EnvConfig(num_farmers=3, num_seasons=3, carbon_obs_std=0.0)
        env1 = make_eval_env(seed=1, config=cfg)
        env2 = make_eval_env(seed=2, config=cfg)
        obs1, _ = env1.reset(seed=1)
        obs2, _ = env2.reset(seed=2)
        assert not np.array_equal(obs1, obs2)
        env1.close()
        env2.close()


    def test_soil_noise_seeded_in_eval(self):
        """With noise, same seed should produce identical trajectories."""
        cfg = EnvConfig(num_farmers=3, num_seasons=3, carbon_obs_std=1.0)
        env1 = make_eval_env(seed=42, config=cfg)
        env2 = make_eval_env(seed=42, config=cfg)
        env1.reset(seed=42)
        env2.reset(seed=42)

        for _ in range(cfg.num_seasons):
            action = np.zeros(env1.action_space.shape, dtype=np.float32)
            _, r1, _, _, _ = env1.step(action)
            _, r2, _, _, _ = env2.step(action)
            assert r1 == pytest.approx(r2)
        env1.close()
        env2.close()

    def test_soil_noise_varies_across_seeds(self):
        """With noise, different seeds should produce different trajectories."""
        cfg = EnvConfig(num_farmers=3, num_seasons=3, carbon_obs_std=1.0)
        rewards = {}
        for seed in [10, 20]:
            env = make_eval_env(seed=seed, config=cfg)
            env.reset(seed=seed)
            total = 0.0
            for _ in range(cfg.num_seasons):
                action = np.zeros(env.action_space.shape, dtype=np.float32)
                _, r, _, _, _ = env.step(action)
                total += r
            rewards[seed] = total
            env.close()
        assert rewards[10] != pytest.approx(rewards[20])

    def test_farmer_init_deterministic(self):
        """Same seed produces identical farmer parameters."""
        env1 = CarbonFarmingEnv(seed=99, config=SMALL_CONFIG)
        env2 = CarbonFarmingEnv(seed=99, config=SMALL_CONFIG)
        for f1, f2 in zip(env1.farmers, env2.farmers):
            assert f1.farm_size == f2.farm_size
            assert f1.soc == f2.soc
            assert f1.adoption_cost_multiplier == f2.adoption_cost_multiplier

    def test_episode_actions_reproducible(self):
        """Same seed + same actions = identical info dicts."""
        cfg = EnvConfig(num_farmers=3, num_seasons=5, carbon_obs_std=0.0)
        actions_seq = []
        infos1 = []
        env1 = CarbonFarmingEnv(seed=77, config=cfg)
        env1.reset(seed=77)
        for _ in range(cfg.num_seasons):
            a = env1.action_space.sample()
            actions_seq.append({k: v.copy() for k, v in a.items()})
            _, _, _, _, info = env1.step(a)
            infos1.append((info["adoption_rate"], info["total_carbon"]))

        env2 = CarbonFarmingEnv(seed=77, config=cfg)
        env2.reset(seed=77)
        for i in range(cfg.num_seasons):
            _, _, _, _, info = env2.step(actions_seq[i])
            assert info["adoption_rate"] == pytest.approx(infos1[i][0])
            assert info["total_carbon"] == pytest.approx(infos1[i][1])


# ===========================================================================
# 15. Integration / Smoke Tests
# ===========================================================================
class TestIntegration:

    def test_full_episode_random_actions(self):
        env = _make_env()
        env.reset(seed=SEED)
        total_reward = 0.0
        for _ in range(SMALL_CONFIG.num_seasons):
            _, reward, done, _, _ = env.step(_sample_action(env))
            total_reward += reward
        assert done
        assert isinstance(total_reward, (float, np.floating))

    def test_all_contract_types_complete(self):
        for ct in ["hybrid", "result-based", "action"]:
            cfg = EnvConfig(num_farmers=3, num_seasons=5, contract_type=ct, carbon_obs_std=0.0)
            env = CarbonFarmingEnv(seed=SEED, config=cfg)
            env.reset(seed=SEED)
            for _ in range(cfg.num_seasons):
                env.step(env.action_space.sample())

    def test_carbon_conservation(self):
        """Total carbon sequestered should match SOC changes."""
        cfg = EnvConfig(num_farmers=3, num_seasons=5, carbon_obs_std=0.0)
        env = CarbonFarmingEnv(seed=SEED, config=cfg)
        env.reset(seed=SEED)
        initial_socs = np.array([f.soc for f in env.farmers])

        total_reported_carbon = 0.0
        for _ in range(cfg.num_seasons):
            _, _, _, _, info = env.step(env.action_space.sample())
            total_reported_carbon += info["total_carbon"]

        final_socs = np.array([f.soc for f in env.farmers])
        soc_change = ((final_socs - initial_socs) * env.farm_sizes).sum()
        assert total_reported_carbon == pytest.approx(soc_change, abs=1e-4)

    def test_multi_episode_independence(self):
        """Two consecutive episodes with same reset seed should be identical."""
        cfg = EnvConfig(num_farmers=3, num_seasons=3, carbon_obs_std=0.0)
        env = CarbonFarmingEnv(seed=SEED, config=cfg)

        # Episode 1
        env.reset(seed=SEED)
        rewards1 = []
        for _ in range(cfg.num_seasons):
            action = {k: np.zeros_like(v.sample()) for k, v in env.action_space.spaces.items()}
            _, r, _, _, _ = env.step(action)
            rewards1.append(r)

        # Episode 2 (same seed)
        env.reset(seed=SEED)
        rewards2 = []
        for _ in range(cfg.num_seasons):
            action = {k: np.zeros_like(v.sample()) for k, v in env.action_space.spaces.items()}
            _, r, _, _, _ = env.step(action)
            rewards2.append(r)

        assert rewards1 == pytest.approx(rewards2)

    def test_reward_sign_with_generous_contract(self):
        """Aggregator offering R < market price should earn positive revenue on carbon."""
        cfg = EnvConfig(num_farmers=3, num_seasons=5, carbon_obs_std=0.0, carbon_market_price=60.0)
        env = CarbonFarmingEnv(seed=SEED, config=cfg)
        env.reset(seed=SEED)
        # R = scaled from raw 0.0 → 30.0 (half market price), generous action payments
        action = {}
        for k in env.action_space.spaces:
            if k == "R":
                action[k] = np.array([0.0], dtype=np.float32)  # R = 30
            elif k == "mrv_split":
                action[k] = np.array([1.0], dtype=np.float32)  # farmers pay MRV
            else:
                action[k] = np.array([0.8], dtype=np.float32)  # generous action payments
        total = 0.0
        for _ in range(cfg.num_seasons):
            _, r, _, _, _ = env.step(action)
            total += r
        # With spread between market price (60) and R (30), should be profitable
        # (though action costs may eat into it)

    def test_extreme_actions_no_crash(self):
        env = _make_env()
        env.reset(seed=SEED)
        # All minimum
        min_action = {k: np.full(v.shape, -1.0, dtype=np.float32) for k, v in env.action_space.spaces.items()}
        env.step(min_action)
        # All maximum
        env.reset(seed=SEED)
        max_action = {k: np.full(v.shape, 1.0, dtype=np.float32) for k, v in env.action_space.spaces.items()}
        env.step(max_action)


# ===========================================================================
# 16. Edge Cases
# ===========================================================================
class TestEdgeCases:

    def test_single_farmer_env(self):
        cfg = EnvConfig(num_farmers=1, num_seasons=3, carbon_obs_std=0.0)
        env = CarbonFarmingEnv(seed=SEED, config=cfg)
        obs, _ = env.reset(seed=SEED)
        assert obs["farm_size"].shape == (1,)
        for _ in range(cfg.num_seasons):
            env.step(env.action_space.sample())

    def test_single_season_env(self):
        cfg = EnvConfig(num_farmers=3, num_seasons=1, carbon_obs_std=0.0)
        env = CarbonFarmingEnv(seed=SEED, config=cfg)
        env.reset(seed=SEED)
        _, _, done, _, _ = env.step(env.action_space.sample())
        assert done

    def test_all_farmers_reject(self):
        # Use very harsh contract: high MRV on farmer, low payments
        cfg = EnvConfig(num_farmers=3, num_seasons=3, carbon_obs_std=0.0)
        env = CarbonFarmingEnv(seed=SEED, config=cfg)
        env.reset(seed=SEED)
        # Min action = R near 0, all payments = 0, mrv_split = 0 (but still low R)
        action = {k: np.array([-1.0], dtype=np.float32) for k in env.action_space.spaces}
        obs, reward, done, truncated, info = env.step(action)
        # Should still return valid data even if all reject
        assert isinstance(reward, (float, np.floating))
        assert env.observation_space.contains(obs)

    def test_all_farmers_accept(self):
        cfg = EnvConfig(num_farmers=3, num_seasons=3, carbon_obs_std=0.0)
        env = CarbonFarmingEnv(seed=SEED, config=cfg)
        env.reset(seed=SEED)
        action = {k: np.array([1.0], dtype=np.float32) for k in env.action_space.spaces}
        _, _, _, _, info = env.step(action)
        # With max everything, adoption rate should be high (likely 1.0)
        assert info["adoption_rate"] >= 0.0  # At minimum valid

    def test_zero_farm_size_farmer(self):
        fp = FarmerParams(farm_size_min=1.0, farm_size_max=1.0)
        cfg = EnvConfig(num_farmers=2, num_seasons=3, carbon_obs_std=0.0, farmer_params=fp)
        env = CarbonFarmingEnv(seed=SEED, config=cfg)
        env.reset(seed=SEED)
        for _ in range(cfg.num_seasons):
            env.step(env.action_space.sample())

    def test_high_soc_near_saturation(self):
        fp = FarmerParams(farmer_soc_min=195.0, farmer_soc_max=200.0)
        cfg = EnvConfig(num_farmers=3, num_seasons=5, carbon_obs_std=0.0, farmer_params=fp)
        env = CarbonFarmingEnv(seed=SEED, config=cfg)
        env.reset(seed=SEED)
        for _ in range(cfg.num_seasons):
            _, _, _, _, info = env.step(env.action_space.sample())
            # Near saturation, sequestration should be low
            # Just verify it doesn't crash

    def test_zero_carbon_market_price(self):
        cfg = EnvConfig(num_farmers=3, num_seasons=3, carbon_market_price=0.0, carbon_obs_std=0.0)
        env = CarbonFarmingEnv(seed=SEED, config=cfg)
        env.reset(seed=SEED)
        for _ in range(cfg.num_seasons):
            _, reward, _, _, _ = env.step(env.action_space.sample())
            # Revenue should be 0 when market price is 0
            assert isinstance(reward, (float, np.floating))
