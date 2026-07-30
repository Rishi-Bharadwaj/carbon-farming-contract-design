"""Tests for training, eval_utils, and first_best modules.

Run with: pytest test_training.py -v
"""
import sys
import os
import pytest
import numpy as np
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))

from carbon_farming.config import EnvConfig, FarmerParams, PRACTICES, RUNS_DIR
from carbon_farming.utils import (
    scale_action, scale_action_dict,
    unscale_action, unscale_action_dict,
    make_env_config, experiment_name,
)
from carbon_farming.train import _make_phase_cfg
from carbon_farming.eval_utils import experiment_save_path, collect_per_farmer_data
from carbon_farming.first_best_baseline import _expected_delta_soc
from carbon_farming.training_utils import (
    RewardLoggerCallback,
    BestModelCallback,
    make_eval_env,
    evaluate,
)
from carbon_farming.farmer import Farmer

PRACTICE_LIST = list(PRACTICES.keys())
SEED = 42

TINY_CFG = EnvConfig(
    num_farmers=1,
    num_seasons=2,
    carbon_obs_std=0.0,
    farmer_params=FarmerParams(),
)

SMALL_CFG = EnvConfig(
    num_farmers=3,
    num_seasons=3,
    carbon_obs_std=0.0,
    farmer_params=FarmerParams(),
)


def _make_farmer(soc=50.0, cost_mult=0.5, config=SMALL_CFG):
    return Farmer(
        farm_size=5.0,
        soc=soc,
        adoption_cost_multiplier=cost_mult,
        config=config,
        farmer_params=config.farmer_params,
    )


# ===========================================================================
# 1. _make_phase_cfg
# ===========================================================================
class TestMakePhaseCfg:

    def test_overrides_seasons_and_penalty(self):
        base = EnvConfig(num_farmers=10, num_seasons=5, rejection_penalty=0.0)
        phase = _make_phase_cfg(base, num_seasons=1, rejection_penalty=0.3)
        assert phase.num_seasons == 1
        assert phase.rejection_penalty == 0.3

    def test_inherits_other_fields(self):
        fp = FarmerParams(farm_size_min=2.0, farm_size_max=8.0)
        base = EnvConfig(
            num_farmers=50, num_seasons=5, carbon_obs_std=1.5,
            contract_type="action", farmer_params=fp,
        )
        phase = _make_phase_cfg(base, num_seasons=1, rejection_penalty=0.1)
        assert phase.num_farmers == 50
        assert phase.carbon_obs_std == 1.5
        assert phase.contract_type == "action"
        assert phase.farmer_params is fp

    def test_original_unchanged(self):
        base = EnvConfig(num_farmers=10, num_seasons=5, rejection_penalty=0.0)
        _make_phase_cfg(base, num_seasons=1, rejection_penalty=0.3)
        assert base.num_seasons == 5
        assert base.rejection_penalty == 0.0


# ===========================================================================
# 2. experiment_save_path
# ===========================================================================
class TestExperimentSavePath:

    def test_fixed_farm_size(self):
        name, path = experiment_save_path("hybrid", "MH+AS", train_seed=42)
        assert name == "hybrid_MH+AS"
        assert "_var_fs" not in name
        assert path == os.path.join(RUNS_DIR, name, "seed_42")

    def test_var_fs_suffix(self):
        name, path = experiment_save_path("hybrid", "neither", train_seed=2018,
                                          farm_size_min=1.0, farm_size_max=10.0)
        assert name == "hybrid_neither_var_fs"
        assert path.endswith("seed_2018")

    def test_path_includes_runs_dir(self):
        _, path = experiment_save_path("action", "AS only", train_seed=1)
        assert path.startswith(RUNS_DIR)


# ===========================================================================
# 3. unscale / scale round-trips
# ===========================================================================
class TestUnscaleAction:

    def test_roundtrip_mrv_split(self):
        for raw in [-1.0, -0.5, 0.0, 0.5, 1.0]:
            scaled = scale_action("mrv_split", raw)
            back = unscale_action("mrv_split", scaled)
            assert back == pytest.approx(raw)

    def test_roundtrip_R(self):
        cfg = EnvConfig(carbon_market_price=60.0)
        for raw in [-1.0, 0.0, 1.0]:
            scaled = scale_action("R", raw, cfg)
            back = unscale_action("R", scaled, cfg)
            assert back == pytest.approx(raw)

    def test_roundtrip_practice(self):
        cfg = EnvConfig(action_payment_scale=100.0)
        for raw in [-1.0, 0.0, 0.5, 1.0]:
            scaled = scale_action("crop_residue_retention", raw, cfg)
            back = unscale_action("crop_residue_retention", scaled, cfg)
            assert back == pytest.approx(raw)

    def test_unscale_boundary_values(self):
        assert unscale_action("mrv_split", 0.0) == pytest.approx(-1.0)
        assert unscale_action("mrv_split", 0.5) == pytest.approx(0.0)
        assert unscale_action("mrv_split", 1.0) == pytest.approx(1.0)

    def test_zero_market_price(self):
        cfg = EnvConfig(carbon_market_price=0.0)
        assert unscale_action("R", 0.0, cfg) == 0.0

    def test_roundtrip_dict(self):
        cfg = EnvConfig(carbon_market_price=60.0, action_payment_scale=100.0)
        raw = {"R": np.array([0.5]), "mrv_split": np.array([-0.3]), "crop_residue_retention": np.array([0.7])}
        scaled = scale_action_dict(raw, cfg)
        back = unscale_action_dict(scaled, cfg)
        for k in raw:
            assert float(back[k].flat[0]) == pytest.approx(float(raw[k].flat[0]), abs=1e-6)


# ===========================================================================
# 4. _expected_delta_soc
# ===========================================================================
class TestExpectedDeltaSOC:

    def test_no_actions_pure_decomposition(self):
        farmer = _make_farmer(soc=50.0)
        delta = _expected_delta_soc(farmer, {})
        expected = -farmer.fp.h * farmer.soc
        assert delta == pytest.approx(expected)

    def test_at_saturation_no_input(self):
        farmer = _make_farmer(soc=200.0)  # soc_saturation=200 by default
        actions = {farmer._practice_names[0]: 1.0}
        delta = _expected_delta_soc(farmer, actions)
        # sat_deficit = 0, so input = 0, only decomposition
        expected = -farmer.fp.h * farmer.soc
        assert delta == pytest.approx(expected)

    def test_below_saturation_positive_input(self):
        farmer = _make_farmer(soc=30.0, cost_mult=0.0)
        farmer._efforts_array = np.ones(farmer._n_practices) * farmer.fp.effort_high
        actions = {name: 1.0 for name in farmer._practice_names}
        delta = _expected_delta_soc(farmer, actions)
        decomp = farmer.fp.h * farmer.soc
        # With all actions active and low SOC, input should exceed decomp
        assert delta > -decomp


# ===========================================================================
# 5. make_env_config
# ===========================================================================
class TestMakeEnvConfig:

    def test_fields_assigned(self):
        fp = FarmerParams(farm_size_min=3.0)
        cfg = make_env_config(fp, num_farmers=50, num_seasons=10, carbon_obs_std=1.0, contract_type="action")
        assert cfg.num_farmers == 50
        assert cfg.num_seasons == 10
        assert cfg.carbon_obs_std == 1.0
        assert cfg.contract_type == "action"
        assert cfg.farmer_params is fp

    def test_default_rejection_penalty(self):
        fp = FarmerParams()
        cfg = make_env_config(fp, 10, 5, 0.5)
        assert cfg.rejection_penalty == 0.0


# ===========================================================================
# 6. RewardLoggerCallback
# ===========================================================================
class TestRewardLoggerCallback:

    def test_collects_episode_rewards(self):
        cb = RewardLoggerCallback()
        cb.locals = {"infos": [
            {"episode": {"r": 1.5}},
            {"episode": {"r": -0.3}},
        ]}
        cb._on_step()
        assert cb.episode_rewards == [1.5, -0.3]

    def test_ignores_non_episode_infos(self):
        cb = RewardLoggerCallback()
        cb.locals = {"infos": [
            {"some_other_key": 42},
            {"episode": {"r": 2.0}},
        ]}
        cb._on_step()
        assert cb.episode_rewards == [2.0]

    def test_accumulates_across_steps(self):
        cb = RewardLoggerCallback()
        cb.locals = {"infos": [{"episode": {"r": 1.0}}]}
        cb._on_step()
        cb.locals = {"infos": [{"episode": {"r": 2.0}}]}
        cb._on_step()
        assert cb.episode_rewards == [1.0, 2.0]


# ===========================================================================
# 7. evaluate()
# ===========================================================================
class TestEvaluate:

    def _mock_model(self, env_cfg):
        """Create a mock model that returns zero actions."""
        env = make_eval_env(seed=SEED, config=env_cfg)
        n_actions = env.action_space.shape[0] # type: ignore[attr-defined]
        env.close()

        model = MagicMock()
        model.predict.return_value = (np.zeros((1, n_actions), dtype=np.float32), None)
        return model

    def test_returns_float_tuple(self):
        model = self._mock_model(TINY_CFG)
        total_reward, mean_adoption = evaluate(model, seed=SEED, config=TINY_CFG, verbose=False)
        assert isinstance(total_reward, float)
        assert isinstance(mean_adoption, float)

    def test_adoption_rate_in_range(self):
        model = self._mock_model(TINY_CFG)
        _, mean_adoption = evaluate(model, seed=SEED, config=TINY_CFG, verbose=False)
        assert 0.0 <= mean_adoption <= 1.0

    def test_deterministic_same_seed(self):
        model = self._mock_model(TINY_CFG)
        r1, a1 = evaluate(model, seed=SEED, config=TINY_CFG, verbose=False)
        r2, a2 = evaluate(model, seed=SEED, config=TINY_CFG, verbose=False)
        assert r1 == pytest.approx(r2)
        assert a1 == pytest.approx(a2)


# ===========================================================================
# 8. BestModelCallback
# ===========================================================================
class TestBestModelCallback:

    def test_skips_eval_before_freq(self):
        cb = BestModelCallback(config=TINY_CFG, save_path="/tmp/test_best", seed=SEED, eval_freq=1000)
        cb.model = MagicMock()
        cb.num_timesteps = 500  # < eval_freq
        result = cb._on_step()
        assert result is True
        cb.model.predict.assert_not_called()

    def test_evals_at_freq(self):
        cb = BestModelCallback(config=TINY_CFG, save_path="/tmp/test_best", seed=SEED, eval_freq=100)

        env = make_eval_env(seed=SEED, config=TINY_CFG)
        n_actions = env.action_space.shape[0] # type: ignore[attr-defined]
        env.close()

        model = MagicMock()
        model.predict.return_value = (np.zeros((1, n_actions), dtype=np.float32), None)
        model.save = MagicMock()
        cb.model = model
        cb.num_timesteps = 100
        cb._on_step()
        model.predict.assert_called()

    def test_saves_when_reward_improves(self):
        cb = BestModelCallback(config=TINY_CFG, save_path="/tmp/test_best", seed=SEED, eval_freq=100)

        env = make_eval_env(seed=SEED, config=TINY_CFG)
        n_actions = env.action_space.shape[0] # type: ignore[attr-defined]
        env.close()

        model = MagicMock()
        model.predict.return_value = (np.zeros((1, n_actions), dtype=np.float32), None)
        cb.model = model
        cb.num_timesteps = 100
        cb._on_step()
        # best_reward should have been updated from -inf
        assert cb.best_reward > -float("inf")
        model.save.assert_called_once()


# ===========================================================================
# 9. collect_per_farmer_data (static contract, no model)
# ===========================================================================
class TestCO2eollectPerFarmerData:

    def test_record_count(self):
        static = {"R": 30.0, "mrv_split": 0.5}
        for p in PRACTICE_LIST:
            static[p] = 10.0
        records = collect_per_farmer_data(static_contract=static, seed=SEED, config=SMALL_CFG)
        assert len(records) == SMALL_CFG.num_farmers * SMALL_CFG.num_seasons

    def test_record_fields(self):
        static = {"R": 30.0, "mrv_split": 0.5}
        for p in PRACTICE_LIST:
            static[p] = 10.0
        records = collect_per_farmer_data(static_contract=static, seed=SEED, config=SMALL_CFG)
        expected_keys = {
            "season", "farmer_id", "farm_size", "adoption_cost_multiplier",
            "soc_before", "soc_after", "accepted", "farmer_utility",
            "carbon_sequestered", "total_action_payment", "farmer_mrv_cost",
            "agg_mrv_cost", "contract_R", "contract_mrv_split",
            "practice_action_payments", "reward",
            "mh_benefit", "counterfactual_utility",
        }
        assert set(records[0].keys()) == expected_keys

    def test_soc_continuity(self):
        """soc_after of season N should equal soc_before of season N+1."""
        static = {"R": 30.0, "mrv_split": 0.0}
        for p in PRACTICE_LIST:
            static[p] = 50.0
        records = collect_per_farmer_data(static_contract=static, seed=SEED, config=SMALL_CFG)
        for farmer_id in range(SMALL_CFG.num_farmers):
            farmer_records = [r for r in records if r["farmer_id"] == farmer_id]
            for i in range(len(farmer_records) - 1):
                assert farmer_records[i]["soc_after"] == pytest.approx(
                    farmer_records[i + 1]["soc_before"]
                )

    def test_accepted_is_bool(self):
        static = {"R": 50.0, "mrv_split": 0.0}
        for p in PRACTICE_LIST:
            static[p] = 50.0
        records = collect_per_farmer_data(static_contract=static, seed=SEED, config=TINY_CFG)
        for r in records:
            assert isinstance(r["accepted"], bool)
