"""Tests for the contract-search baselines and the MRV counterfactual: MRV on EnvConfig, grid and
profit-share search, and per-farm outcomes.

Run with: pytest tests/test_contract_search.py -v
"""
import json
import os
from dataclasses import replace

import numpy as np
import pytest

from carbon_farming.config import EnvConfig, FarmerParams, MRV_REGIMES, PRACTICES, RUNS_DIR
from carbon_farming.train import _make_phase_cfg
from carbon_farming.training_utils import make_eval_env, evaluate

PRACTICE_LIST = list(PRACTICES.keys())
SEED = 42

SMALL_CFG = EnvConfig(
    num_farmers=3,
    num_seasons=3,
    carbon_obs_std=0.0,
    farmer_params=FarmerParams(),
)
TINY_GRID = {"n_R": 2, "n_alpha": 2, "a_vals": (0, 10)}


class TestMRVOnConfig:

    def test_default_matches_global_mrv(self):
        from carbon_farming.config import MRV
        from carbon_farming.utils import calculate_mrv_costs
        env = make_eval_env(seed=SEED, config=SMALL_CFG).unwrapped
        expected = [MRV.fixed_cost + MRV.variable_cost * s ** MRV.delta for s in env.farm_sizes]  # type: ignore[attr-defined]
        np.testing.assert_allclose(env._mrv_costs, expected)  # type: ignore[attr-defined]
        np.testing.assert_allclose(env._mrv_costs, [calculate_mrv_costs(s) for s in env.farm_sizes])  # type: ignore[attr-defined]

    def test_no_fixed_regime_reaches_env(self):
        nf = MRV_REGIMES["no_fixed"]
        env = make_eval_env(seed=SEED, config=replace(SMALL_CFG, mrv=nf)).unwrapped
        np.testing.assert_allclose(env._mrv_costs, nf.variable_cost * env.farm_sizes)  # type: ignore[attr-defined]

    def test_build_experiment_names_and_regime(self):
        from carbon_farming.eval_utils import build_experiment
        name, cfg = build_experiment("hybrid", "MH+AS", 1.0, 10.0, mrv="no_fixed")
        assert name == "hybrid_MH+AS_var_fs_no_fixed_mrv"
        assert cfg.mrv == MRV_REGIMES["no_fixed"]
        name, cfg = build_experiment("hybrid", "neither", 5.5, 5.5)
        assert name == "hybrid_neither"
        assert cfg.farmer_params.effort_low == 1.0

    def test_save_path_method_suffix(self):
        from carbon_farming.eval_utils import experiment_save_path
        name, path = experiment_save_path("hybrid", "MH+AS", 7, 1.0, 10.0, method="_opt")
        assert name == "hybrid_MH+AS_var_fs_opt"
        assert path == os.path.join(RUNS_DIR, name, "seed_7")

    def test_no_fixed_keeps_expected_spend(self):
        from carbon_farming.utils import calculate_mrv_costs
        f = np.linspace(1.0, 10.0, 2_001)   # uniform farm-size grid
        spend = {k: np.mean([calculate_mrv_costs(x, MRV_REGIMES[k]) for x in f]) for k in MRV_REGIMES}
        assert spend["no_fixed"] == pytest.approx(spend["default"], rel=2e-3)
        assert calculate_mrv_costs(4.0, MRV_REGIMES["no_fixed"]) == pytest.approx(101.3 * 4.0)


class TestPhaseConfig:

    def test_phase_cfg_keeps_mrv(self):
        cfg = replace(SMALL_CFG, mrv=MRV_REGIMES["no_fixed"], carbon_market_price=40.0)
        phase = _make_phase_cfg(cfg, num_seasons=1, rejection_penalty=0.3)
        assert phase.mrv == MRV_REGIMES["no_fixed"]
        assert phase.carbon_market_price == 40.0
        assert phase.num_seasons == 1 and phase.rejection_penalty == 0.3


class TestContractSearch:

    def _n_actions(self, cfg=SMALL_CFG):
        env = make_eval_env(seed=SEED, config=cfg)
        n = env.action_space.shape[0]  # type: ignore[attr-defined]
        env.close()
        return n

    def test_action_keys_match_flattened_order(self):
        from carbon_farming.contract_search import action_keys
        env = make_eval_env(seed=SEED, config=SMALL_CFG)
        assert action_keys(SMALL_CFG) == env._action_keys  # type: ignore[attr-defined]

    def test_contract_policy_predict_is_constant(self):
        from carbon_farming.contract_search import ContractPolicy
        raw = np.linspace(-1, 1, self._n_actions())
        policy = ContractPolicy(raw)
        a1, _ = policy.predict(np.zeros((1, 17)))
        a2, _ = policy.predict(np.ones((1, 17)))
        assert a1.shape == (1, len(raw))
        np.testing.assert_allclose(a1, a2)
        np.testing.assert_allclose(a1[0], raw, atol=1e-6)
        contract = policy.contract(SMALL_CFG)  # keys sorted: R first (raw -1), sri_water_management last (raw +1)
        assert contract["R"] == pytest.approx(0.0)
        assert contract["sri_water_management"] == pytest.approx(SMALL_CFG.action_payment_scale)

    def test_episode_return_matches_evaluate(self):
        from carbon_farming.contract_search import ContractPolicy, episode_return
        raw = np.zeros(self._n_actions())
        r_eval, _ = evaluate(ContractPolicy(raw), seed=SEED, config=SMALL_CFG, verbose=False)
        assert episode_return(raw, SEED, SMALL_CFG, [SEED]) == pytest.approx(r_eval)

    def test_grid_covers_structured_family(self):
        from carbon_farming.contract_search import GRID_A_VALS, grid_candidates
        assert grid_candidates(SMALL_CFG).shape == (21 * 11 * len(GRID_A_VALS), self._n_actions())
        cands = grid_candidates(SMALL_CFG, n_R=3, n_alpha=2, a_vals=(0, 100))
        assert cands.shape == (12, self._n_actions())
        assert cands.min() == pytest.approx(-1.0) and cands.max() == pytest.approx(1.0)

    def test_grid_candidates_take_explicit_payment_levels(self):
        from carbon_farming.contract_search import ContractPolicy, grid_candidates
        cands = grid_candidates(SMALL_CFG, n_R=2, n_alpha=2, a_vals=(0, 1, 2.5))
        assert cands.shape[0] == 2 * 2 * 3
        pays = sorted({round(ContractPolicy(c).contract(SMALL_CFG)["biochar_application"], 3) for c in cands})
        assert pays == pytest.approx([0.0, 1.0, 2.5], abs=1e-3)   # contracts are stored as float32

    def test_grid_picks_its_best_candidate(self):
        from carbon_farming.contract_search import episode_return, grid_candidates, run_grid
        noise = [1, 2]
        r = run_grid(SEED, SMALL_CFG, noise, **TINY_GRID)
        best = max(episode_return(c, SEED, SMALL_CFG, noise) for c in grid_candidates(SMALL_CFG, **TINY_GRID))
        assert r["method"] == "grid_fine"
        assert r["objective"] == pytest.approx(best)
        assert r["n_episodes"] == r["n_evals"] * len(noise) == 8 * len(noise)


class TestShareContracts:

    def test_share_contract_terms(self):
        from carbon_farming.contract_search import share_contract_policy
        c = share_contract_policy(SMALL_CFG, farmer_share=0.55, mrv_split=0.0).contract(SMALL_CFG)
        assert c["R"] == pytest.approx(0.55 * SMALL_CFG.carbon_market_price, abs=1e-4)
        assert c["mrv_split"] == pytest.approx(0.0, abs=1e-6)
        assert all(c[p] == pytest.approx(0.0, abs=1e-4) for p in PRACTICE_LIST)

    def test_first_best_is_full_share(self):
        from carbon_farming.eval_utils import first_best_policy
        c = first_best_policy(SMALL_CFG).contract(SMALL_CFG)
        assert c["R"] == pytest.approx(SMALL_CFG.carbon_market_price, abs=1e-4)
        assert c["mrv_split"] == pytest.approx(1.0, abs=1e-6)

    def test_share_reward_matches_hand_calculation(self):
        """Aggregator profit = (P - R) * credited carbon - (1 - alpha) * MRV of accepting farmers."""
        from carbon_farming.contract_search import share_contract_policy
        policy = share_contract_policy(SMALL_CFG, farmer_share=0.7, mrv_split=0.7)
        env = make_eval_env(seed=SEED, config=SMALL_CFG)
        obs, _ = env.reset(seed=SEED)
        base = env.unwrapped
        action, _ = policy.predict(obs.reshape(1, -1))
        _, reward, _, _, info = env.step(action.flatten())
        R = 0.7 * SMALL_CFG.carbon_market_price
        acc = info["acceptances"]
        expected = ((SMALL_CFG.carbon_market_price - R) * max(info["total_carbon"], 0.0)
                    - 0.3 * float((base._mrv_costs * acc).sum())) / 1e3  # type: ignore[attr-defined]
        assert reward == pytest.approx(expected, rel=1e-4, abs=1e-6)

    def test_comparison_policy_builds_share_contracts(self):
        from carbon_farming.eval_utils import SHARE_CONTRACTS, build_experiment, comparison_policy
        _, cfg = build_experiment("hybrid", "MH+AS", 1.0, 10.0)
        for method, (share, mrv_split) in SHARE_CONTRACTS.items():
            c = comparison_policy(method, "hybrid", "MH+AS", 1, 1.0, 10.0).contract(cfg)
            assert c["R"] == pytest.approx(share * cfg.carbon_market_price, abs=1e-3)
            assert c["mrv_split"] == pytest.approx(mrv_split, abs=1e-5)


class TestOptimisedShare:

    def test_share_grid_picks_a_share_contract(self):
        from carbon_farming.contract_search import ContractPolicy, run_share_grid
        r = run_share_grid(SEED, SMALL_CFG, [1], n_shares=11)
        s = r["share"]
        assert 0.0 <= s <= 1.0
        c = ContractPolicy(r["raw_action"]).contract(SMALL_CFG)
        assert c["R"] == pytest.approx(s * SMALL_CFG.carbon_market_price, abs=1e-3)
        assert c["mrv_split"] == pytest.approx(s, abs=1e-5)
        assert all(c[p] == pytest.approx(0.0, abs=1e-4) for p in PRACTICE_LIST)

    def test_share_grid_beats_its_own_grid_points(self):
        from carbon_farming.contract_search import episode_return, run_share_grid, share_contract_policy
        r = run_share_grid(SEED, SMALL_CFG, [1], n_shares=11)
        for s in (0.7, 0.0, 1.0):
            raw = share_contract_policy(SMALL_CFG, s, s).raw_action
            assert r["objective"] >= episode_return(raw, SEED, SMALL_CFG, [1]) - 1e-9


class TestRunContractSearch:

    def test_writes_each_method_and_skips_completed(self, tmp_path):
        from carbon_farming.contract_search import run_contract_search
        out = run_contract_search(SEED, SMALL_CFG, str(tmp_path), workers=2, methods=("grid_fine",),
                                  grid_fine=TINY_GRID)
        assert set(os.listdir(tmp_path)) == {"grid_fine_result.json"}
        (tmp_path / "grid_fine_result.json").write_text(json.dumps({**out["grid_fine"], "objective": 1e9}))
        out = run_contract_search(SEED, SMALL_CFG, str(tmp_path), workers=2, methods=("grid_fine", "share"),
                                  grid_fine=TINY_GRID, share={"n_shares": 11})
        assert out["grid_fine"]["objective"] == 1e9   # loaded, not rerun
        assert set(os.listdir(tmp_path)) == {"grid_fine_result.json", "share_result.json"}

    def test_comparison_policy_resolves_searched_contracts(self, tmp_path):
        from carbon_farming.contract_search import ContractPolicy, run_contract_search
        from carbon_farming.eval_utils import comparison_policy, experiment_save_path
        _, sp = experiment_save_path("hybrid", "MH+AS", 1, 1.0, 10.0, method="_opt", runs_dir=str(tmp_path))
        out = run_contract_search(1, SMALL_CFG, sp, workers=2, grid_fine=TINY_GRID, share={"n_shares": 11})
        args = ("hybrid", "MH+AS", 1, 1.0, 10.0)
        for method, stem in (("Grid search", "grid_fine"), ("Profit share (optimised)", "share")):
            policy = comparison_policy(method, *args, runs_dir=str(tmp_path))
            assert isinstance(policy, ContractPolicy)
            np.testing.assert_allclose(policy.raw_action, out[stem]["raw_action"], atol=1e-6)
        assert comparison_policy("Grid search", "hybrid", "MH+AS", 2, 1.0, 10.0, runs_dir=str(tmp_path)) is None


class TestPerFarmOutcomes:

    def test_no_contract_nobody_enrols_and_adds_nothing(self):
        from carbon_farming.eval_utils import no_contract_policy, per_farm_outcomes
        out = per_farm_outcomes(no_contract_policy(SMALL_CFG), SEED, SMALL_CFG)
        assert (out["adoption"] == 0).all()
        np.testing.assert_allclose(out["additional_carbon"], 0.0, atol=1e-9)
        np.testing.assert_allclose(out["farmer_surplus"], 0.0)

    def test_columns_and_identities(self):
        from carbon_farming.eval_utils import first_best_policy, per_farm_outcomes
        cfg = EnvConfig(num_farmers=8, num_seasons=3, carbon_obs_std=0.0, farmer_params=FarmerParams())
        out = per_farm_outcomes(first_best_policy(cfg), SEED, cfg)
        assert len(out) == cfg.num_farmers
        assert {"farm_size", "adoption", "farmer_surplus", "additional_carbon"} <= set(out.columns)
        # Farms that never enrol follow business as usual exactly, so add no carbon and no surplus.
        never = out["adoption"] == 0
        np.testing.assert_allclose(out.loc[never, "additional_carbon"], 0.0, atol=1e-9)
        np.testing.assert_allclose(out.loc[never, "farmer_surplus"], 0.0)
        # Enrolled farms accept only at non-negative utility.
        assert (out["farmer_surplus"] >= -1e-9).all()
