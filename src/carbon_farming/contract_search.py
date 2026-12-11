"""Non-RL baselines: the best *static* contract found by grid search, and profit-share contracts.

A static contract offers the same (a, alpha, R) every season. Searching for it directly
benchmarks the RL agent against numerical optimisation within that family; the
unoptimised profit-share contracts used in practice are built here too.

Each search optimises one fixed farmer population (``seed``), as RL training does
(``make_eval_env(seed=tc.seed)``). The objective is the mean undiscounted episode
reward over a fixed set of common-random-number noise seeds, all disjoint from
``utils.held_out_noise_seed``. That makes the objective deterministic, and the
held-out evaluation in the notebooks is never used for selection.
"""
import json
import os
import time
from itertools import product
from multiprocessing import get_context

import numpy as np

from carbon_farming.aggregator import Aggregator
from carbon_farming.config import EnvConfig
from carbon_farming.training_utils import make_eval_env
from carbon_farming.utils import scale_action_dict, unscale_action

N_NOISE_SEEDS = 4


def optimisation_noise_seeds(seed: int, n: int = N_NOISE_SEEDS) -> list[int]:
    """CRN noise seeds for the search objective; disjoint from held_out_noise_seed(seed)."""
    return [seed * 1000 + k for k in range(n)]


def action_keys(config: EnvConfig) -> list[str]:
    """Contract keys in the order of the flattened action vector (FlattenActionWrapper)."""
    return list(Aggregator(config).get_action_space().spaces.keys())


class ContractPolicy:
    """A static contract behind SB3's ``predict`` interface.

    Drop-in for a TQC model in ``evaluate`` and ``collect_per_farmer_data``: it
    ignores the observation and returns the same raw [-1, 1] action every season.
    """

    def __init__(self, raw_action) -> None:
        self.raw_action = np.clip(np.asarray(raw_action, dtype=np.float32), -1.0, 1.0)

    def predict(self, obs, deterministic: bool = True):
        n = np.asarray(obs).reshape(-1, np.asarray(obs).shape[-1]).shape[0]
        return np.tile(self.raw_action, (n, 1)), None

    def contract(self, config: EnvConfig) -> dict:
        """The contract in domain units (R in $/tCO2e, payments in $/ha, alpha in [0, 1])."""
        raw = {k: np.array([v]) for k, v in zip(action_keys(config), self.raw_action)}
        return scale_action_dict(raw, config)


def share_contract_policy(config: EnvConfig, farmer_share: float, mrv_split: float) -> ContractPolicy:
    """A share contract: R = farmer_share * P, no action payments, farmer bears ``mrv_split`` of MRV.

    ``farmer_share=1, mrv_split=1`` is the first-best contract.
    """
    keys = action_keys(config)
    scaled = {k: farmer_share * config.carbon_market_price if k == "R"
              else mrv_split if k == "mrv_split" else 0.0 for k in keys}
    return ContractPolicy([unscale_action(k, scaled[k], config) for k in keys])


def episode_return(raw_action, seed: int, config: EnvConfig, noise_seeds: list[int]) -> float:
    """Mean total (scaled) reward of a static contract over ``noise_seeds``, population fixed by ``seed``."""
    env = make_eval_env(seed, config=config)
    action = np.asarray(raw_action, dtype=np.float32)
    totals = []
    for ns in noise_seeds:
        env.reset(seed=ns)
        total = 0.0
        for _ in range(config.num_seasons):
            _, reward, done, _, _ = env.step(action)
            total += float(reward)
            if done:
                break
        totals.append(total)
    env.close()
    return float(np.mean(totals))


class _NegReturn:
    """Picklable minimisation objective for multiprocessing workers."""

    def __init__(self, seed: int, config: EnvConfig, noise_seeds: list[int]) -> None:
        self.seed, self.config, self.noise_seeds = seed, config, noise_seeds

    def __call__(self, raw_action) -> float:
        return -episode_return(raw_action, self.seed, self.config, self.noise_seeds)


# Uniform payment levels a-bar ($/ha) for the grid: $1 steps up to $10/ha, where the fixed-MRV
# optimum lies (about $1-4/ha), then coarser up to action_payment_scale.
GRID_A_VALS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 50, 75, 100)


def grid_candidates(config: EnvConfig, n_R: int = 21, n_alpha: int = 11, a_vals=GRID_A_VALS) -> np.ndarray:
    """Raw action vectors for the structured family (R, alpha, one uniform payment a-bar).

    Axes absent from the contract type are dropped (no R for ``action``, no
    payments for ``result-based``).
    """
    keys = action_keys(config)
    R_vals = np.linspace(0.0, config.carbon_market_price, n_R) if "R" in keys else [0.0]
    alpha_vals = np.linspace(0.0, 1.0, n_alpha)
    if not any(k not in ("R", "mrv_split") for k in keys):
        a_vals = [0.0]

    candidates = []
    for R, alpha, a in product(R_vals, alpha_vals, a_vals):
        scaled = {k: (R if k == "R" else alpha if k == "mrv_split" else a) for k in keys}
        candidates.append([unscale_action(k, scaled[k], config) for k in keys])
    return np.asarray(candidates, dtype=np.float64)


def _result(method: str, raw, objective: float, n_evals: int, noise_seeds: list[int],
            wall_time: float, config: EnvConfig, **extra) -> dict:
    return {
        "method":      method,
        "raw_action":  np.asarray(raw, dtype=np.float64).tolist(),
        "contract":    ContractPolicy(raw).contract(config),
        "objective":   objective,
        "n_evals":     n_evals,
        "n_episodes":  n_evals * len(noise_seeds),
        "noise_seeds": noise_seeds,
        "wall_time_s": wall_time,
        **extra,
    }


def run_grid(seed: int, config: EnvConfig, noise_seeds: list[int], map_fn=map,
             n_R: int = 21, n_alpha: int = 11, a_vals=GRID_A_VALS) -> dict:
    """Exhaustive search over the (R, alpha, a-bar) grid. Returns a result dict."""
    t0 = time.perf_counter()
    candidates = grid_candidates(config, n_R, n_alpha, a_vals)
    neg = np.array(list(map_fn(_NegReturn(seed, config, noise_seeds), candidates)))
    best = int(np.argmin(neg))
    return _result("grid_fine", candidates[best], float(-neg[best]), len(candidates), noise_seeds,
                   time.perf_counter() - t0, config)


def run_share_grid(seed: int, config: EnvConfig, noise_seeds: list[int], map_fn=map,
                   n_shares: int = 101) -> dict:
    """Profit-maximising profit share: search R = s*P with the farmer bearing share s of MRV.

    A one-parameter contract (no action payments), the simplest family that can exclude
    farmers: unlike a pure revenue share (aggregator pays all MRV), farmers face a
    participation cost. ``share`` in the result is the chosen s.
    """
    t0 = time.perf_counter()
    shares = np.linspace(0.0, 1.0, n_shares)
    candidates = np.array([share_contract_policy(config, s, s).raw_action for s in shares], dtype=np.float64)
    neg = np.array(list(map_fn(_NegReturn(seed, config, noise_seeds), candidates)))
    best = int(np.argmin(neg))
    return _result("share", candidates[best], float(-neg[best]), len(candidates), noise_seeds,
                   time.perf_counter() - t0, config, share=float(shares[best]))


# Search methods -> result file stem. The grid's stem is "grid_fine" (its payment levels are
# GRID_A_VALS), matching the stored results in runs/baselines.
SEARCHES = {"grid_fine": run_grid, "share": run_share_grid}


def run_contract_search(seed: int, config: EnvConfig, save_dir: str, workers: int | None = None,
                        methods: tuple[str, ...] = ("grid_fine", "share"), **search_kwargs) -> dict[str, dict]:
    """Run the searches in ``methods`` (keys of SEARCHES) for one population.

    Writes ``{method}_result.json`` per method to ``save_dir`` and returns the results by
    method. Completed searches are skipped, so methods can be added later to a directory
    that already has some.
    """
    os.makedirs(save_dir, exist_ok=True)
    noise_seeds = optimisation_noise_seeds(seed)
    results: dict[str, dict] = {}
    # forkserver, not fork: callers may already hold CUDA (e.g. a notebook that loaded TQC).
    with get_context("forkserver").Pool(workers) as pool:
        for method in methods:
            path = os.path.join(save_dir, f"{method}_result.json")
            if os.path.exists(path):
                with open(path) as f:
                    results[method] = json.load(f)
                print(f"  Skipping {method} (already done, objective={results[method]['objective']:.4f})")
                continue
            r = results[method] = SEARCHES[method](seed, config, noise_seeds, map_fn=pool.map,
                                                   **search_kwargs.get(method, {}))
            print(f"  {method:>9s}: objective={r['objective']:.4f}  episodes={r['n_episodes']}  "
                  f"time={r['wall_time_s']:.0f}s")
            with open(path, "w") as f:
                json.dump(r, f, indent=2)
    return results
