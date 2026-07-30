"""
First-best social welfare benchmark for CarbonFarmingEnv.

Under the first-best contract (R = carbon_market_price, no action payments,
mrv_split = 1), each farmer bears their own MRV cost and self-selects:
they accept iff their incremental surplus exceeds MRV costs.

    accept iff: yield_effect * selling_price + carbon_effect * market_price
                - adoption_cost - mrv_cost > 0  (incremental over status quo)

This is the socially efficient participation rule — a farmer whose net
contribution is negative is correctly excluded. Because R = market_price,
carbon payments cancel between aggregator revenue and farmer receipt, and
the aggregator bears zero MRV cost (mrv_split=1). Total social welfare is
therefore just the sum of accepted farmers' overall_utility (which already
nets out MRV costs).

Total first-best welfare = Σ_i  response_i.overall_utility  for accepted i

Usage:
    python -m carbon_farming.first_best_baseline one_seed

Multi-seed runs go through first_best_multi() / first_best_per_season(), which
take an explicit seed list; scripts/run_experiments.py calls them that way.
"""
import argparse
import logging
from typing import Callable

import numpy as np

from carbon_farming.carbon_environment_gym import CarbonFarmingEnv
from carbon_farming.config import EnvConfig, PRACTICES
from carbon_farming.utils import scale_reward, calculate_mrv_costs, set_env_logging


def _expected_delta_soc(farmer, farmer_actions) -> float:
    """Noise-free expected net SOC change (tCO2e/ha) for welfare noise correction."""
    decomp_per_ha = farmer.fp.h * farmer.soc
    if not farmer_actions:
        return -decomp_per_ha
    sat_deficit = max(0.0, 1.0 - farmer.soc / farmer.soc_saturation)
    active_mask = np.array([name in farmer_actions for name in farmer._practice_names])
    expected_input_per_ha = float((farmer._carbon_effects * farmer._efforts_array * active_mask).sum()) * sat_deficit
    return expected_input_per_ha - decomp_per_ha


def first_best(seed: int = 2018, config: EnvConfig = EnvConfig(), verbose: bool = True,
               per_season: bool = False, noise_seed: int | None = None) -> float | list[float]:
    """
    Compute first-best total social welfare over a full episode.

    Returns welfare summed across all seasons, scaled by /1e3 to match
    the reward scale used by the RL agent and the contract-search baselines.

    If ``per_season=True``, returns a list of per-season welfare values instead.

    ``seed`` fixes the farmer population (drawn once at env construction).
    ``noise_seed``, if given, seeds the reset/noise RNG independently of the
    population.
    """
    set_env_logging(True)
    env = CarbonFarmingEnv(seed=seed, config=config)
    env.reset(seed=noise_seed if noise_seed is not None else seed)

    market_price = env.cfg.carbon_market_price

    total_welfare = 0.0
    season_welfares: list[float] = []

    for season in range(config.num_seasons):
        season_welfare = 0.0
        season_carbon = 0.0
        acceptances = []

        for i, farmer in enumerate(env.farmers):
            # mrv_split = 1: farmer pays full MRV cost, aggregator pays nothing.
            # Farmer self-selects: only accepts if net surplus > 0.
            farmer_mrv_cost = calculate_mrv_costs(env.farm_sizes[i])
            fb_contract = {a: 0.0 for a in PRACTICES}
            fb_contract["R"] = market_price

            response = farmer.best_response(fb_contract, farmer_mrv_cost=farmer_mrv_cost)
            acceptances.append(response.accepted)

            if response.accepted:
                # Compute expected carbon before noise is applied (same SOC state).
                expected_seq = _expected_delta_soc(farmer, response.actions) * farmer.farm_size
                carbon_seq = farmer.update_soil(
                    response.actions, env.np_random, env.cfg.carbon_obs_std
                )
                season_carbon += carbon_seq
                # overall_utility includes R * expected_carbon at R = market_price.
                # Add the noise correction so welfare reflects actual realized carbon.
                noise_correction = market_price * (carbon_seq - expected_seq)
                season_welfare += response.overall_utility + noise_correction
            else:
                # Mirror carbon_environment_gym: non-accepting farmers still
                # update soil with their not-participating actions (response.actions).
                farmer.update_soil(response.actions, env.np_random, env.cfg.carbon_obs_std)

        season_welfare_scaled = scale_reward(season_welfare)
        total_welfare += season_welfare_scaled
        season_welfares.append(season_welfare_scaled)

        env.season_count += 1

        if verbose:
            adoption_rate = sum(acceptances) / env.cfg.num_farmers
            print(
                f"  Season {season + 1:2d} | welfare={season_welfare_scaled:8.4f} | "
                f"adoption={adoption_rate:.0%} | carbon={season_carbon:.2f}"
            )

    if verbose:
        print(f"\nFirst-best total welfare : {total_welfare:.4f}")
        print(f"(market_price={market_price:.0f} $/tCO2e, seed={seed})")

    if per_season:
        return season_welfares
    return total_welfare


def first_best_per_season(config: EnvConfig = EnvConfig(), seeds: list[int] | None = None,
                          noise_seed_fn: Callable[[int], int] | None = None) -> list[float]:
    """Run first-best across multiple seeds and return per-season welfare averaged across seeds.

    ``noise_seed_fn``, if given, is applied to each seed to derive an
    independent noise seed (e.g. ``utils.held_out_noise_seed``), decoupling
    the noise draw from the population seed for every seed in ``seeds``.
    """
    if seeds is None:
        raise ValueError("seeds must be provided")
    all_seasons: list[list[float]] = []
    for seed in seeds:
        ns = noise_seed_fn(seed) if noise_seed_fn is not None else None
        all_seasons.append(first_best(seed=seed, config=config, verbose=False, per_season=True, noise_seed=ns))
    n_seasons = min(len(s) for s in all_seasons)
    return [
        float(np.mean([all_seasons[s][t] for s in range(len(seeds))]))
        for t in range(n_seasons)
    ]


def first_best_multi(config: EnvConfig = EnvConfig(), verbose: bool = True, seeds: list[int] | None = None,
                     noise_seed_fn: Callable[[int], int] | None = None) -> float:
    """Run first-best across multiple seeds and return mean welfare.

    ``noise_seed_fn``, if given, is applied to each seed to derive an
    independent noise seed, decoupling the noise draw from the population
    seed for every seed in ``seeds``.
    """
    if seeds is None:
        raise ValueError("seeds must be provided")
    results = []
    for seed in seeds:
        ns = noise_seed_fn(seed) if noise_seed_fn is not None else None
        welfare = first_best(seed=seed, config=config, verbose=False, noise_seed=ns)
        results.append(welfare)
        if verbose:
            print(f"  Seed {seed:>5d} | welfare={welfare:8.4f}")

    mean = float(np.mean(results))
    std = float(np.std(results))
    if verbose:
        print(f"\nMean welfare: {mean:.4f} +/- {std:.4f}  ({len(seeds)} seeds)")
    return mean


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed_mode", nargs="?", default="all_seeds", choices=["one_seed", "all_seeds"])
    parser.add_argument(
        "--log-level", choices=["none", "info", "debug"], default="info",
        help="Logging verbosity: info=contract+response (default), debug=full trace, none=silent",
    )
    args = parser.parse_args()

    fmt = logging.Formatter("%(name)s: %(message)s")
    root_logger = logging.getLogger()
    if args.log_level != "none":
        fh = logging.FileHandler("first_best.log", mode="w")
        fh.setLevel(logging.DEBUG if args.log_level == "debug" else logging.INFO)
        fh.setFormatter(fmt)
        root_logger.addHandler(fh)
        root_logger.setLevel(logging.DEBUG if args.log_level == "debug" else logging.INFO)

    if args.seed_mode == "all_seeds":
        parser.error("all_seeds requires --seeds argument (seed list removed from config)")
    else:
        first_best(seed=2018)

    if args.log_level != "none":
        print("Log saved to first_best.log")