"""
Evaluate the environment under a fixed (static) contract.

This isolates SOC dynamics from the RL agent's adaptive behaviour:
every season offers the exact same contract, so any changes in adoption,
carbon sequestration, or reward over time are purely due to soil/farmer dynamics.

Usage:
    python scripts/evaluate_static_contract.py                       # default: R=30, single seed
    python scripts/evaluate_static_contract.py --R 50                # custom R
    python scripts/evaluate_static_contract.py --R 30 --seeds 2018 5649 415  # across seeds
    python scripts/evaluate_static_contract.py --R 0 --contract-type result-based
"""
import argparse
import numpy as np

from carbon_farming.carbon_environment_gym import CarbonFarmingEnv
from carbon_farming.config import EnvConfig, PRACTICES
from carbon_farming.utils import unscale_action_dict


def build_static_action(R: float, mrv_split: float, contract_type: str) -> dict:
    """Build a pre-scaled action dict (already in domain units, not raw [-1,1])."""
    action: dict = {"mrv_split": mrv_split}
    if contract_type in ("hybrid", "result-based"):
        action["R"] = R
    if contract_type in ("hybrid", "action"):
        for p in PRACTICES:
            action[p] = 0.0
    return action


def evaluate_static(
    R: float,
    mrv_split: float,
    seed: int = 2018,
    config: EnvConfig = EnvConfig(),
    verbose: bool = True,
) -> tuple[float, float]:
    """Run one episode with a fixed contract. Returns (total_reward, mean_adoption)."""
    env = CarbonFarmingEnv(seed=seed, config=config)
    env.reset(seed=seed)

    static_action = build_static_action(R, mrv_split, config.contract_type)

    total_reward = 0.0
    adoption_rates: list[float] = []

    if verbose:
        print(f"\n{'':2s}{'Season':>6s} | {'Reward':>8s} | {'Adopt':>6s} | {'Carbon':>8s} | {'Mean SOC':>8s}")
        print(f"  {'─' * 6}─┼─{'─' * 8}─┼─{'─' * 6}─┼─{'─' * 8}─┼─{'─' * 8}")

    raw_action = unscale_action_dict(static_action, config)

    for step in range(config.num_seasons):
        obs, reward, done, _, info = env.step(raw_action)

        total_reward += float(reward)
        adoption_rates.append(info["adoption_rate"])
        mean_soc = float(np.mean([f.soc for f in env.farmers]))

        if verbose:
            print(
                f"  {step + 1:5d}  | {reward:8.4f} | {info['adoption_rate']:5.0%} | "
                f"{info['total_carbon']:8.2f} | {mean_soc:8.2f}"
            )
        if done:
            break

    env.close()
    mean_adoption = float(np.mean(adoption_rates)) if adoption_rates else 0.0

    if verbose:
        print(f"\n  Total reward: {total_reward:.4f}  |  Mean adoption: {mean_adoption:.0%}  (seed={seed})")

    return total_reward, mean_adoption



def main():
    parser = argparse.ArgumentParser(description="Evaluate environment with a fixed static contract.")
    parser.add_argument("--R", type=float, default=30.0, help="Carbon payment rate ($/tCO2e, default 30)")
    parser.add_argument("--mrv-split", type=float, default=0.5, help="MRV cost split to farmers (0-1, default 0.5)")
    parser.add_argument("--seed", type=int, default=2018, help="Random seed (default 2018)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Run across multiple seeds")
    parser.add_argument("--contract-type", choices=["hybrid", "result-based", "action"], default="hybrid")
    args = parser.parse_args()

    config = EnvConfig(contract_type=args.contract_type, rejection_penalty=0.0)

    print(f"Static contract: R=${args.R:.1f}/tCO2e, mrv_split={args.mrv_split:.2f}, type={args.contract_type}")

    if args.seeds:
        rewards, adoptions = [], []
        for seed in args.seeds:
            r, a = evaluate_static(args.R, args.mrv_split, seed=seed, config=config, verbose=False)
            rewards.append(r)
            adoptions.append(a)
            print(f"  Seed {seed:>5d} | reward={r:8.4f} | adoption={a:.0%}")

        print(f"\nMean reward: {np.mean(rewards):.4f} +/- {np.std(rewards):.4f}  |  "
              f"Mean adoption: {np.mean(adoptions):.0%}  ({len(args.seeds)} seeds)")
    else:
        evaluate_static(args.R, args.mrv_split, seed=args.seed, config=config, verbose=True)


if __name__ == "__main__":
    main()
