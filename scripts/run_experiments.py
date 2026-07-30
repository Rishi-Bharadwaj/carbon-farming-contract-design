"""
Ablation experiment runner for carbon farming paper.

Runs RL training (TQC, 2-phase curriculum) + first-best baseline for each
(contract_type, ablation) combination. Each seed is a separate run that
trains and evaluates on the same seed.

Usage:
    python run_experiments.py                  # run all experiments

Comment/uncomment entries in EXPERIMENTS to run subsets.
"""
import json
import logging
import os
from dataclasses import replace

from tqdm import tqdm

from carbon_farming.config import TrainConfig, RUNS_DIR, TRAIN_SEEDS, FarmerParams as _FarmerDefaults

_FP_DEFAULTS = _FarmerDefaults()
from carbon_farming.eval_utils import ABLATIONS, NUM_FARMERS, NUM_SEASONS, CARBON_OBS_STD
from carbon_farming.first_best_baseline import first_best
from carbon_farming.train import run_training
from carbon_farming.training_utils import evaluate
from carbon_farming.utils import set_env_logging, experiment_name, make_env_config, save_run_config, print_summary


CONTRACT_TYPES = ["result-based", "action", "hybrid"]

# ---------------------------------------------------------------------------
# Experiment grid — comment out rows you don't want to run
# (contract_type, ablation_name, farm_size_min, farm_size_max, soc_min, soc_max)
# ---------------------------------------------------------------------------
EXPERIMENTS = [
    # Main ablation grid (fixed farm size)
    ("hybrid",        "MH+AS",   5.5, 5.5, 30, 80),
    ("hybrid",        "MH only", 5.5, 5.5, 30, 80),
    ("hybrid",        "AS only", 5.5, 5.5, 30, 80),
    ("hybrid",        "neither", 5.5, 5.5, 30, 80),
    # Varied farm size (1–10 ha)
    ("hybrid",        "MH+AS",   1.0, 10.0, 30, 80),
    ("hybrid",        "MH only", 1.0, 10.0, 30, 80),
    ("hybrid",        "AS only", 1.0, 10.0, 30, 80),
    ("hybrid",        "neither", 1.0, 10.0, 30, 80),
]


def run_rl_experiment(
    contract_type: str,
    ablation: str,
    train_seed: int,
    farm_size_min: float,
    farm_size_max: float,
    soc_min: float,
    soc_max: float,
) -> tuple[str, float]:
    """Train and evaluate one RL experiment. Returns (name, mean_reward)."""
    name = experiment_name(contract_type, ablation)
    if farm_size_min != farm_size_max:
        name = f"{name}_var_fs"
    if soc_min != _FP_DEFAULTS.farmer_soc_min or soc_max != _FP_DEFAULTS.farmer_soc_max:
        name = f"{name}_soc{int(soc_min)}_{int(soc_max)}"
    fp = ABLATIONS[ablation]
    fp = replace(fp, farm_size_min=farm_size_min, farm_size_max=farm_size_max,
                 farmer_soc_min=soc_min, farmer_soc_max=soc_max)

    cfg = make_env_config(fp, NUM_FARMERS, NUM_SEASONS, CARBON_OBS_STD, contract_type=contract_type)

    save_path = os.path.join(RUNS_DIR, name, f"seed_{train_seed}")

    # Skip if already completed
    eval_json = os.path.join(save_path, "eval_results.json")
    if os.path.exists(eval_json):
        with open(eval_json) as f:
            prev = json.load(f)
        print(f"  Skipping {name} seed={train_seed} (already done, reward={prev['reward']:.4f})")
        return name, prev["reward"]

    os.makedirs(save_path, exist_ok=True)

    tc = TrainConfig(
        seed=train_seed,
        save_path=save_path,
    )

    save_run_config(save_path, cfg, tc)

    # Set up debug logging to file
    log_file = os.path.join(save_path, "train.log")
    root_logger = logging.getLogger()

    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    root_logger.addHandler(fh)
    root_logger.setLevel(logging.DEBUG)

    print(f"\n{'='*60}")
    print(f"  RL: {name}  (seed={train_seed})")
    print(f"{'='*60}")

    set_env_logging(False)
    best_model, _ = run_training(cfg, tc, save_path, title=f"TQC {name}")

    # Clean up training log handler
    root_logger.removeHandler(fh)
    fh.close()

    # --- Evaluation on the same seed ---
    eval_log = os.path.join(save_path, "eval.log")
    eval_fh = logging.FileHandler(eval_log, mode="w")
    eval_fh.setLevel(logging.DEBUG)
    eval_fh.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    root_logger.addHandler(eval_fh)
    root_logger.setLevel(logging.DEBUG)

    print(f"\n--- Eval: {name} (seed={train_seed}) ---")
    total_reward, mean_adoption = evaluate(best_model, seed=train_seed, config=cfg)

    root_logger.removeHandler(eval_fh)
    eval_fh.close()
    root_logger.setLevel(logging.WARNING)

    eval_results = {"seed": train_seed, "reward": total_reward, "mean_adoption": mean_adoption}
    with open(os.path.join(save_path, "eval_results.json"), "w") as f:
        json.dump(eval_results, f, indent=2)

    return name, total_reward


def run_first_best_experiment(
    ablation: str,
    seed: int,
    farm_size_min: float,
    farm_size_max: float,
    soc_min: float,
    soc_max: float,
) -> tuple[str, float]:
    """Run first-best baseline for one ablation + seed. Returns (name, welfare)."""
    name = f"first_best_{ablation}"
    if farm_size_min != farm_size_max:
        name = f"{name}_var_fs"
    if soc_min != _FP_DEFAULTS.farmer_soc_min or soc_max != _FP_DEFAULTS.farmer_soc_max:
        name = f"{name}_soc{int(soc_min)}_{int(soc_max)}"
    fp = ABLATIONS[ablation]
    fp = replace(fp, farm_size_min=farm_size_min, farm_size_max=farm_size_max,
                 farmer_soc_min=soc_min, farmer_soc_max=soc_max)

    eval_cfg = make_env_config(fp, NUM_FARMERS, NUM_SEASONS, CARBON_OBS_STD)
    save_path = os.path.join(RUNS_DIR, name, f"seed_{seed}")

    # Skip if already completed
    result_file = os.path.join(save_path, "first_best_result.json")
    if os.path.exists(result_file):
        with open(result_file) as f:
            prev = json.load(f)
        print(f"  Skipping first-best {ablation} seed={seed} (already done, welfare={prev['welfare']:.4f})")
        return name, prev["welfare"]

    os.makedirs(save_path, exist_ok=True)

    save_run_config(save_path, eval_cfg)

    # Set up debug logging to file
    log_file = os.path.join(save_path, "first_best.log")
    root_logger = logging.getLogger()

    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    root_logger.addHandler(fh)
    root_logger.setLevel(logging.DEBUG)

    print(f"\n{'='*60}")
    print(f"  First-best: {ablation}  (seed={seed})")
    print(f"{'='*60}")

    welfare: float = first_best(seed=seed, config=eval_cfg)  # type: ignore[assignment]

    # Clean up logging
    root_logger.removeHandler(fh)
    fh.close()
    root_logger.setLevel(logging.WARNING)

    with open(result_file, "w") as f:
        json.dump({"welfare": welfare}, f, indent=2)

    return name, welfare


if __name__ == "__main__":
    # Determine unique (ablation, farm_size_min, farm_size_max, soc_min, soc_max) pairs for first-best
    fb_needed = sorted(set((abl, fs_min, fs_max, soc_min, soc_max)
                           for _, abl, fs_min, fs_max, soc_min, soc_max in EXPERIMENTS))

    # Run first-best baselines (one per ablation per seed)
    fb_results = {}
    for seed in tqdm(TRAIN_SEEDS, desc="First-best baselines", unit="seed"):
        for ablation, fs_min, fs_max, soc_min, soc_max in fb_needed:
            name, welfare = run_first_best_experiment(ablation, seed, fs_min, fs_max, soc_min, soc_max)
            fb_results[f"{name}_seed{seed}"] = welfare

    # Run RL experiments (skips already-completed)
    total_runs = len(EXPERIMENTS) * len(TRAIN_SEEDS)
    rl_results = {}
    run_count = 0
    seed_pbar = tqdm(TRAIN_SEEDS, desc="Seeds", unit="seed", position=0)
    for train_seed in seed_pbar:
        seed_pbar.set_postfix(seed=train_seed)

        exp_pbar = tqdm(EXPERIMENTS, desc=f"  Experiments (seed={train_seed})", unit="exp", position=1, leave=False)
        for contract_type, ablation, fs_min, fs_max, soc_min, soc_max in exp_pbar:
            exp_name = experiment_name(contract_type, ablation)
            if fs_min != fs_max:
                exp_name = f"{exp_name}_var_fs"
            if soc_min != _FP_DEFAULTS.farmer_soc_min or soc_max != _FP_DEFAULTS.farmer_soc_max:
                exp_name = f"{exp_name}_soc{int(soc_min)}_{int(soc_max)}"
            exp_pbar.set_postfix(experiment=exp_name)
            name, reward = run_rl_experiment(contract_type, ablation, train_seed, fs_min, fs_max, soc_min, soc_max)
            key = f"{name}_seed{train_seed}"
            rl_results[key] = reward
            run_count += 1
        exp_pbar.close()

    seed_pbar.set_postfix(done=f"{run_count}/{total_runs} runs")

    print_summary(rl_results, fb_results)
