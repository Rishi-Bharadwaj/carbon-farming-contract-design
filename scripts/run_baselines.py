"""
Contract-search baselines for comparison with the trained TQC agents.

For each experiment row and seed, searches for the best *static* contract on that
seed's farmer population (the same population TQC was trained and evaluated on):

- grid search over (R, alpha, one uniform action payment)
- the profit-maximising profit share (R = s*P, farmer bears share s of MRV; search over s)

Results go to ``runs/baselines/{name}_opt/seed_X/``; RL run directories are never
touched. The unoptimised 70% profit share needs no search and is built directly in
notebooks/mrv_counterfactual.ipynb (eval_utils.SHARE_CONTRACTS), which makes paper Tables 5 and 6.

Usage:
    python scripts/run_baselines.py                  # grid and share on both rows, all 25 TRAIN_SEEDS (Tables 5, 6)
    python scripts/run_baselines.py --n-seeds 10     # first 10 of TRAIN_SEEDS
    python scripts/run_baselines.py --stage share    # optimised profit share only
    python scripts/run_baselines.py --seeds 2018     # explicit seeds
    python scripts/run_baselines.py --rows hybrid_MH+AS_var_fs_no_fixed_mrv   # one row
"""
import argparse
import json
import os

from tqdm import tqdm

from carbon_farming.config import TRAIN_SEEDS
from carbon_farming.contract_search import ContractPolicy, run_contract_search
from carbon_farming.eval_utils import build_experiment
from carbon_farming.training_utils import evaluate
from carbon_farming.utils import save_run_config, set_env_logging


BASELINES_DIR = "runs/baselines"

# Worker processes for the search; None = all cores.
SEARCH_WORKERS = None

# (contract_type, ablation, farm_size_min, farm_size_max, mrv): MH+AS (1-10 ha) under fixed MRV
# and the no-fixed counterfactual (runs/no_fixed_mrv).
ROWS = [
    ("hybrid", "MH+AS",   1.0, 10.0, "default"),
    ("hybrid", "MH+AS",   1.0, 10.0, "no_fixed"),
]


def row_experiment(row: tuple) -> tuple[str, "EnvConfig"]:
    """(name, EnvConfig) for a row (contract_type, ablation, fs_min, fs_max, mrv)."""
    contract_type, ablation, fs_min, fs_max, mrv = row
    return build_experiment(contract_type, ablation, fs_min, fs_max, mrv=mrv)


def run_baseline(row: tuple, seed: int, methods: tuple[str, ...]) -> dict:
    """Search and evaluate contracts for one row and seed. Returns eval results by method.

    The in-sample evaluation on ``seed`` mirrors the TQC runs' eval_results.json;
    the contracts themselves were selected on separate CRN noise seeds.
    """
    name, cfg = row_experiment(row)
    save_path = os.path.join(BASELINES_DIR, f"{name}_opt", f"seed_{seed}")

    eval_json = os.path.join(save_path, "eval_results.json")
    evals: dict = {}
    if os.path.exists(eval_json):
        with open(eval_json) as f:
            evals = json.load(f)
        if all(m in evals for m in methods):
            return evals

    os.makedirs(save_path, exist_ok=True)
    save_run_config(save_path, cfg)
    print(f"\n  {name}  seed={seed}  methods={methods}")
    set_env_logging(False)
    results = run_contract_search(seed, cfg, save_path, workers=SEARCH_WORKERS, methods=methods)

    for method in methods:
        reward, adoption = evaluate(ContractPolicy(results[method]["raw_action"]), seed=seed, config=cfg,
                                    verbose=False)
        evals[method] = {"reward": reward, "mean_adoption": adoption}
    with open(eval_json, "w") as f:
        json.dump(evals, f, indent=2)
    return evals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["grid", "share", "all"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="explicit seeds")
    parser.add_argument("--n-seeds", type=int, default=None, help="first N of TRAIN_SEEDS")
    parser.add_argument("--rows", nargs="+", default=None,
                        help="only these rows, by name, e.g. hybrid_MH+AS_var_fs")
    args = parser.parse_args()
    seeds = args.seeds or TRAIN_SEEDS[:args.n_seeds]  # completed seeds are skipped on expansion
    rows = [r for r in ROWS if args.rows is None or row_experiment(r)[0] in args.rows]

    if args.stage in ("grid", "all"):
        for seed in tqdm(seeds, desc="Grid", unit="seed"):
            for row in rows:
                evals = run_baseline(row, seed, methods=("grid_fine",))
                print(f"    {row_experiment(row)[0]} seed={seed}: grid={evals['grid_fine']['reward']:.2f}")

    if args.stage in ("share", "all"):
        for seed in tqdm(seeds, desc="Profit share", unit="seed"):
            for row in rows:
                evals = run_baseline(row, seed, methods=("share",))
                name, _ = row_experiment(row)
                with open(os.path.join(BASELINES_DIR, f"{name}_opt", f"seed_{seed}", "share_result.json")) as f:
                    share = json.load(f)["share"]
                print(f"    {name} seed={seed}: share={share:.2f}  reward={evals['share']['reward']:.2f}")
