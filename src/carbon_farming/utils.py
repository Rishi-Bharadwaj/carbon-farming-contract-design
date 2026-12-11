import json
import os
from dataclasses import asdict

import pandas as pd

from carbon_farming.config import EnvConfig, FarmerParams, MRVParams, TrainConfig, DEFAULT_CONFIG, MRV


def scale_action(key: str, raw: float, config: EnvConfig = DEFAULT_CONFIG) -> float:
    """Map raw RL output [-1, 1] to a domain-meaningful value.

    These are the contract ranges of the paper's (a, alpha, R):
    mrv_split: [-1,1] -> [0,1]  = alpha, the farmer's MRV share
    R:         [-1,1] -> [0, P] capped at the carbon market price
    actions:   [-1,1] -> [0, a_max] per-practice action payments
               so raw=-1 -> $0, raw=0 -> $scale/2, raw=1 -> $scale.
    """
    if key == 'mrv_split':
        return (raw + 1) / 2
    elif key == 'R':
        return (raw + 1) / 2 * config.carbon_market_price
    else:
        return (raw + 1) / 2 * config.action_payment_scale


def scale_action_dict(action: dict, config: EnvConfig = DEFAULT_CONFIG) -> dict:
    """Apply scale_action to every key in a raw action dict.

    Input values may be numpy arrays of shape (1,) as produced by SB3.
    Output values are plain Python floats at domain-meaningful scale.
    """
    import numpy as np
    return {k: scale_action(k, float(np.asarray(v).flat[0]), config) for k, v in action.items()}


def unscale_action(key: str, scaled: float, config: EnvConfig = DEFAULT_CONFIG) -> float:
    """Inverse of scale_action: map domain-meaningful value back to raw [-1, 1]."""
    if key == 'mrv_split':
        return scaled * 2 - 1
    elif key == 'R':
        return scaled / config.carbon_market_price * 2 - 1 if config.carbon_market_price > 0 else 0.0
    else:
        return scaled / config.action_payment_scale * 2 - 1 if config.action_payment_scale > 0 else 0.0


def unscale_action_dict(action: dict, config: EnvConfig = DEFAULT_CONFIG) -> dict:
    """Inverse of scale_action_dict: domain-meaningful values → raw [-1, 1] arrays."""
    import numpy as np
    return {k: np.array([unscale_action(k, float(v), config)], dtype=np.float32) for k, v in action.items()}


def scale_reward(profit: float) -> float:
    """Normalise raw profit to RL reward scale.

    Training detail with no paper counterpart. It cancels in the reported
    profit-capture ratio, since first-best welfare is scaled identically.
    """
    return profit / 1e3


def calculate_mrv_costs(total_area: float, mrv: MRVParams = MRV) -> float:
    """Eq. (1): MRV cost m = m_0 + m_1 * f^delta."""
    return mrv.fixed_cost + mrv.variable_cost * (total_area ** mrv.delta)


def set_env_logging(enabled: bool) -> None:
    """Enable or disable per-step logging in the environment hot path."""
    from carbon_farming import farmer
    from carbon_farming import carbon_environment_gym
    from carbon_farming import aggregator
    farmer._LOG = enabled
    carbon_environment_gym._LOG = enabled
    aggregator._LOG = enabled


def experiment_name(contract_type: str, ablation: str) -> str:
    return f"{contract_type}_{ablation}"


def held_out_noise_seed(seed: int) -> int:
    """Deterministic noise seed distinct from the population seed `seed`.

    Lets evaluation code hold the farmer population fixed (same `seed`) while
    drawing carbon_obs_std noise from a seed that was never used for
    training-time selection or the in-sample reward.
    """
    return seed + 999_000_000


def make_env_config(
    fp: FarmerParams,
    num_farmers: int,
    num_seasons: int,
    carbon_obs_std: float,
    rejection_penalty: float = 0.0,
    contract_type: str = "hybrid",
    mrv: MRVParams = MRV,
) -> EnvConfig:
    """Build an EnvConfig for a given contract type and farmer params."""
    return EnvConfig(
        num_farmers=num_farmers,
        num_seasons=num_seasons,
        rejection_penalty=rejection_penalty,
        carbon_obs_std=carbon_obs_std,
        contract_type=contract_type,
        farmer_params=fp,
        mrv=mrv,
    )


def save_run_config(save_path: str, env_cfg: EnvConfig, train_cfg: TrainConfig | None = None):
    """Write a JSON file capturing the full config of this run."""
    cfg: dict = {"env": asdict(env_cfg)}
    if train_cfg is not None:
        cfg["train"] = asdict(train_cfg)
    with open(os.path.join(save_path, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)


def df_to_latex(df, caption: str, label: str, float_fmt: str = "%.3f",
                col_headers: list[str] | None = None,
                highlight_best: dict[int, str] | None = None,
                save_path: str | None = None) -> str:
    """Convert a DataFrame to a LaTeX booktabs table and optionally save to file.

    ``col_headers`` overrides the default column names in the header row.
    Index values are kept as-is (no title-casing) to preserve abbreviations.
    ``highlight_best`` maps column position (0-indexed) to ``'max'`` or
    ``'min'``.  The best value is **bold**, the second-best is
    \\underline{underlined}.
    """
    n_idx = len(df.index.names) if isinstance(df.index, pd.MultiIndex) else 1
    col_spec = "l" * n_idx + "c" * len(df.columns)

    if col_headers is None:
        col_headers = [c.replace("_", " ").title() for c in df.columns]
    headers = " & ".join([r"\textbf{" + h + "}" for h in col_headers])

    idx_names = df.index.names if isinstance(df.index, pd.MultiIndex) else [df.index.name]
    idx_header = " & ".join(
        r"\textbf{" + (n or "").replace("_", " ").title() + "}" for n in idx_names
    )

    # Pre-compute best/second-best positions per column
    best_pos: dict[int, set[int]] = {}      # col -> set of row indices (best)
    second_pos: dict[int, set[int]] = {}    # col -> set of row indices (second)
    if highlight_best:
        for ci, direction in highlight_best.items():
            col_vals = df.iloc[:, ci]
            numeric = pd.to_numeric(col_vals, errors="coerce")
            if numeric.isna().all():
                continue
            if direction == "max":
                sorted_unique = numeric.dropna().sort_values(ascending=False).unique()
            else:
                sorted_unique = numeric.dropna().sort_values(ascending=True).unique()
            if len(sorted_unique) >= 1:
                best_pos[ci] = set(numeric[numeric == sorted_unique[0]].index)
            if len(sorted_unique) >= 2:
                second_pos[ci] = set(numeric[numeric == sorted_unique[1]].index)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        idx_header + " & " + headers + r" \\",
        r"\midrule",
    ]
    for ri, (idx, row) in enumerate(df.iterrows()):
        cell_strs = []
        for ci, v in enumerate(row):
            if isinstance(v, float):
                s = float_fmt % v
            else:
                s = str(v)
            real_idx = df.index[ri]
            if ci in best_pos and real_idx in best_pos[ci]:
                s = r"\textbf{" + s + "}"
            elif ci in second_pos and real_idx in second_pos[ci]:
                s = r"\underline{" + s + "}"
            cell_strs.append(s)
        vals = " & ".join(cell_strs)
        if isinstance(idx, tuple):
            idx_str = " & ".join(str(i) for i in idx)
        else:
            idx_str = str(idx)
        lines.append(f"{idx_str} & {vals} " + r"\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    tex = "\n".join(lines)
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            f.write(tex + "\n")
    return tex


def print_summary(rl_results: dict, fb_results: dict):
    """Print a formatted summary table of all results."""
    print(f"\n{'='*70}")
    print("  RESULTS SUMMARY")
    print(f"{'='*70}")

    print(f"\n{'First-best baselines':^70}")
    print(f"  {'Ablation':<20s} {'Mean welfare':>15s}")
    print(f"  {'-'*20} {'-'*15}")
    for name, welfare in fb_results.items():
        ablation = name.replace("first_best_", "")
        print(f"  {ablation:<20s} {welfare:>15.4f}")

    print(f"\n{'RL results (multi-seed eval)':^70}")
    print(f"  {'Experiment':<35s} {'Mean reward':>15s}")
    print(f"  {'-'*35} {'-'*15}")
    for name, reward in rl_results.items():
        print(f"  {name:<35s} {reward:>15.4f}")

    print(f"\n{'='*70}")
