"""
TQC training on the carbon farming environment with 4-phase curriculum.

Phase 1: 1 season  + rejection penalty  (learn single-season contracts)
Phase 2: 3 seasons + small rejection penalty (learn multi-season dynamics)
Phase 3: 5 seasons + small rejection penalty (bridge to full horizon)
Phase 4: 5 seasons + no rejection penalty (full horizon)
"""
import os
from dataclasses import replace

import torch as th
from sb3_contrib import TQC
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from carbon_farming.config import EnvConfig, TrainConfig
from carbon_farming.training_utils import (
    TqdmCallback,
    RewardLoggerCallback,
    BestModelCallback,
    make_eval_env,
    plot_reward_curve,
)
from carbon_farming.utils import set_env_logging


def _build_tqc(vec_env, tc: TrainConfig):
    """Create a TQC model with gamma and net_arch from TrainConfig."""
    policy_kwargs = {}
    if tc.net_arch is not None:
        policy_kwargs["net_arch"] = list(tc.net_arch)

    return TQC(
        "MlpPolicy", vec_env, verbose=0, device=tc.device, seed=tc.seed,
        learning_rate=tc.learning_rate, batch_size=tc.batch_size,
        gradient_steps=tc.gradient_steps, buffer_size=tc.buffer_size,
        learning_starts=tc.learning_starts, ent_coef=tc.ent_coef,
        gamma=tc.gamma,
        policy_kwargs=policy_kwargs if policy_kwargs else None,
    )


def _make_phase_cfg(cfg: EnvConfig, num_seasons: int, rejection_penalty: float) -> EnvConfig:
    """Create a phase-specific EnvConfig by overriding seasons and rejection penalty.

    Uses ``replace`` so every other field (including ``mrv``) is carried over; an explicit
    field list would silently reset the rest to their defaults.
    """
    return replace(cfg, num_seasons=num_seasons, rejection_penalty=rejection_penalty)


def _run_phase(model, tc, phase_cfg, timesteps, desc, reward_logger, reset_num_timesteps,
               best_model_cb=None):
    """Train one curriculum phase: create env, train, close env, save checkpoint."""
    vec_env = make_vec_env(
        lambda: make_eval_env(seed=tc.seed, config=phase_cfg),
        n_envs=tc.n_envs,
        vec_env_cls=SubprocVecEnv,
    )

    if model is None:
        model = _build_tqc(vec_env, tc)
    else:
        model.set_env(vec_env)
        # Reset entropy coefficient so the agent re-explores in each new phase
        if hasattr(model, 'log_ent_coef'):
            model.log_ent_coef = th.log(th.ones(1, device=model.device)).requires_grad_(True)
            model.ent_coef_optimizer = th.optim.Adam([model.log_ent_coef], lr=model.lr_schedule(1))

    callbacks = [TqdmCallback(timesteps, desc=desc), reward_logger]
    if best_model_cb is not None:
        callbacks.append(best_model_cb)

    model.learn(
        total_timesteps=timesteps,
        reset_num_timesteps=reset_num_timesteps,
        callback=CallbackList(callbacks),
    )
    vec_env.close()
    return model


def run_training(
    cfg: EnvConfig,
    tc: TrainConfig,
    save_path: str,
    title: str = "TQC",
):
    """Train TQC with 4-phase curriculum and return (model, episode_rewards).

    Phase 1: 1 season  + rejection penalty
    Phase 2: 3 seasons + small rejection penalty
    Phase 3: 5 seasons + small rejection penalty (bridge)
    Phase 4: full episodes + no rejection penalty
    """
    set_env_logging(False)
    os.makedirs(save_path, exist_ok=True)

    reward_logger = RewardLoggerCallback()
    best_model_cb = BestModelCallback(config=cfg, save_path=save_path, seed=tc.seed)

    phases = [
        (tc.phase1_num_seasons, tc.phase1_rejection_penalty, tc.phase1_timesteps, "Phase 1 (1 season)"),
        (tc.phase2_num_seasons, tc.phase2_rejection_penalty, tc.phase2_timesteps, "Phase 2 (3 seasons)"),
        (tc.phase3_num_seasons, tc.phase3_rejection_penalty, tc.phase3_timesteps, "Phase 3 (5 seasons + penalty)"),
        (cfg.num_seasons,  0.0,                         tc.phase4_timesteps, "Phase 4 (full)"),
    ]

    model = None
    for i, (num_seasons, rp, timesteps, desc) in enumerate(phases):
        phase_cfg = _make_phase_cfg(cfg, num_seasons, rp)
        is_final = (i == len(phases) - 1)
        model = _run_phase(
            model, tc, phase_cfg, timesteps, desc, reward_logger,
            reset_num_timesteps=(i == 0),
            best_model_cb=best_model_cb if is_final else None,
        )

    model.save(os.path.join(save_path, "final_model"))
    plot_reward_curve(
        reward_logger.episode_rewards,
        title=title,
        save_path=os.path.join(save_path, "reward_curve.png"),
    )

    # Return best model if one was saved, otherwise final
    best_path = os.path.join(save_path, "best_model.zip")
    if os.path.exists(best_path):
        print(f"  Loading best model (reward={best_model_cb.best_reward:.4f})")
        best_model = TQC.load(best_path, device=tc.device)
        return best_model, reward_logger.episode_rewards

    return model, reward_logger.episode_rewards
