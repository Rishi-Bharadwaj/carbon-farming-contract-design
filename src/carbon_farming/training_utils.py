"""Shared training and evaluation utilities for carbon farming RL experiments."""
import os
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium import spaces
from gymnasium.wrappers import FlattenObservation
from stable_baselines3.common.callbacks import BaseCallback
from tqdm import tqdm

from carbon_farming.carbon_environment_gym import CarbonFarmingEnv, _PRACTICE_LIST, _NUM_PRACTICES
from carbon_farming.config import EnvConfig, PRACTICES
from carbon_farming.utils import set_env_logging


class FlattenActionWrapper(gym.ActionWrapper):
    """Flattens the flat Dict action space to a Box for SB3 compatibility."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        assert isinstance(env.action_space, spaces.Dict)
        self._action_keys = list(env.action_space.spaces.keys())
        box_spaces = [s for s in env.action_space.spaces.values() if isinstance(s, spaces.Box)]
        lows  = np.concatenate([s.low.flatten()  for s in box_spaces])
        highs = np.concatenate([s.high.flatten() for s in box_spaces])
        self.action_space = spaces.Box(low=lows, high=highs, dtype=np.float32)

    def action(self, action: np.ndarray) -> dict:
        return {k: np.array([action[i]], dtype=np.float32) for i, k in enumerate(self._action_keys)}


class TqdmCallback(BaseCallback):
    def __init__(self, total_timesteps: int, desc: str = "Training") -> None:
        super().__init__()
        self.pbar = tqdm(total=total_timesteps, unit="step", desc=desc)

    def _on_step(self) -> bool:
        self.pbar.update(self.num_timesteps - self.pbar.n)
        return True

    def _on_training_end(self) -> None:
        self.pbar.close()


class RewardLoggerCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards: list[float] = []

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode" in info:
                self.episode_rewards.append(info["episode"]["r"])
        return True


class BestModelCallback(BaseCallback):
    """Evaluate every ``eval_freq`` steps over multiple seeds and save the best model."""

    def __init__(self, config: EnvConfig, save_path: str,
                 seed: int, eval_freq: int = 500) -> None:
        super().__init__()
        self.config = config
        self.save_path = save_path
        self.seed = seed
        self.eval_freq = eval_freq
        self.best_reward = -float("inf")
        self._last_eval_step = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval_step < self.eval_freq:
            return True
        self._last_eval_step = self.num_timesteps

        env = make_eval_env(seed=self.seed, config=self.config)
        obs, _ = env.reset(seed=self.seed)
        total = 0.0
        for _ in range(self.config.num_seasons):
            action, _ = self.model.predict(obs.reshape(1, -1), deterministic=True)
            obs, reward, done, _, _ = env.step(action.flatten())
            total += float(reward)
            if done:
                break
        env.close()

        if total > self.best_reward:
            self.best_reward = total
            self.model.save(os.path.join(self.save_path, "best_model"))
            print(f"  [BestModel] New best: {total:.4f} (step {self.num_timesteps})")

        return True


def make_eval_env(seed=None, config: EnvConfig = EnvConfig()) -> gym.Env:
    """Fixed farmer env for deterministic evaluation."""
    env = CarbonFarmingEnv(seed, config=config)
    env = FlattenObservation(env)
    env = FlattenActionWrapper(env)
    return env


def evaluate(model, seed: int = 2018, config: EnvConfig = EnvConfig(), verbose: bool = True,
             noise_seed: int | None = None) -> tuple[float, float]:
    """Run model deterministically on a single seed. Returns (total_reward, mean_adoption_rate).

    ``seed`` fixes the farmer population (drawn once at env construction).
    ``noise_seed``, if given, seeds the reset/noise RNG independently of the
    population — use this to evaluate the same population against a fresh
    ``carbon_obs_std`` noise draw instead of reusing ``seed`` for both.
    """
    set_env_logging(True)
    env = make_eval_env(seed, config=config)
    obs, _ = env.reset(seed=noise_seed if noise_seed is not None else seed)

    total_reward = 0.0
    adoption_rates: list[float] = []
    for step in range(config.num_seasons):
        action, _ = model.predict(obs.reshape(1, -1), deterministic=True)
        obs, reward, done, _, info = env.step(action.flatten())
        total_reward += float(reward)
        adoption_rates.append(info['adoption_rate'])
        if verbose:
            print(f"  Season {step + 1:2d} | reward={reward:8.4f} | adoption={info['adoption_rate']:.0%} | carbon={info['total_carbon']:.2f}")
        if done:
            break
    env.close()

    mean_adoption = float(np.mean(adoption_rates)) if adoption_rates else 0.0
    set_env_logging(False)
    if verbose:
        print(f"\nTotal reward: {total_reward:.4f}  (seed={seed})")
    return total_reward, mean_adoption


def plot_reward_curve(rewards: list[float], title: str, save_path: str) -> None:
    """Plot episode rewards with a moving average and save to file."""
    if not rewards:
        return
    fig, ax = plt.subplots()
    ax.plot(rewards, alpha=0.4, label="episode reward")
    window = min(20, len(rewards))
    if len(rewards) >= window:
        smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
        ax.plot(range(window - 1, len(rewards)), smoothed, label=f"{window}-ep moving avg")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
