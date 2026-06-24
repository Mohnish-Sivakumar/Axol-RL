"""Environment construction helpers for Axol RL experiments."""

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from axol_env import AxolPickPlaceEnv
from rewards import REWARDS


def make_single_arm_env(
    *,
    render_mode="direct",
    task="pick_and_place",
    seed=None,
    max_steps=320,
    cube_region="demo_wide",
    bin_region="demo_wide",
    obs_stats_path="obs_stats_points.npz",
    use_residual=True,
    log_every=0,
):
    """Create the v2 single-arm pick-and-place environment."""

    env = AxolPickPlaceEnv(
        render_mode=render_mode,
        use_residual=use_residual,
        max_steps=max_steps,
        log_every=log_every,
        seed=seed,
        control_mode="policy",
        cube_region=cube_region,
        bin_region=bin_region,
        obs_stats_path=obs_stats_path,
    )
    env.reward_fn = REWARDS[task]
    return env


def make_monitored_env(rank, **kwargs):
    """Factory for Stable-Baselines3 vectorized training."""

    def _init():
        env = make_single_arm_env(seed=rank, **kwargs)
        return Monitor(env)

    return _init


def make_vec_env(n_envs=6, **kwargs):
    """Create parallel PyBullet environments for PPO training."""

    return SubprocVecEnv([make_monitored_env(i, **kwargs) for i in range(n_envs)])
