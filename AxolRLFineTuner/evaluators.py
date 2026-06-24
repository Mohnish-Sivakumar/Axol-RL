"""Evaluation helpers for trained Axol policies."""

from dataclasses import dataclass

from .env_wrappers import make_single_arm_env


@dataclass
class EvaluationResult:
    episodes: int
    successes: int
    seeds: list[int]

    @property
    def success_rate(self):
        return self.successes / max(1, self.episodes)


def evaluate_policy(
    model,
    *,
    seeds,
    task="pick_and_place",
    obs_stats_path="obs_stats_points.npz",
    cube_region="demo_wide",
    bin_region="demo_wide",
    max_steps=320,
):
    """Evaluate a policy deterministically on fixed seeds."""

    env = make_single_arm_env(
        render_mode="direct",
        task=task,
        max_steps=max_steps,
        cube_region=cube_region,
        bin_region=bin_region,
        obs_stats_path=obs_stats_path,
        use_residual=False,
    )
    successes = 0
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            done = False
            info = {}
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _reward, term, trunc, info = env.step(action)
                done = term or trunc
            successes += int(info.get("success", False))
    finally:
        env.close()
    return EvaluationResult(episodes=len(seeds), successes=successes, seeds=list(seeds))
