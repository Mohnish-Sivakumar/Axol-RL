"""Configuration objects for the Axol RL fine-tuning wrapper.

These defaults mirror the current v2 single-arm experiment in the repository.
They are intentionally small dataclasses so a future SDK integration can swap
paths, regions, reward names, and checkpoint names without editing trainer code.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class RuntimeConfig:
    """Files needed to run or evaluate a trained Axol policy."""

    repo_root: Path = Path(__file__).resolve().parents[1]
    policy_path: str = "finetuned_points.zip"
    obs_stats_path: str = "obs_stats_points.npz"
    env_module: str = "axol_env.py"
    assets_dir: str = "assets"
    demo_script: str = "after.py"
    max_steps: int = 320
    cube_region: str = "demo_wide"
    bin_region: str = "demo_wide"
    sleep_seconds: float = 1.0 / 30.0

    def resolve(self, path: str) -> Path:
        return self.repo_root / path


@dataclass
class FineTuneConfig:
    """Training defaults for the imitation -> PPO path."""

    task: str = "pick_and_place"
    demos_path: str = "demos.npz"
    bc_policy_path: str = "bc_policy.pt"
    obs_stats_path: str = "obs_stats_points.npz"
    output_policy_path: str = "finetuned_points.zip"
    timesteps: int = 150_000
    n_envs: int = 6
    train_region: str = "demo_wide"
    train_bin_region: str = "demo_wide"
    primary_eval_region: str = "demo_wide"
    secondary_eval_region: str = "left"
    gate_metric: str = "balanced"
    eval_every: int = 8_000
    learning_rate: float = 5e-5
    edge_envs: int = 2
    hard_envs: int = 2

    def to_cli_args(self) -> list[str]:
        """Return arguments for the existing `finetune_true.py` trainer."""

        return [
            "--task", self.task,
            "--timesteps", str(self.timesteps),
            "--n-envs", str(self.n_envs),
            "--learning-rate", str(self.learning_rate),
            "--eval-every", str(self.eval_every),
            "--train-region", self.train_region,
            "--train-bin-region", self.train_bin_region,
            "--primary-eval-region", self.primary_eval_region,
            "--secondary-eval-region", self.secondary_eval_region,
            "--gate-metric", self.gate_metric,
            "--obs-stats-path", self.obs_stats_path,
            "--bc-policy", self.bc_policy_path,
            "--out", self.output_policy_path,
            "--edge-envs", str(self.edge_envs),
            "--hard-envs", str(self.hard_envs),
        ]
