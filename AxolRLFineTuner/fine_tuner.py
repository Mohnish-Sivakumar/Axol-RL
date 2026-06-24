"""Reusable Axol RL fine-tuning facade.

This class wraps the current v2 experiment scripts instead of replacing them.
It is meant to be the first clean interface for turning the prototype into an
SDK-style module.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from .checkpoints import assert_runtime_files, load_ppo_policy
from .config import FineTuneConfig, RuntimeConfig
from .evaluators import evaluate_policy


class AxolRLFineTuner:
    """High-level API for the Axol imitation -> PPO workflow."""

    def __init__(
        self,
        runtime: RuntimeConfig | None = None,
        train_config: FineTuneConfig | None = None,
    ):
        self.runtime = runtime or RuntimeConfig()
        self.train_config = train_config or FineTuneConfig()
        self.repo_root = Path(self.runtime.repo_root)

    def load_policy(self, policy_path: str | None = None):
        """Load a PPO policy checkpoint."""

        return load_ppo_policy(
            policy_path or self.runtime.policy_path,
            repo_root=self.repo_root,
        )

    def evaluate(
        self,
        *,
        policy_path: str | None = None,
        seeds=(4024, 4066, 4044, 4043, 4007),
    ):
        """Evaluate a policy on the same held-out seeds used by the v2 demo."""

        model = self.load_policy(policy_path)
        return evaluate_policy(
            model,
            seeds=seeds,
            obs_stats_path=str(self.runtime.resolve(self.runtime.obs_stats_path)),
            cube_region=self.runtime.cube_region,
            bin_region=self.runtime.bin_region,
            max_steps=self.runtime.max_steps,
        )

    def run_gui_demo(self):
        """Run the current v2 GUI demo script (`after.py`)."""

        assert_runtime_files(self.runtime)
        cmd = [sys.executable, self.runtime.demo_script]
        return subprocess.run(cmd, cwd=self.repo_root, check=True)

    def fine_tune(self, extra_args: list[str] | None = None):
        """Run the existing v2 PPO fine-tuning script with structured defaults.

        `extra_args` can override or extend the generated CLI arguments. This
        keeps the current trainer behavior intact while giving callers a stable
        object-oriented entry point.
        """

        cmd = [
            sys.executable,
            "finetune_true.py",
            *self.train_config.to_cli_args(),
        ]
        if extra_args:
            cmd.extend(extra_args)
        return subprocess.run(cmd, cwd=self.repo_root, check=True)
