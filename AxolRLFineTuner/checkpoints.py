"""Checkpoint helpers for Axol RL policies."""

from pathlib import Path

from stable_baselines3 import PPO


def resolve_path(repo_root, path):
    """Resolve a repo-relative path while accepting absolute paths."""

    path = Path(path)
    if path.is_absolute():
        return path
    return Path(repo_root) / path


def load_ppo_policy(path, *, repo_root="."):
    """Load a Stable-Baselines3 PPO checkpoint."""

    return PPO.load(resolve_path(repo_root, path))


def save_ppo_policy(model, path, *, repo_root="."):
    """Save a PPO checkpoint, creating the parent directory when needed."""

    out = resolve_path(repo_root, path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    return out


def assert_runtime_files(config):
    """Check that the v2 runtime files exist before running a demo."""

    required = [
        config.policy_path,
        config.obs_stats_path,
        config.env_module,
        config.assets_dir,
    ]
    missing = [p for p in required if not config.resolve(p).exists()]
    if missing:
        joined = ", ".join(missing)
        raise FileNotFoundError(f"Missing Axol RL runtime file(s): {joined}")
    return True
