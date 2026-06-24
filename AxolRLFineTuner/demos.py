"""Small CLI for the AxolRLFineTuner wrapper.

Examples:

    python -m AxolRLFineTuner.demos evaluate
    python -m AxolRLFineTuner.demos gui
    python -m AxolRLFineTuner.demos train --timesteps 20000
"""

import argparse

from .config import FineTuneConfig
from .fine_tuner import AxolRLFineTuner


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("evaluate", help="Evaluate the current v2 checkpoint.")
    sub.add_parser("gui", help="Run the current v2 GUI demo.")

    train = sub.add_parser("train", help="Run PPO fine-tuning through the wrapper.")
    train.add_argument("--timesteps", type=int, default=150_000)
    train.add_argument("--n-envs", type=int, default=6)
    train.add_argument("--out", default="finetuned_points.zip")

    args = parser.parse_args()

    if args.command == "train":
        cfg = FineTuneConfig(
            timesteps=args.timesteps,
            n_envs=args.n_envs,
            output_policy_path=args.out,
        )
        tuner = AxolRLFineTuner(train_config=cfg)
        tuner.fine_tune()
        return

    tuner = AxolRLFineTuner()
    if args.command == "evaluate":
        result = tuner.evaluate()
        print(
            f"{result.successes}/{result.episodes} successes "
            f"({result.success_rate:.0%}) on seeds {result.seeds}"
        )
    elif args.command == "gui":
        tuner.run_gui_demo()


if __name__ == "__main__":
    main()
