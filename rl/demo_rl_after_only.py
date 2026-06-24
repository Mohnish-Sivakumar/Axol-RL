"""GUI: RL-only adapted policy, randomized cube + randomized bin."""
import time

import pybullet as p
from stable_baselines3 import PPO

from axol_env import AxolPickPlaceEnv


SLEEP = 1.0 / 30.0
# Seeds where the left-only RL baseline failed and PPO-only checkpoint succeeds.
SEEDS = [3001, 3004, 3005]


def main():
    policy = PPO.load("policies/finetuned_rl_demo.zip")
    env = AxolPickPlaceEnv(render_mode="human", use_residual=False,
                           max_steps=320, log_every=0,
                           control_mode="policy", cube_region="demo_wide",
                           bin_region="demo_wide",
                           obs_stats_path="data/obs_stats_demo.npz")
    successes = 0
    print("\n>>> AFTER PPO-only RL: randomized cube + randomized bin\n", flush=True)
    try:
        for ep, seed in enumerate(SEEDS):
            obs, _ = env.reset(seed=seed)
            done = False
            while not done:
                action, _ = policy.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(action)
                time.sleep(SLEEP)
                done = term or trunc
            successes += int(info["success"])
            print(f"  episode {ep + 1}/{len(SEEDS)} seed={seed}: placed={info['success']} "
                  f"(cube->bin={info['cube_to_bin']:.3f})", flush=True)
        print(f"\n>>> PPO-only RL result: {successes}/{len(SEEDS)}\n", flush=True)
    except p.error:
        # GUI window was closed mid-episode -> exit cleanly, no traceback.
        print("\n(window closed)\n", flush=True)
    env.close()


if __name__ == "__main__":
    main()
