"""
AFTER: the SAME imitation policy after RL FINE-TUNING, on the SAME held-out
locations as before.py.  Imitation only saw a handful of demo points; RL
fine-tuning on the full table taught it to GENERALIZE to arbitrary locations.
Watch it pick and place at spots it was never demonstrated.

  python after.py
"""
import time

import pybullet as p
from stable_baselines3 import PPO

from axol_env import AxolPickPlaceEnv

# Same held-out locations as before.py.
SEEDS = [4024, 4066, 4044, 4043, 4007]
SLEEP = 1.0 / 30.0


def main():
    policy = PPO.load("finetuned_points.zip")
    env = AxolPickPlaceEnv(render_mode="human", use_residual=False, max_steps=320,
                           log_every=0, control_mode="policy", cube_region="demo_wide",
                           bin_region="demo_wide", obs_stats_path="obs_stats_points.npz")
    successes = 0
    print("\n>>> AFTER: imitation + RL fine-tune, on the SAME held-out locations\n",
          flush=True)
    try:
        for i, seed in enumerate(SEEDS):
            obs, _ = env.reset(seed=seed)
            cube = env._cube_pos()
            done = False
            info = {}
            while not done:
                a, _ = policy.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(a)
                time.sleep(SLEEP)
                done = term or trunc
            successes += int(info["success"])
            print(f"  {i+1}/{len(SEEDS)} seed={seed} cube_x={cube[0]:+.3f}: "
                  f"placed={info['success']}", flush=True)
        print(f"\n>>> AFTER result: {successes}/{len(SEEDS)} placed on held-out spots.\n",
              flush=True)
    except p.error:
        print("\n(window closed)\n", flush=True)
    env.close()


if __name__ == "__main__":
    main()
