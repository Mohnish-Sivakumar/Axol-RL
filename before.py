"""
BEFORE: the IMITATION policy alone, on HELD-OUT table locations it was never
shown.  Imitation only saw the expert at a handful of demo points
(axol_env.CUBE_DEMO_POINTS); these seeds are cube/bin positions in the gaps and
edges between/beyond them.  Watch it fumble -- misses the grab, drops the cube,
or never reaches the bin.

  python before.py

Run after.py with the SAME seeds to see the RL-fine-tuned policy succeed.
"""
import time

import pybullet as p
from stable_baselines3 import PPO

from axol_env import AxolPickPlaceEnv

# Held-out locations (NOT in the imitation demo set), spanning the whole table
# from far-left to far-right.  before FAILS these; after succeeds.
SEEDS = [4024, 4066, 4044, 4043, 4007]
SLEEP = 1.0 / 30.0


def main():
    policy = PPO.load("imitation_policy.zip")
    env = AxolPickPlaceEnv(render_mode="human", use_residual=False, max_steps=320,
                           log_every=0, control_mode="policy", cube_region="demo_wide",
                           bin_region="demo_wide", obs_stats_path="obs_stats_points.npz")
    successes = 0
    print("\n>>> BEFORE: imitation policy ONLY, on HELD-OUT locations (never demonstrated)\n",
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
        print(f"\n>>> BEFORE result: {successes}/{len(SEEDS)} placed on held-out spots.\n",
              flush=True)
    except p.error:
        print("\n(window closed)\n", flush=True)
    env.close()


if __name__ == "__main__":
    main()
