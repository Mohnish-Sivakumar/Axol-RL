"""
Step 1 of the imitation -> RL fine-tune pipeline.

Record the SCRIPTED EXPERT doing the pick-and-place at a SPARSE set of
demonstrated table points spanning BOTH sides (axol_env.CUBE_DEMO_POINTS /
BIN_DEMO_POINTS).  Each recorded sample is:
    (observation the policy will see)  ->  (joint targets the expert commanded)

These pairs are the demonstrations the imitation policy is trained to copy.
Because the demos only cover a HANDFUL of points, the cloned policy works near
them but fumbles at arbitrary locations in between/beyond -- which is exactly
the gap RL fine-tuning then generalizes over.  Crucially the points are on both
sides, so the warm-start is BALANCED (no lopsided catastrophic forgetting).

  python collect_demos.py            # writes demos.npz
"""
import numpy as np
from axol_env import AxolPickPlaceEnv

N_EPISODES = 320
MAX_STEPS = 220


def main():
    env = AxolPickPlaceEnv(render_mode="direct", use_residual=False,
                           max_steps=MAX_STEPS, log_every=0,
                           control_mode="reactive", cube_region="demo_points",
                           bin_region="demo_points")
    obs_list, act_list = [], []
    successes = 0
    for ep in range(N_EPISODES):
        obs, _ = env.reset(seed=ep)
        for _ in range(MAX_STEPS):
            nobs, r, term, trunc, info = env.step(np.zeros(7))
            # (state the policy sees)  ->  (normalized joint target the expert chose)
            obs_list.append(obs.astype(np.float32))
            act_list.append(env._normalize_q(env._last_candidate_q).astype(np.float32))
            obs = nobs
            if term or trunc:
                break
        successes += int(info["success"])
        if (ep + 1) % 40 == 0:
            print(f"  collected {ep+1}/{N_EPISODES} episodes, "
                  f"{len(obs_list)} samples, expert success so far {successes}/{ep+1}",
                  flush=True)
    env.close()

    obs_arr = np.stack(obs_list)
    act_arr = np.stack(act_list)
    np.savez("demos.npz", obs=obs_arr, act=act_arr)
    print(f"\nSaved demos.npz: {obs_arr.shape[0]} samples, "
          f"obs dim {obs_arr.shape[1]}, act dim {act_arr.shape[1]}")
    print(f"Expert success at demo points: {successes}/{N_EPISODES}")


if __name__ == "__main__":
    main()
