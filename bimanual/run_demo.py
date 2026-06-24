"""
Watch Axol choose one arm, pick up the red cube, and place it in the green bin
(PyBullet GUI), with smooth, slow, controlled motion.

  python run_demo.py --bimanual            # Wave 3 simultaneous scripted controller
  python run_demo.py --policy ppo_axol.zip # IK/suction prior + trained PPO residual
  python run_demo.py --episodes 5 --slow 0.12

The unused arm stays frozen, the table is a hard obstacle, the wrist never
phases through it, and the cube is gently placed.  Watch the terminal for the
per-reset / per-step debug logs.
"""
import argparse
import time

import numpy as np

from axol_env import AxolPickPlaceEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None,
                    help="path to a trained SB3 PPO .zip (adds a small residual)")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--bimanual", action="store_true",
                    help="run Wave 3: red/right and blue/left simultaneous pick-place")
    ap.add_argument("--slow", type=float, default=0.10,
                    help="seconds to pause per env step (bigger = slower/clearer)")
    args = ap.parse_args()

    use_residual = args.policy is not None
    max_steps = max(args.max_steps, 500) if args.bimanual else args.max_steps
    env = AxolPickPlaceEnv(render_mode="human", use_residual=use_residual,
                           max_steps=max_steps, log_every=15, bimanual=args.bimanual)

    policy = None
    if args.policy:
        from stable_baselines3 import PPO
        policy = PPO.load(args.policy)
        print(f"Loaded PPO residual policy from {args.policy}")
    else:
        mode = "bimanual" if args.bimanual else "single-arm"
        print(f"Running the scripted {mode} suction pick-and-place controller (no policy).")

    n_act = env.action_space.shape[0]
    successes = 0
    for ep in range(args.episodes):
        obs, info = env.reset()
        done = False
        ep_reward = 0.0
        while not done:
            if policy is not None:
                if args.bimanual:
                    right_obs = np.concatenate([env._get_arm_obs("right"), [1.0, 0.0]]).astype(np.float32)
                    left_obs = np.concatenate([env._get_arm_obs("left"), [0.0, 1.0]]).astype(np.float32)
                    right_action, _ = policy.predict(right_obs, deterministic=True)
                    left_action, _ = policy.predict(left_obs, deterministic=True)
                    action = np.concatenate([right_action, left_action]).astype(np.float32)
                else:
                    action, _ = policy.predict(obs, deterministic=True)
            else:
                action = np.zeros(n_act, dtype=np.float32)
            obs, reward, term, trunc, info = env.step(action)
            ep_reward += reward
            time.sleep(args.slow)
            done = term or trunc
        successes += int(info["success"])
        if args.bimanual:
            print(f"--- episode {ep+1}/{args.episodes}: both placed={info['success']} "
                  f"reward={ep_reward:.1f} red={info['red_cube_to_bin']:.3f} "
                  f"blue={info['blue_cube_to_bin']:.3f} ---")
        else:
            print(f"--- episode {ep+1}/{args.episodes}: arm={info['active_arm']} "
                  f"placed={info['success']} "
                  f"reward={ep_reward:.1f} final cube->bin={info['cube_to_bin']:.3f} ---")

    print(f"\n{successes}/{args.episodes} episodes placed the cube in the bin.")
    print("Close the PyBullet window to exit.")
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    env.close()


if __name__ == "__main__":
    main()
