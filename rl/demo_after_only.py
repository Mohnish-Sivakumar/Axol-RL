"""GUI: adapted policy only, randomized cube + randomized bin."""
import time

from stable_baselines3 import PPO

from axol_env import AxolPickPlaceEnv


SLEEP = 1.0 / 30.0
SEEDS = [3000, 3002, 3003, 3004, 3005]


def main():
    policy = PPO.load("policies/finetuned_demo.zip")
    env = AxolPickPlaceEnv(render_mode="human", use_residual=False,
                           max_steps=320, log_every=0,
                           control_mode="policy", cube_region="demo_wide",
                           bin_region="demo_wide",
                           obs_stats_path="data/obs_stats_demo.npz")
    successes = 0
    print("\n>>> AFTER: adapted policy, randomized cube + randomized bin\n", flush=True)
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
    print(f"\n>>> AFTER result: {successes}/{len(SEEDS)}\n", flush=True)
    env.close()


if __name__ == "__main__":
    main()
