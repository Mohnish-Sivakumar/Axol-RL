"""GUI: before/after comparison for PPO-only RL adaptation."""
import time

from stable_baselines3 import PPO

from axol_env import AxolPickPlaceEnv


SLEEP = 1.0 / 30.0
SEEDS = [3001, 3004, 3005]


def run(title, policy_path):
    policy = PPO.load(policy_path)
    env = AxolPickPlaceEnv(render_mode="human", use_residual=False,
                           max_steps=320, log_every=0,
                           control_mode="policy", cube_region="demo_wide",
                           bin_region="demo_wide",
                           obs_stats_path="data/obs_stats_demo.npz")
    successes = 0
    print(f"\n>>> {title}\n", flush=True)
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
    print(f">>> {title} result: {successes}/{len(SEEDS)}\n", flush=True)
    env.close()


def main():
    run("BEFORE left-only imitation baseline", "policies/imitation_rl_demo.zip")
    run("AFTER PPO-only RL fine-tune", "policies/finetuned_rl_demo.zip")


if __name__ == "__main__":
    main()
