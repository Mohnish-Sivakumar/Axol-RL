"""Compare motion quality of two policies on held-out seeds:
  - grasp reach: tip-to-cube distance at the moment suction first grabs
  - lift height: max cube height above table during carry
  - jitter: mean per-step action_delta while grasped
  - success rate
"""
import sys
import numpy as np
from stable_baselines3 import PPO
from axol_env import AxolPickPlaceEnv


def measure(path, seeds):
    pol = PPO.load(path)
    env = AxolPickPlaceEnv(render_mode="direct", use_residual=False, max_steps=320,
                           log_every=0, control_mode="policy", cube_region="demo_wide",
                           bin_region="demo_wide", obs_stats_path="obs_stats_points.npz")
    grasp_d, lift_h, jit, succ = [], [], [], 0
    for s in seeds:
        obs, _ = env.reset(seed=s)
        grabbed_at = None
        maxh = 0.0
        deltas = []
        done = False
        info = {}
        while not done:
            a, _ = pol.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            if info["grasped"]:
                if grabbed_at is None:
                    grabbed_at = info["tip_to_cube"]
                maxh = max(maxh, info["cube_height"])
                deltas.append(info["action_delta"])
            done = term or trunc
        succ += int(info["success"])
        if grabbed_at is not None:
            grasp_d.append(grabbed_at)
            lift_h.append(maxh)
            if deltas:
                jit.append(np.mean(deltas))
    env.close()
    n = len(seeds)
    print(f"{path}:")
    print(f"  success      {succ}/{n}")
    print(f"  grasp reach  {np.mean(grasp_d):.3f} m (tip-to-cube when it grabs; lower=reaches more)")
    print(f"  lift height  {np.mean(lift_h):.3f} m (max cube height above table; higher=clears bin)")
    print(f"  jitter       {np.mean(jit):.4f} (mean action_delta while carrying; lower=smoother)")


def main():
    seeds = list(range(4000, 4030))
    for p in (sys.argv[1:] or ["finetuned_points_v1.zip", "finetuned_points_v2.zip"]):
        measure(p, seeds)


if __name__ == "__main__":
    main()
