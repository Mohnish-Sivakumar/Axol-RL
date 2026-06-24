"""Scan the BEFORE (imitation) policy across continuous held-out locations and
relate success to DISTANCE FROM THE NEAREST DEMONSTRATED POINT.  If success
falls off with distance, that's the generalization gap RL must close.

  python scan_heldout.py [policy.zip]
"""
import sys
import numpy as np
from stable_baselines3 import PPO
from axol_env import AxolPickPlaceEnv, CUBE_DEMO_POINTS


def nearest_pt_dist(cx, cy):
    d = np.linalg.norm(CUBE_DEMO_POINTS - np.array([cx, cy]), axis=1)
    return float(d.min())


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "imitation_policy.zip"
    pol = PPO.load(path)
    env = AxolPickPlaceEnv(render_mode="direct", use_residual=False, max_steps=320,
                           log_every=0, control_mode="policy", cube_region="demo_wide",
                           bin_region="demo_wide", obs_stats_path="obs_stats_points.npz")
    rows = []
    for s in range(60):
        obs, _ = env.reset(seed=4000 + s)
        c = env._cube_pos()
        d = nearest_pt_dist(c[0], c[1])
        done = False
        info = {}
        while not done:
            a, _ = pol.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        rows.append((d, int(info["success"])))
    env.close()
    rows.sort()
    near = [s for d, s in rows if d < 0.04]
    mid = [s for d, s in rows if 0.04 <= d < 0.08]
    far = [s for d, s in rows if d >= 0.08]
    print(f"AFTER policy = {path}")
    print(f"near a demo point (d<0.04):  {sum(near)}/{len(near)}")
    print(f"medium gap (0.04-0.08):      {sum(mid)}/{len(mid)}")
    print(f"far from any demo (d>=0.08): {sum(far)}/{len(far)}")
    print(f"overall: {sum(s for _, s in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
