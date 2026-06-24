"""Headless check: the scripted suction controller must pick the cube and place
it in the bin with either arm while keeping the idle arm frozen."""
import numpy as np
from axol_env import AxolPickPlaceEnv

env = AxolPickPlaceEnv(render_mode="direct", use_residual=False, max_steps=300, log_every=0)

def run_case(label, options, n=8):
    successes = 0
    max_idle_drift = 0.0
    any_penetration = False
    grasped = 0
    arm_counts = {"right": 0, "left": 0}
    for s in range(n):
        obs, info = env.reset(seed=1_000 + s, options=options)
        arm_counts[info["active_arm"]] += 1
        g = False
        for step in range(env.max_steps):
            obs, reward, term, trunc, info = env.step(np.zeros(env.action_space.shape[0]))
            max_idle_drift = max(max_idle_drift, info["idle_arm_max_drift"])
            any_penetration = any_penetration or info["table_collision"]
            g = g or info["grasped"]
            if term or trunc:
                break
        successes += int(info["success"])
        grasped += int(g)
    return {
        "label": label,
        "successes": successes,
        "grasped": grasped,
        "n": n,
        "max_idle_drift": max_idle_drift,
        "any_penetration": any_penetration,
        "arm_counts": arm_counts,
    }

results = [
    run_case("auto selector", None, n=6),
    run_case("forced right", {"active_arm": "right"}, n=4),
    run_case("forced left", {"active_arm": "left"}, n=4),
]
env.close()

def run_bimanual(n=8):
    b_env = AxolPickPlaceEnv(render_mode="direct", use_residual=False,
                            max_steps=260, log_every=0, bimanual=True)
    successes = 0
    red_grasped = 0
    blue_grasped = 0
    any_table = False
    any_arm = False
    for s in range(n):
        obs, info = b_env.reset(seed=2_000 + s)
        rg = bg = False
        for step in range(b_env.max_steps):
            obs, reward, term, trunc, info = b_env.step(np.zeros(b_env.action_space.shape[0]))
            rg = rg or info["red_grasped"]
            bg = bg or info["blue_grasped"]
            any_table = any_table or info["table_collision"]
            any_arm = any_arm or info["arm_collision"]
            if term or trunc:
                break
        successes += int(info["success"])
        red_grasped += int(rg)
        blue_grasped += int(bg)
    b_env.close()
    return {
        "successes": successes,
        "red_grasped": red_grasped,
        "blue_grasped": blue_grasped,
        "n": n,
        "any_table": any_table,
        "any_arm": any_arm,
    }

bimanual = run_bimanual()

print("\n==== SUMMARY ====")
for r in results:
    print(f"{r['label']:14s}: placed {r['successes']}/{r['n']}  "
          f"grasped {r['grasped']}/{r['n']}  arms={r['arm_counts']}  "
          f"idle drift={r['max_idle_drift']:.6f}  penetration={r['any_penetration']}")
print(f"{'bimanual':14s}: placed {bimanual['successes']}/{bimanual['n']}  "
      f"red grasped {bimanual['red_grasped']}/{bimanual['n']}  "
      f"blue grasped {bimanual['blue_grasped']}/{bimanual['n']}  "
      f"table penetration={bimanual['any_table']}  arm collision={bimanual['any_arm']}")

for r in results:
    assert r["max_idle_drift"] < 1e-3, "IDLE ARM MOVED -> bug"
    assert not r["any_penetration"], "TABLE PENETRATION -> bug"
    assert r["successes"] >= int(0.8 * r["n"]), "pick-and-place success too low"
    assert r["grasped"] >= int(0.8 * r["n"]), "grasp rate too low"
assert bimanual["successes"] >= int(0.8 * bimanual["n"]), "bimanual success too low"
assert bimanual["red_grasped"] >= int(0.8 * bimanual["n"]), "red grasp rate too low"
assert bimanual["blue_grasped"] >= int(0.8 * bimanual["n"]), "blue grasp rate too low"
assert not bimanual["any_table"], "BIMANUAL TABLE PENETRATION -> bug"
assert not bimanual["any_arm"], "ARM-ARM COLLISION -> bug"
print("\nPASS: idle arm frozen, no table penetration, cube placed in bin with both arms.")
