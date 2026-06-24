"""
Train a RESIDUAL PPO policy on top of the scripted IK prior.

The environment internally computes:

    final_joint_target = IK_prior(q)  +  clamp(policy_action) * RESIDUAL_CLAMP

so the policy can only nudge the arm slightly -- random PPO actions can never
fly the robot or drive it through the table (the hard table guard rejects any
penetrating state regardless).  We start from a controller that already works
and let PPO refine it.

Training runs several PyBullet sims in parallel (SubprocVecEnv) because each
step is physics-heavy.  Each env lives in its own process with its own PyBullet
connection -- do NOT use DummyVecEnv here, the envs would share one connection.

  python train_ppo.py --timesteps 60000 --n-envs 6
  python run_demo.py --policy ppo_axol.zip
"""
import argparse

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from axol_env import AxolPickPlaceEnv


def make_env(rank: int, max_steps: int = 220):
    def _init():
        env = AxolPickPlaceEnv(render_mode="direct", use_residual=True,
                               max_steps=max_steps, log_every=0, seed=rank)
        return Monitor(env)
    return _init


class BestCheckpointCallback(BaseCallback):
    """Print rolling success AND keep the BEST policy by periodic evaluation.

    PPO on a near-perfect residual task can drift/collapse late in training, so
    we never trust the final weights -- we snapshot whenever eval improves and
    restore that snapshot at the end.
    """
    def __init__(self, out_path, eval_every=8000, window=100):
        super().__init__()
        self.out_path = out_path
        self.eval_every = eval_every
        self.window = window
        self.results = []
        self._last_report = 0
        self._last_eval = 0
        self.best_score = -1.0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.results.append(int(info.get("is_success", 0)))
        if (len(self.results) >= 20
                and self.num_timesteps - self._last_report >= 4000):
            self._last_report = self.num_timesteps
            recent = self.results[-self.window:]
            print(f"[t={self.num_timesteps:7d}] rolling success "
                  f"{np.mean(recent)*100:.0f}% over last {len(recent)} eps", flush=True)
        if self.num_timesteps - self._last_eval >= self.eval_every:
            self._last_eval = self.num_timesteps
            score = evaluate(self.model, n=20)
            tag = ""
            if score >= self.best_score:
                self.best_score = score
                self.model.save(self.out_path)
                tag = "  <- saved best"
            print(f"[t={self.num_timesteps:7d}] EVAL success {score*100:.0f}%"
                  f" (best {self.best_score*100:.0f}%){tag}", flush=True)
        return True


def evaluate(model, n=20):
    env = AxolPickPlaceEnv(render_mode="direct", use_residual=True, max_steps=350, log_every=0)
    succ = 0
    for s in range(n):
        obs, info = env.reset(seed=10_000 + s)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            done = term or trunc
        succ += int(info["success"])
    env.close()
    return succ / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=60_000)
    ap.add_argument("--n-envs", type=int, default=6)
    ap.add_argument("--out", default="ppo_axol.zip")
    args = ap.parse_args()

    venv = SubprocVecEnv([make_env(i) for i in range(args.n_envs)])
    model = PPO(
        "MlpPolicy", venv,
        n_steps=512, batch_size=256, gae_lambda=0.95, gamma=0.99,
        learning_rate=1.5e-4, ent_coef=0.0, clip_range=0.2, n_epochs=8,
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=1,
    )
    base = evaluate(model)
    print(f"Baseline (untrained residual ~ scripted prior) success: {base*100:.0f}%",
          flush=True)
    cb = BestCheckpointCallback(args.out)
    cb.best_score = base
    model.save(args.out)                       # seed the checkpoint with baseline
    model.learn(total_timesteps=args.timesteps, callback=cb)
    venv.close()
    # Load the BEST checkpoint (not the possibly-collapsed final weights).
    best = PPO.load(args.out)
    print(f"\nBest checkpoint saved -> {args.out}", flush=True)
    print(f"Best residual policy success: {evaluate(best)*100:.0f}%", flush=True)


if __name__ == "__main__":
    main()
