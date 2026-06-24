"""
TRUE RL fine-tuning (option A): one policy network, no residual / no tug-of-war.

1. Warm-start an SB3 PPO policy by BEHAVIOR CLONING on the demos -> it starts as
   the imitation policy (good on the left, fails on the right).  Saved as
   imitation_policy.zip == the "before".
2. Continue training THAT SAME network with PPO on the full table -> it learns
   the right side too.  Best checkpoint saved as finetuned.zip == the "after".

Because it's a single coherent policy (not a frozen base + fighting correction),
the motion is smooth and it genuinely adapts.

  python finetune_true.py --timesteps 150000 --n-envs 6
"""
import argparse
import os

import numpy as np
import torch
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.utils import explained_variance
from stable_baselines3.common.vec_env import SubprocVecEnv

from axol_env import AxolPickPlaceEnv
from bc_model import load_bc
from rewards import REWARDS


class PPOBCAnchor(PPO):
    """PPO with an integrated behavior-cloning ANCHOR loss (anti-forgetting).

    On every minibatch update we add bc_coef * MSE(actor_mean(demo_obs),
    demo_act) to the PPO loss, using the SAME optimizer.  Because the anchor only
    constrains the actor on the ORIGINAL (left-side) demo observations, RL is
    free to learn the right side while the left-side skill is held in place.
    Sharing one optimizer avoids the overshoot/instability of a competing
    optimizer."""

    def set_bc_anchor(self, obs_n, act, coef=1.0, batch=256):
        self._bc_obs = th.as_tensor(obs_n.astype(np.float32), device=self.device)
        self._bc_act = th.as_tensor(act.astype(np.float32), device=self.device)
        self._bc_coef = coef
        self._bc_batch = batch

    def _actor_mean(self, obs):
        feats = self.policy.extract_features(obs)
        if self.policy.share_features_extractor:
            latent_pi, _ = self.policy.mlp_extractor(feats)
        else:
            latent_pi = self.policy.mlp_extractor.forward_actor(feats)
        return self.policy.action_net(latent_pi)

    def _bc_anchor_loss(self):
        if getattr(self, "_bc_obs", None) is None:
            return th.zeros((), device=self.device)
        n = self._bc_obs.shape[0]
        idx = th.randint(0, n, (self._bc_batch,), device=self.device)
        mean_act = self._actor_mean(self._bc_obs[idx])
        return ((mean_act - self._bc_act[idx]) ** 2).mean()

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        entropy_losses = []
        pg_losses, value_losses, bc_losses = [], [], []
        clip_fractions = []
        continue_training = True

        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()
                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations, actions)
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)
                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf)
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())
                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                bc_loss = self._bc_anchor_loss()       # <-- anti-forgetting anchor
                bc_losses.append(bc_loss.item())

                loss = (policy_loss + self.ent_coef * entropy_loss
                        + self.vf_coef * value_loss + self._bc_coef * bc_loss)

                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)
                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(),
                                            self.rollout_buffer.returns.flatten())
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/bc_anchor_loss", np.mean(bc_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/explained_variance", explained_var)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")


# Default coefficient placeholder (overwritten via set_bc_anchor).
PPOBCAnchor._bc_obs = None
PPOBCAnchor._bc_coef = 0.0


class TanhMeanActorCriticPolicy(ActorCriticPolicy):
    """SB3 actor-critic whose deterministic action head matches BCPolicy.

    The Gaussian mean is bounded with Tanh, so deterministic rollout uses the
    same [-1, 1] action convention as the standalone imitation clone.
    """

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = nn.Sequential(self.action_net, nn.Tanh())


def make_env(rank, task, region="full", bin_region="fixed", max_steps=320,
             obs_stats_path="obs_stats.npz"):
    def _init():
        env = AxolPickPlaceEnv(render_mode="direct", use_residual=True,
                               max_steps=max_steps, log_every=0, seed=rank,
                               control_mode="policy", cube_region=region,
                               bin_region=bin_region,
                               obs_stats_path=obs_stats_path)
        env.reward_fn = REWARDS[task]
        return Monitor(env)
    return _init


def policy_mean(model, obs):
    feats = model.policy.extract_features(obs)
    if model.policy.share_features_extractor:
        latent_pi, _ = model.policy.mlp_extractor(feats)
    else:
        latent_pi = model.policy.mlp_extractor.forward_actor(feats)
    return model.policy.action_net(latent_pi)


def copy_bc_actor(model, bc):
    """Copy the known-good standalone BC actor into the PPO actor."""
    model.policy.mlp_extractor.policy_net[0].load_state_dict(bc.policy.net[0].state_dict())
    model.policy.mlp_extractor.policy_net[2].load_state_dict(bc.policy.net[2].state_dict())
    model.policy.action_net[0].load_state_dict(bc.policy.net[4].state_dict())


def reset_actor(model):
    """Reinitialize only the actor path before a wide-distribution refresh."""
    model.policy.mlp_extractor.policy_net.apply(model.policy.init_weights)
    model.policy.action_net.apply(model.policy.init_weights)


def bc_warmstart(model, obs, act, epochs=120, batch=256, lr=1e-3):
    """Supervised pretraining of the PPO policy to output the demo actions."""
    dev = model.device
    obs = torch.as_tensor(obs, dtype=torch.float32, device=dev)
    act = torch.as_tensor(act, dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(model.policy.parameters(), lr=lr)
    n = obs.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            mean_act = policy_mean(model, obs[b])
            loss = ((mean_act - act[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        if (ep + 1) % 10 == 0:
            print(f"  BC warm-start epoch {ep+1}: MSE {tot/n:.5f}", flush=True)


def evaluate(model, task, n=24, region="right", bin_region="fixed",
             obs_stats_path="obs_stats.npz"):
    env = AxolPickPlaceEnv(render_mode="direct", use_residual=True, max_steps=320,
                           log_every=0, control_mode="policy", cube_region=region,
                           bin_region=bin_region,
                           obs_stats_path=obs_stats_path)
    env.reward_fn = REWARDS[task]
    succ = 0
    for s in range(n):
        obs, _ = env.reset(seed=7000 + s)
        done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        succ += int(info["success"])
    env.close()
    return succ / n


def collect_expert_samples(region, episodes=40, max_steps=220, carry_weight=1,
                           bin_region="fixed"):
    env = AxolPickPlaceEnv(render_mode="direct", use_residual=False,
                           max_steps=max_steps, log_every=0,
                           control_mode="reactive", cube_region=region,
                           bin_region=bin_region)
    obs_list, act_list = [], []
    successes = 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=9000 + ep)
        for _ in range(max_steps):
            nobs, r, term, trunc, info = env.step(np.zeros(7))
            repeats = carry_weight if info.get("grasped", False) else 1
            for _ in range(repeats):
                obs_list.append(obs.astype(np.float32))
                act_list.append(env._normalize_q(env._last_candidate_q).astype(np.float32))
            obs = nobs
            if term or trunc:
                break
        successes += int(info["success"])
    env.close()
    print(f"Collected {len(obs_list)} {region} expert samples "
          f"({successes}/{episodes} successful episodes).", flush=True)
    return np.stack(obs_list), np.stack(act_list)


def collect_self_anchor(model, region, bin_region, obs_stats_path,
                        episodes=60, max_steps=240):
    """Self-distillation dataset: the LOADED policy's OWN (normalized obs ->
    deterministic action) pairs on a region it already handles well (the left).
    Anchoring to THIS preserves the loaded policy's actual capability (incl. the
    randomized-bin left behavior it learned from earlier RL) -- unlike the stale
    fixed-bin demos, which don't match the distribution we must retain."""
    env = AxolPickPlaceEnv(render_mode="direct", use_residual=False, max_steps=max_steps,
                           log_every=0, control_mode="policy", cube_region=region,
                           bin_region=bin_region, obs_stats_path=obs_stats_path)
    obs_list, act_list = [], []
    for s in range(episodes):
        obs, _ = env.reset(seed=5000 + s)
        for _ in range(max_steps):
            a, _ = model.predict(obs, deterministic=True)
            obs_list.append(obs.astype(np.float32))
            act_list.append(np.asarray(a, dtype=np.float32))
            obs, r, term, trunc, info = env.step(a)
            if term or trunc:
                break
    env.close()
    print(f"Collected {len(obs_list)} self-anchor samples from '{region}' "
          f"(policy's own actions).", flush=True)
    return np.stack(obs_list), np.stack(act_list)


HARD_SEEDS = [3001, 3004, 3005]


def eval_hard_seeds(model, task, obs_stats_path, seeds=HARD_SEEDS):
    """Visual demo seeds (demo_wide cube + bin). Seed 3005 is the hard one."""
    env = AxolPickPlaceEnv(render_mode="direct", use_residual=False, max_steps=320,
                           log_every=0, control_mode="policy", cube_region="demo_wide",
                           bin_region="demo_wide", obs_stats_path=obs_stats_path)
    env.reward_fn = REWARDS[task]
    succ = 0
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        succ += int(info["success"])
    env.close()
    return succ


class CurriculumCallback(BaseCallback):
    """Advance the cube-spawn band's RIGHT edge from the known LEFT side outward,
    so the policy bootstraps the unfamiliar right side instead of being thrown
    straight at seed-3005 geometry."""

    def __init__(self, total_timesteps, start=-0.10, end=0.06, advance_frac=0.6,
                 update_every=2048):
        super().__init__()
        self.total = total_timesteps
        self.start = start
        self.end = end
        self.advance_frac = advance_frac
        self.update_every = update_every
        self._last = 0
        self._cur = start

    def _on_training_start(self):
        self.training_env.set_attr("_curriculum_right", self.start)

    def _on_step(self):
        if self.num_timesteps - self._last >= self.update_every:
            self._last = self.num_timesteps
            frac = min(1.0, self.num_timesteps / max(1.0, self.total * self.advance_frac))
            self._cur = self.start + frac * (self.end - self.start)
            self.training_env.set_attr("_curriculum_right", self._cur)
            print(f"[curriculum] cube right-edge -> {self._cur:+.3f}", flush=True)
        return True


class BCAnchorCallback(BaseCallback):
    """Anti-forgetting anchor.  RL on the expanding curriculum tends to pull
    capacity toward the newly-rewarding RIGHT side and let the already-solved
    LEFT drift (catastrophic forgetting).  Periodically take a few supervised
    steps pulling the actor back toward the ORIGINAL imitation actions, so the
    policy expands coverage to the right WITHOUT forgetting the demonstrated
    left-side skill.  Uses its own optimizer over the actor path only, so PPO's
    Adam state is untouched."""

    def __init__(self, obs_n, act, every=4096, n_batches=4, batch=256, lr=1e-4):
        super().__init__()
        self.obs_n = obs_n.astype(np.float32)
        self.act = act.astype(np.float32)
        self.every = every
        self.n_batches = n_batches
        self.batch = batch
        self.lr = lr
        self._last = 0
        self.opt = None

    def _on_training_start(self):
        params = list(self.model.policy.mlp_extractor.policy_net.parameters()) + \
            list(self.model.policy.action_net.parameters())
        self.opt = torch.optim.Adam(params, lr=self.lr)
        self._obs_t = torch.as_tensor(self.obs_n, device=self.model.device)
        self._act_t = torch.as_tensor(self.act, device=self.model.device)

    def _on_step(self):
        if self.num_timesteps - self._last >= self.every:
            self._last = self.num_timesteps
            n = self._obs_t.shape[0]
            tot = 0.0
            for _ in range(self.n_batches):
                idx = torch.randint(0, n, (self.batch,), device=self.model.device)
                mean_act = policy_mean(self.model, self._obs_t[idx])
                loss = ((mean_act - self._act_t[idx]) ** 2).mean()
                self.opt.zero_grad(); loss.backward(); self.opt.step()
                tot += loss.item()
            print(f"[bc-anchor] t={self.num_timesteps} left-demo MSE {tot/self.n_batches:.5f}",
                  flush=True)
        return True


class LogStdAnnealCallback(BaseCallback):
    """Anneal the Gaussian exploration std DOWN over training: explore enough
    early to discover the right-side grasp, then converge so the policy SETTLES
    at the balanced point instead of thrashing left-vs-right past it."""

    def __init__(self, total_timesteps, start=-1.4, end=-2.6):
        super().__init__()
        self.total = total_timesteps
        self.start = start
        self.end = end

    def _on_training_start(self):
        if hasattr(self.model.policy, "log_std"):
            self.model.policy.log_std.data.fill_(self.start)

    def _on_step(self):
        if hasattr(self.model.policy, "log_std"):
            frac = min(1.0, self.num_timesteps / max(1.0, self.total))
            val = self.start + frac * (self.end - self.start)
            self.model.policy.log_std.data.fill_(val)
        return True


class BestCheckpoint(BaseCallback):
    def __init__(self, out, task, eval_every=8000, eval_episodes=20,
                 bin_region="fixed", obs_stats_path="obs_stats.npz",
                 primary_region="right", secondary_region="left",
                 gate_metric="hard"):
        super().__init__()
        self.out = out
        self.task = task
        self.eval_every = eval_every
        self.eval_episodes = eval_episodes
        self.bin_region = bin_region
        self.obs_stats_path = obs_stats_path
        self.primary_region = primary_region
        self.secondary_region = secondary_region
        # "hard" = gate primarily on the 3 hard seeds (the left->right story).
        # "balanced" = gate purely on min(primary,secondary) success, i.e. broad
        # generalization (used for the motion-quality refine, where the 3 hard
        # seeds are not the objective).
        self.gate_metric = gate_metric
        self.best = -1.0
        self.best_hard = -1          # hard-seed count is the PRIMARY save gate
        self._last = 0

    def _on_step(self):
        if self.num_timesteps - self._last >= self.eval_every:
            self._last = self.num_timesteps
            hard = eval_hard_seeds(self.model, self.task, self.obs_stats_path)
            r = evaluate(self.model, self.task, n=self.eval_episodes,
                         region=self.primary_region, bin_region=self.bin_region,
                         obs_stats_path=self.obs_stats_path)
            f = evaluate(self.model, self.task, n=self.eval_episodes,
                         region=self.secondary_region, bin_region=self.bin_region,
                         obs_stats_path=self.obs_stats_path)
            balanced = min(r, f)
            if self.gate_metric == "balanced":
                # Generalization-primary: keep the broadest policy, ignore the
                # 3 hard seeds entirely.
                better = balanced > self.best
            else:
                # Save ONLY if hard seeds (esp. 3005) improve or stay perfect, and
                # among those, prefer the broadest/most-balanced policy.
                better = (hard > self.best_hard) or (hard == self.best_hard and balanced > self.best)
            tag = ""
            if better:
                self.best_hard = hard
                self.best = balanced
                self.model.save(self.out)
                tag = "  <- saved best"
            print(f"[t={self.num_timesteps:7d}] HARD {hard}/3  "
                  f"{self.primary_region.upper()} {r*100:.0f}%  "
                  f"{self.secondary_region.upper()} {f*100:.0f}%  "
                  f"(best hard {self.best_hard}/3 min {self.best*100:.0f}%){tag}", flush=True)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pick_and_place", choices=list(REWARDS))
    ap.add_argument("--timesteps", type=int, default=150000)
    ap.add_argument("--n-envs", type=int, default=6)
    ap.add_argument("--load", default=None,
                    help="Continue PPO from an existing checkpoint instead of rebuilding from BC.")
    ap.add_argument("--learning-rate", type=float, default=5e-5)
    ap.add_argument("--set-log-std", type=float, default=None,
                    help="Override PPO Gaussian log std before learning; lower means less exploration.")
    ap.add_argument("--anneal-log-std", action="store_true",
                    help="Anneal exploration std from --log-std-start to --log-std-final over training.")
    ap.add_argument("--log-std-start", type=float, default=-1.4)
    ap.add_argument("--log-std-final", type=float, default=-2.6)
    ap.add_argument("--lr-final", type=float, default=None,
                    help="If set, linearly anneal LR from --learning-rate to this value.")
    ap.add_argument("--eval-every", type=int, default=8000)
    ap.add_argument("--train-region", default="full", choices=["left", "right", "full", "demo_wide", "hard_demo", "curriculum"])
    ap.add_argument("--curriculum-advance-frac", type=float, default=0.6,
                    help="Fraction of training over which the cube band reaches the full right side.")
    ap.add_argument("--bc-anchor", action="store_true",
                    help="Integrated BC anchor in the PPO loss: hold the original imitation actions on left-demo states (anti-forgetting).")
    ap.add_argument("--bc-coef", type=float, default=1.0,
                    help="Weight of the BC anchor loss relative to the PPO loss.")
    ap.add_argument("--bc-batch", type=int, default=256)
    ap.add_argument("--anchor-source", choices=["demos", "self"], default="self",
                    help="'self' = distill the loaded policy's own left-side behavior (recommended); 'demos' = use demos.npz.")
    ap.add_argument("--anchor-region", default="left", choices=["left", "demo_wide"],
                    help="Region whose behavior the self-anchor preserves.")
    ap.add_argument("--anchor-episodes", type=int, default=60)
    ap.add_argument("--train-bin-region", default="fixed", choices=["fixed", "demo_wide", "hard_demo"])
    ap.add_argument("--hard-envs", type=int, default=2,
                    help="How many of the parallel envs train on the hard (3005-like) geometry.")
    ap.add_argument("--left-envs", type=int, default=0,
                    help="How many envs train PURELY on the left region (reward-based retention vs forgetting).")
    ap.add_argument("--edge-envs", type=int, default=0,
                    help="How many envs train on the far-left/far-right workspace EDGES (extra practice where it struggles).")
    ap.add_argument("--obs-stats-path", default="data/obs_stats.npz")
    ap.add_argument("--use-existing-obs-stats", action="store_true")
    ap.add_argument("--primary-eval-region", default=None,
                    choices=["left", "right", "full", "demo_wide"])
    ap.add_argument("--secondary-eval-region", default="left",
                    choices=["left", "right", "full", "demo_wide"])
    ap.add_argument("--gate-metric", default="hard", choices=["hard", "balanced"],
                    help="Checkpoint save gate: 'hard'=3 hard seeds first; 'balanced'=broad generalization only.")
    ap.add_argument("--out", default="finetuned.zip")
    ap.add_argument("--bc-policy", default="data/bc_policy_leftonly.pt")
    ap.add_argument("--bc-epochs", type=int, default=120)
    ap.add_argument("--refresh-expert-region", choices=["left", "right", "full", "demo_wide"], default=None)
    ap.add_argument("--refresh-bin-region", default="fixed", choices=["fixed", "demo_wide"])
    ap.add_argument("--refresh-expert-episodes", type=int, default=0)
    ap.add_argument("--refresh-bc-epochs", type=int, default=30)
    ap.add_argument("--refresh-carry-weight", type=int, default=1)
    ap.add_argument("--refresh-new-only", action="store_true",
                    help="Fit refresh samples without mixing in the original demos.")
    ap.add_argument("--reset-actor-before-refresh", action="store_true",
                    help="Reinitialize the actor before fitting refresh samples.")
    ap.add_argument("--refresh-stats-from-new", action="store_true",
                    help="Use refresh observations to write a new obs normalizer.")
    ap.add_argument("--refresh-only", action="store_true",
                    help="Run the optional expert refresh, save if it improves, then exit before PPO.")
    ap.add_argument("--eval-episodes", type=int, default=24)
    ap.add_argument("--checkpoint-eval-episodes", type=int, default=20)
    ap.add_argument("--warmstart-only", action="store_true",
                    help="Save imitation_policy.zip after the warm-start gate, then exit before PPO.")
    ap.add_argument("--min-left", type=float, default=0.70,
                    help="Abort RL if the warm-start imitation policy is below this left success rate.")
    args = ap.parse_args()

    data = np.load("data/demos_leftonly.npz")
    obs_raw = data["obs"].astype(np.float32)
    act = data["act"].astype(np.float32)
    bc = load_bc(args.bc_policy)
    # Save the exact obs normalization baked into the good standalone clone
    # BEFORE building envs (policy-mode envs load it).
    if args.use_existing_obs_stats:
        st = np.load(args.obs_stats_path)
        mean = st["mean"].astype(np.float32)
        std = st["std"].astype(np.float32)
    else:
        mean = bc.mean.squeeze(0).cpu().numpy().astype(np.float32)
        std = bc.std.squeeze(0).cpu().numpy().astype(np.float32)
        np.savez(args.obs_stats_path, mean=mean, std=std)
    obs_n = (obs_raw - mean) / std

    # Dedicate some envs to the HARD (seed-3005-like) geometry so the policy
    # practices that failure case, while the rest keep the broad distribution.
    def _region_for(i):
        if i < args.hard_envs:
            return "hard_demo", "hard_demo"
        if i < args.hard_envs + args.left_envs:
            return "left", args.train_bin_region     # reward-based left retention
        if i < args.hard_envs + args.left_envs + args.edge_envs:
            return "edges", args.train_bin_region    # extra practice at workspace edges
        return args.train_region, args.train_bin_region
    venv = SubprocVecEnv([make_env(i, args.task, region=_region_for(i)[0],
                                  bin_region=_region_for(i)[1],
                                  obs_stats_path=args.obs_stats_path)
                          for i in range(args.n_envs)])
    PPOClass = PPOBCAnchor if args.bc_anchor else PPO
    if args.lr_final is not None:
        lr0, lr1 = args.learning_rate, args.lr_final
        lr_arg = lambda pr: lr1 + (lr0 - lr1) * pr     # pr: 1.0 -> 0.0 over training
        print(f"LR anneal ON: {lr0:.1e} -> {lr1:.1e}", flush=True)
    else:
        lr_arg = args.learning_rate
    if args.load:
        print(f"Loading existing checkpoint {args.load}...", flush=True)
        model = PPOClass.load(args.load, env=venv, learning_rate=lr_arg,
                              ent_coef=0.0, clip_range=0.15, n_epochs=6,
                              n_steps=512, batch_size=256, gae_lambda=0.95,
                              gamma=0.99, verbose=1)
    else:
        model = PPOClass(TanhMeanActorCriticPolicy, venv, n_steps=512, batch_size=256, gae_lambda=0.95,
                    gamma=0.99, learning_rate=lr_arg, ent_coef=0.0, clip_range=0.15,
                    n_epochs=6,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]),
                                       activation_fn=nn.ReLU,
                                       ortho_init=False),
                    verbose=1)

        print("Warm-starting the policy by behavior cloning on the demos...", flush=True)
        copy_bc_actor(model, bc)
        bc_warmstart(model, obs_n, act, epochs=args.bc_epochs)
    if args.set_log_std is not None and hasattr(model.policy, "log_std"):
        model.policy.log_std.data.fill_(args.set_log_std)
        print(f"Set policy log_std to {args.set_log_std}", flush=True)
    if args.bc_anchor:
        if args.anchor_source == "self":
            anc_obs, anc_act = collect_self_anchor(
                model, args.anchor_region, args.train_bin_region,
                args.obs_stats_path, episodes=args.anchor_episodes)
        else:
            anc_obs, anc_act = obs_n, act
        model.set_bc_anchor(anc_obs, anc_act, coef=args.bc_coef, batch=args.bc_batch)
        print(f"BC anchor ON (integrated, {args.anchor_source}): coef={args.bc_coef} "
              f"on {anc_obs.shape[0]} samples.", flush=True)
    primary_region = args.primary_eval_region or (
        "demo_wide" if args.train_region == "demo_wide" else "right")
    base_r = evaluate(model, args.task, n=args.eval_episodes, region=primary_region,
                      bin_region=args.train_bin_region,
                      obs_stats_path=args.obs_stats_path)
    base_l = evaluate(model, args.task, n=args.eval_episodes, region=args.secondary_eval_region,
                      bin_region=args.train_bin_region,
                      obs_stats_path=args.obs_stats_path)
    print(f"\nImitation policy (BEFORE):  {primary_region.upper()} {base_r*100:.0f}%   "
          f"{args.secondary_eval_region.upper()} {base_l*100:.0f}%",
          flush=True)
    # The warm-start health gate only applies to a FRESH warm-start, not when
    # continuing an existing checkpoint.
    if not args.load and base_l < args.min_left:
        venv.close()
        raise RuntimeError(
            f"Warm-start is too weak for RL: LEFT {base_l*100:.0f}% "
            f"< required {args.min_left*100:.0f}%. Fix BC before training."
        )
    if not args.load:
        model.save("imitation_policy.zip")      # the "before" (only on fresh warm-start)
    if args.warmstart_only:
        venv.close()
        print("Saved imitation_policy.zip; exiting before PPO because --warmstart-only was set.",
              flush=True)
        return

    if args.refresh_expert_region and args.refresh_expert_episodes > 0:
        print(f"Refreshing actor with {args.refresh_expert_region} reactive expert samples...",
              flush=True)
        ref_obs_raw, ref_act = collect_expert_samples(
            args.refresh_expert_region, episodes=args.refresh_expert_episodes,
            carry_weight=args.refresh_carry_weight,
            bin_region=args.refresh_bin_region)
        if args.refresh_stats_from_new:
            mean = ref_obs_raw.mean(0).astype(np.float32)
            std = (ref_obs_raw.std(0) + 1e-6).astype(np.float32)
            np.savez(args.obs_stats_path, mean=mean, std=std)
        ref_obs_n = (ref_obs_raw - mean) / std
        if args.reset_actor_before_refresh:
            reset_actor(model)
        if args.refresh_new_only:
            mix_obs = ref_obs_n.astype(np.float32)
            mix_act = ref_act.astype(np.float32)
        else:
            mix_obs = np.concatenate([obs_n, ref_obs_n]).astype(np.float32)
            mix_act = np.concatenate([act, ref_act]).astype(np.float32)
        bc_warmstart(model, mix_obs, mix_act, epochs=args.refresh_bc_epochs)
        ref_r = evaluate(model, args.task, n=args.eval_episodes, region="right",
                         bin_region=args.refresh_bin_region,
                         obs_stats_path=args.obs_stats_path)
        ref_l = evaluate(model, args.task, n=args.eval_episodes, region="left",
                         bin_region=args.refresh_bin_region,
                         obs_stats_path=args.obs_stats_path)
        print(f"\nRefreshed policy:  RIGHT {ref_r*100:.0f}%   LEFT {ref_l*100:.0f}%",
              flush=True)
        if min(ref_r, ref_l) > min(base_r, base_l):
            model.save(args.out)
            base_r, base_l = ref_r, ref_l
        if args.refresh_only:
            venv.close()
            print("Exiting before PPO because --refresh-only was set.", flush=True)
            return

    cb = BestCheckpoint(args.out, args.task, eval_every=args.eval_every,
                        eval_episodes=args.checkpoint_eval_episodes,
                        bin_region=args.train_bin_region,
                        obs_stats_path=args.obs_stats_path,
                        primary_region=primary_region,
                        secondary_region=args.secondary_eval_region,
                        gate_metric=args.gate_metric)
    cb.best = min(base_r, base_l)
    # Don't let RL regress below the starting policy's hard-seed performance.
    cb.best_hard = eval_hard_seeds(model, args.task, args.obs_stats_path)
    print(f"Starting hard-seed baseline: {cb.best_hard}/3", flush=True)
    if not os.path.exists(args.out):
        model.save(args.out)
    callbacks = [cb]
    if args.anneal_log_std:
        callbacks.append(LogStdAnnealCallback(
            args.timesteps, start=args.log_std_start, end=args.log_std_final))
        print(f"Exploration anneal ON: log_std {args.log_std_start} -> {args.log_std_final}.",
              flush=True)
    if args.train_region == "curriculum":
        callbacks.append(CurriculumCallback(
            args.timesteps, advance_frac=args.curriculum_advance_frac))
        print(f"Curriculum ON: cube right-edge -0.10 -> +0.06 over "
              f"{args.curriculum_advance_frac*100:.0f}% of training.", flush=True)
    model.learn(total_timesteps=args.timesteps,
                callback=CallbackList(callbacks) if len(callbacks) > 1 else cb)
    venv.close()

    best = PPO.load(args.out)
    print(f"\nFINAL (AFTER):  RIGHT {evaluate(best, args.task, region='right')*100:.0f}%  "
          f"LEFT {evaluate(best, args.task, n=16, region='left')*100:.0f}%", flush=True)


if __name__ == "__main__":
    main()
