"""PPO v2 training and evaluation pipeline for NeuraArena.gme Shadow Fight Edition."""

from __future__ import annotations

import argparse
from collections import deque
import csv
from pathlib import Path
import shutil
import time
from typing import Callable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv
import torch

from arena import ACTION_NAMES, RL_NUM_ACTIONS
from arena_env import NeuraArenaEnv

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
FINAL_MODEL_PATH = MODELS_DIR / "ppo_neuraarena_v2.zip"
LOG_CSV_PATH = MODELS_DIR / "training_log.csv"
CURVE_PNG_PATH = MODELS_DIR / "training_curve.png"

NUM_ENVS = 8
FIRST_RUN_STEPS = 800_000
EXTENSION_STEPS = 500_000
MAX_EXTENSIONS = 2
TARGET_WIN_RATE = 0.60
PROGRESS_INTERVAL = 10_000
CHECKPOINT_INTERVAL = 100_000
EVAL_EPISODES = 100


def linear_schedule(initial_value: float) -> Callable[[float], float]:
    """Return a linear learning rate decay schedule from initial_value to 0."""
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value
    return func


def make_env(rank: int, seed: int = 42) -> Callable[[], Monitor]:
    """Top-level picklable factory for SubprocVecEnv workers on Windows."""
    def _init() -> Monitor:
        env = NeuraArenaEnv()
        env.reset(seed=seed + rank)
        return Monitor(env)
    return _init


def build_vec_env(num_envs: int = NUM_ENVS, seed: int = 42) -> VecEnv:
    """Create 8 parallel SubprocVecEnv workers, falling back to DummyVecEnv if needed."""
    env_fns = [make_env(i, seed=seed) for i in range(num_envs)]
    try:
        return SubprocVecEnv(env_fns, start_method="spawn")
    except Exception as exc:
        print(f"[WARN] SubprocVecEnv failed ({exc}); falling back to DummyVecEnv.")
        return DummyVecEnv(env_fns)


class ArenaTrainingCallback(BaseCallback):
    """Logs 10k-step progress to stdout + CSV and saves 100k-step checkpoints."""

    def __init__(
        self,
        log_path: Path,
        models_dir: Path,
        start_timesteps: int = 0,
        progress_interval: int = PROGRESS_INTERVAL,
        checkpoint_interval: int = CHECKPOINT_INTERVAL,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.log_path = log_path
        self.models_dir = models_dir
        self.start_timesteps = start_timesteps
        self.progress_interval = progress_interval
        self.checkpoint_interval = checkpoint_interval

        self.episode_rewards: deque[float] = deque(maxlen=100)
        self.episode_wins: deque[float] = deque(maxlen=100)
        self.saved_checkpoints: list[Path] = []
        self._start_time: float = 0.0
        self._next_progress: int = ((start_timesteps // progress_interval) + 1) * progress_interval
        self._next_checkpoint: int = ((start_timesteps // checkpoint_interval) + 1) * checkpoint_interval
        self._env_rewards: Optional[np.ndarray] = None

    def _on_training_start(self) -> None:
        self._start_time = time.perf_counter()
        self._env_rewards = np.zeros(self.training_env.num_envs, dtype=np.float64)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            with self.log_path.open("w", newline="", encoding="utf-8") as fp:
                writer = csv.writer(fp)
                writer.writerow(["timestep", "mean_reward", "win_rate", "elapsed_sec"])

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")

        if self._env_rewards is not None and rewards is not None and dones is not None and infos is not None:
            self._env_rewards += rewards
            for idx, done in enumerate(dones):
                if done:
                    ep_info = infos[idx].get("episode")
                    ep_rew = float(ep_info["r"]) if ep_info is not None else float(self._env_rewards[idx])
                    self.episode_rewards.append(ep_rew)
                    winner = infos[idx].get("winner")
                    self.episode_wins.append(1.0 if winner == 1 else 0.0)
                    self._env_rewards[idx] = 0.0

        total_steps = self.num_timesteps
        while total_steps >= self._next_progress:
            elapsed = max(1e-6, time.perf_counter() - self._start_time)
            steps_this_run = max(0, total_steps - self.start_timesteps)
            sps = steps_this_run / elapsed
            mean_rew = float(np.mean(self.episode_rewards)) if self.episode_rewards else 0.0
            win_rate = float(np.mean(self.episode_wins)) if self.episode_wins else 0.0

            print(
                f"[Train] step={self._next_progress:>7,} | "
                f"mean_reward(100)={mean_rew:>6.2f} | "
                f"win_rate(100)={win_rate * 100:>5.1f}% | "
                f"elapsed={elapsed:>6.1f}s | "
                f"fps={sps:>6.0f}",
                flush=True,
            )
            with self.log_path.open("a", newline="", encoding="utf-8") as fp:
                writer = csv.writer(fp)
                writer.writerow(
                    [self._next_progress, f"{mean_rew:.4f}", f"{win_rate:.4f}", f"{elapsed:.2f}"]
                )
            self._next_progress += self.progress_interval

        while total_steps >= self._next_checkpoint:
            ckpt_path = self.models_dir / f"ppo_neuraarena_v2_{self._next_checkpoint}.zip"
            self.model.save(ckpt_path)
            self.saved_checkpoints.append(ckpt_path)
            print(f"[Checkpoint] Saved {ckpt_path.name}", flush=True)
            self._next_checkpoint += self.checkpoint_interval

        return True


def evaluate_model(
    model: PPO,
    n_episodes: int = EVAL_EPISODES,
    seed_base: int = 5000,
    batch_slots: int = 8,
) -> dict[str, object]:
    """Evaluate PPO policy deterministically over n_episodes and track action usage."""
    num_slots = min(batch_slots, n_episodes)
    envs = [NeuraArenaEnv() for _ in range(num_slots)]
    obs_list: list[np.ndarray] = []
    ep_rewards = [0.0] * num_slots
    active = [True] * num_slots
    next_ep_idx = 0

    for i in range(num_slots):
        obs, _ = envs[i].reset(seed=seed_base + next_ep_idx)
        obs_list.append(obs)
        next_ep_idx += 1

    wins = 0
    losses = 0
    draws = 0
    completed_rewards: list[float] = []
    action_counts = np.zeros(RL_NUM_ACTIONS, dtype=np.int64)

    while any(active):
        active_indices = [i for i, is_on in enumerate(active) if is_on]
        obs_batch = np.stack([obs_list[i] for i in active_indices], axis=0)
        actions, _ = model.predict(obs_batch, deterministic=True)

        for slot_pos, env_idx in enumerate(active_indices):
            act = int(actions[slot_pos])
            action_counts[act] += 1
            obs, reward, terminated, truncated, info = envs[env_idx].step(act)
            ep_rewards[env_idx] += reward
            obs_list[env_idx] = obs

            if terminated or truncated:
                completed_rewards.append(ep_rewards[env_idx])
                winner = info.get("winner")
                if winner == 1:
                    wins += 1
                elif winner == 2:
                    losses += 1
                else:
                    draws += 1

                if next_ep_idx < n_episodes:
                    new_obs, _ = envs[env_idx].reset(seed=seed_base + next_ep_idx)
                    obs_list[env_idx] = new_obs
                    ep_rewards[env_idx] = 0.0
                    next_ep_idx += 1
                else:
                    active[env_idx] = False

    for env in envs:
        env.close()

    total_actions = max(1, int(action_counts.sum()))
    action_dist = {
        ACTION_NAMES[i]: float(action_counts[i] / total_actions * 100.0)
        for i in range(RL_NUM_ACTIONS)
    }

    return {
        "episodes": n_episodes,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": wins / n_episodes,
        "mean_reward": float(np.mean(completed_rewards)),
        "total_actions": int(action_counts.sum()),
        "action_dist": action_dist,
    }


def print_action_distribution(eval_res: dict[str, object]) -> None:
    """Print percentage usage across all 11 actions from evaluation."""
    dist: dict[str, float] = eval_res["action_dist"]  # type: ignore[assignment]
    total_act = eval_res["total_actions"]
    print(f"Action Usage Distribution ({total_act:,} steps across {eval_res['episodes']} eval episodes):")
    for name in ACTION_NAMES:
        pct = dist.get(name, 0.0)
        bar = "#" * int(round(pct / 2.5))
        print(f"  - {name:<9}: {pct:>5.1f}%  {bar}")


def plot_training_curve(log_path: Path, out_png: Path) -> None:
    """Plot mean reward and win rate vs timesteps to models/training_curve.png."""
    if not log_path.exists():
        print("[WARN] No training log found; skipping curve generation.")
        return

    timesteps: list[int] = []
    mean_rewards: list[float] = []
    win_rates: list[float] = []

    with log_path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            timesteps.append(int(row["timestep"]))
            mean_rewards.append(float(row["mean_reward"]))
            win_rates.append(float(row["win_rate"]) * 100.0)

    if not timesteps:
        print("[WARN] Training log is empty; skipping curve generation.")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.8), dpi=150, sharex=True)

    ax1.plot(timesteps, mean_rewards, color="#2563EB", linewidth=2.0, label="Mean Reward (last 100)")
    ax1.set_title("NeuraArena v2 (Shadow Fight) PPO Training Progress", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Mean Episode Reward", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="best", fontsize=9)

    ax2.plot(timesteps, win_rates, color="#10B981", linewidth=2.0, label="Win Rate vs Bot v2 (last 100)")
    ax2.axhline(60.0, color="#EF4444", linestyle="--", linewidth=1.4, label="Target (60%)")
    ax2.set_xlabel("Timesteps", fontsize=10)
    ax2.set_ylabel("Win Rate (%)", fontsize=10)
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="best", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved training curve -> {out_png}")


def create_fresh_model(vec_env: VecEnv) -> PPO:
    """Instantiate CUDA PPO model with v1 baseline hyperparameters."""
    return PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=linear_schedule(3e-4),
        n_steps=512,
        batch_size=256,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]}},
        device="cuda",
        verbose=0,
        seed=42,
    )


def run_training(fresh: bool = False) -> None:
    """Train or resume v2 PPO on CUDA, auto-extend if needed, and keep best checkpoint."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable! Refusing to silently train on CPU."
        )

    print(f"[Device] CUDA active: {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if fresh:
        if LOG_CSV_PATH.exists():
            LOG_CSV_PATH.unlink()
        for old_ckpt in MODELS_DIR.glob("ppo_neuraarena_v2*.zip"):
            old_ckpt.unlink()

    vec_env = build_vec_env(num_envs=NUM_ENVS, seed=42)
    wall_start = time.perf_counter()

    try:
        if FINAL_MODEL_PATH.exists() and not fresh:
            model = PPO.load(FINAL_MODEL_PATH, env=vec_env, device="cuda")
            print(f"[Resume] Loaded existing v2 model {FINAL_MODEL_PATH} at {model.num_timesteps:,} steps")
            reset_steps = False
        else:
            model = create_fresh_model(vec_env)
            print("[Start] Training fresh v2 PPO model on CUDA (8 parallel envs)")
            reset_steps = True

        candidate_paths: list[Path] = []

        cb = ArenaTrainingCallback(
            log_path=LOG_CSV_PATH,
            models_dir=MODELS_DIR,
            start_timesteps=model.num_timesteps,
        )
        model.learn(
            total_timesteps=FIRST_RUN_STEPS,
            callback=cb,
            reset_num_timesteps=reset_steps,
        )
        candidate_paths.extend(cb.saved_checkpoints)
        stage_path = MODELS_DIR / f"ppo_neuraarena_v2_stage_{model.num_timesteps}.zip"
        model.save(stage_path)
        candidate_paths.append(stage_path)

        eval_res = evaluate_model(model, n_episodes=EVAL_EPISODES)
        best_win_rate = float(eval_res["win_rate"])
        best_model_source: Optional[Path] = stage_path
        print(
            f"\n[Eval @ {model.num_timesteps:,} steps] "
            f"W/D/L = {eval_res['wins']}/{eval_res['draws']}/{eval_res['losses']} | "
            f"Win Rate = {best_win_rate * 100:.1f}% | "
            f"Mean Reward = {eval_res['mean_reward']:.2f}"
        )

        extensions_used = 0
        while best_win_rate <= TARGET_WIN_RATE and extensions_used < MAX_EXTENSIONS:
            extensions_used += 1
            print(
                f"\n[Extend {extensions_used}/{MAX_EXTENSIONS}] Win rate {best_win_rate * 100:.1f}% "
                f"<= {TARGET_WIN_RATE * 100:.0f}% target — training +{EXTENSION_STEPS:,} steps..."
            )
            cb_ext = ArenaTrainingCallback(
                log_path=LOG_CSV_PATH,
                models_dir=MODELS_DIR,
                start_timesteps=model.num_timesteps,
            )
            model.learn(
                total_timesteps=EXTENSION_STEPS,
                callback=cb_ext,
                reset_num_timesteps=False,
            )
            candidate_paths.extend(cb_ext.saved_checkpoints)
            stage_path = MODELS_DIR / f"ppo_neuraarena_v2_stage_{model.num_timesteps}.zip"
            model.save(stage_path)
            candidate_paths.append(stage_path)

            eval_res = evaluate_model(model, n_episodes=EVAL_EPISODES)
            cur_wr = float(eval_res["win_rate"])
            print(
                f"\n[Eval @ {model.num_timesteps:,} steps] "
                f"W/D/L = {eval_res['wins']}/{eval_res['draws']}/{eval_res['losses']} | "
                f"Win Rate = {cur_wr * 100:.1f}% | "
                f"Mean Reward = {eval_res['mean_reward']:.2f}"
            )
            if cur_wr > best_win_rate:
                best_win_rate = cur_wr
                best_model_source = stage_path

        print("\n[Select Best Checkpoint] Comparing checkpoints over 100 episodes...")
        seen: set[Path] = set()
        for ckpt in candidate_paths:
            if not ckpt.exists() or ckpt in seen:
                continue
            seen.add(ckpt)
            ckpt_model = PPO.load(ckpt, device="cuda")
            res = evaluate_model(ckpt_model, n_episodes=EVAL_EPISODES)
            wr = float(res["win_rate"])
            print(
                f"  - {ckpt.name}: {res['wins']}/{res['draws']}/{res['losses']} "
                f"({wr * 100:.1f}%)"
            )
            if wr > best_win_rate:
                best_win_rate = wr
                best_model_source = ckpt

        if best_model_source is not None and best_model_source.exists():
            shutil.copy2(best_model_source, FINAL_MODEL_PATH)
        else:
            model.save(FINAL_MODEL_PATH)

        for stage_file in MODELS_DIR.glob("ppo_neuraarena_v2_stage_*.zip"):
            stage_file.unlink()

        torch.set_num_threads(1)
        final_model = PPO.load(FINAL_MODEL_PATH, device="cpu")
        final_eval = evaluate_model(final_model, n_episodes=EVAL_EPISODES)
        total_wall_sec = time.perf_counter() - wall_start

        print("\n" + "=" * 68)
        print("FINAL TRAINING SUMMARY (v2)")
        print("=" * 68)
        print(f"Best Checkpoint Source : {best_model_source.name if best_model_source else FINAL_MODEL_PATH.name}")
        print(f"Saved Final Model      : {FINAL_MODEL_PATH}")
        print(f"Total Timesteps        : {model.num_timesteps:,}")
        print(f"Extensions Used        : {extensions_used} / {MAX_EXTENSIONS}")
        print(
            f"Final Eval (100 eps)   : W={final_eval['wins']} D={final_eval['draws']} "
            f"L={final_eval['losses']} -> Win Rate = {float(final_eval['win_rate']) * 100:.1f}% | "
            f"Mean Reward = {float(final_eval['mean_reward']):.2f}"
        )
        print(f"Total Wall-Clock Time  : {total_wall_sec:.1f}s ({total_wall_sec / 60.0:.2f} min)")
        print("=" * 68)
        print_action_distribution(final_eval)

        plot_training_curve(LOG_CSV_PATH, CURVE_PNG_PATH)
    finally:
        vec_env.close()


def run_eval_only() -> None:
    """Evaluate existing models/ppo_neuraarena_v2.zip over 100 deterministic episodes."""
    if not FINAL_MODEL_PATH.exists():
        print(f"Error: Model not found at {FINAL_MODEL_PATH}. Run: python train.py")
        return
    torch.set_num_threads(1)
    model = PPO.load(FINAL_MODEL_PATH, device="cpu")
    res = evaluate_model(model, n_episodes=EVAL_EPISODES)
    print(
        f"[Eval Only] {FINAL_MODEL_PATH.name} ({res['episodes']} episodes): "
        f"W={res['wins']} D={res['draws']} L={res['losses']} | "
        f"Win Rate = {float(res['win_rate']) * 100:.1f}% | "
        f"Mean Reward = {float(res['mean_reward']):.2f}"
    )
    print_action_distribution(res)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v2 PPO fighter for NeuraArena.gme")
    parser.add_argument("--fresh", action="store_true", help="Start training from scratch")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate existing v2 final model")
    args = parser.parse_args()

    if args.eval_only:
        run_eval_only()
    else:
        run_training(fresh=args.fresh)


if __name__ == "__main__":
    main()
