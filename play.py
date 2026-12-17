"""Phase 3: Human vs Trained AI and Watch AI vs Bot modes for NeuraArena.gme."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Optional

import pygame
from stable_baselines3 import PPO
import torch

from arena import RL_NUM_ACTIONS, Arena
from arena_env import build_observation, map_action_for_perspective
from bot import ScriptedBot
from game import read_human_action, run_match_loop

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIR / "models" / "ppo_neuraarena.zip"

DIFFICULTY_EPSILON: dict[str, float] = {
    "easy": 0.40,
    "medium": 0.15,
    "hard": 0.00,
}

DIFFICULTY_LABELS: dict[str, str] = {
    "easy": "EASY (40% rnd)",
    "medium": "MEDIUM (15% rnd)",
    "hard": "HARD (0% rnd)",
}


class TrainedAIController:
    """Wraps a trained SB3 PPO model with perspective mirroring and difficulty noise."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        perspective_player: int = 2,
        difficulty: str = "medium",
        rng: Optional[random.Random] = None,
    ) -> None:
        if perspective_player not in (1, 2):
            raise ValueError("perspective_player must be 1 or 2")
        # MlpPolicy [256, 256] single-frame inference is faster on 1 CPU thread
        # without OpenMP thread-pool contention or CUDA kernel-launch overhead.
        torch.set_num_threads(1)
        self.model = PPO.load(model_path, device="cpu")
        self.perspective_player = perspective_player
        self.difficulty = difficulty.lower() if difficulty.lower() in DIFFICULTY_EPSILON else "medium"
        self.rng = rng if rng is not None else random.Random()

    def set_difficulty(self, difficulty: str) -> str:
        """Update difficulty ('easy', 'medium', 'hard') and return its HUD label."""
        key = difficulty.lower()
        if key in DIFFICULTY_EPSILON:
            self.difficulty = key
        return DIFFICULTY_LABELS[self.difficulty]

    def act(self, arena: Arena) -> int:
        """Decide every frame using the shared observation builder and perspective mirroring.

        MlpPolicy [256, 256] inference takes <0.5 ms per frame, comfortably inside
        the 16.67 ms budget at 60 FPS without needing frame-skip caching.
        """
        epsilon = DIFFICULTY_EPSILON[self.difficulty]
        if epsilon > 0.0 and self.rng.random() < epsilon:
            raw_action = self.rng.randrange(RL_NUM_ACTIONS)
        else:
            obs = build_observation(arena, perspective_player=self.perspective_player)
            action, _ = self.model.predict(obs, deterministic=True)
            raw_action = int(action)

        return map_action_for_perspective(raw_action, perspective_player=self.perspective_player)


def play_vs_trained_ai(
    screen: pygame.Surface,
    model_path: Path = DEFAULT_MODEL_PATH,
    difficulty: str = "medium",
    max_duration_sec: Optional[float] = None,
) -> None:
    """Launch Human (left) vs Trained PPO AI (right) with 1/2/3 difficulty hotkeys."""
    ai = TrainedAIController(
        model_path=model_path,
        perspective_player=2,
        difficulty=difficulty,
    )

    def handle_key(key: int) -> Optional[str]:
        if key == pygame.K_1:
            return ai.set_difficulty("easy")
        if key == pygame.K_2:
            return ai.set_difficulty("medium")
        if key == pygame.K_3:
            return ai.set_difficulty("hard")
        return None

    run_match_loop(
        screen=screen,
        p1_controller=lambda _arena, keys: read_human_action(keys),
        p2_controller=lambda arena, _keys: ai.act(arena),
        p1_label="HUMAN",
        p2_label="TRAINED AI",
        mode_label="VS TRAINED AI",
        difficulty_label=DIFFICULTY_LABELS[ai.difficulty],
        controls_hint="A/D Move | W Jump | S Block | J Light | K Heavy | 1/2/3 Difficulty | R Rematch | Esc Menu",
        auto_rematch=False,
        on_key_down=handle_key,
        max_duration_sec=max_duration_sec,
    )


def watch_ai_vs_bot(
    screen: pygame.Surface,
    model_path: Path = DEFAULT_MODEL_PATH,
    max_duration_sec: Optional[float] = None,
) -> None:
    """Launch Watch Mode: Trained PPO AI (left) vs ScriptedBot (right) with auto-rematch."""
    ai = TrainedAIController(
        model_path=model_path,
        perspective_player=1,
        difficulty="hard",
    )
    bot = ScriptedBot(player_id=2)

    run_match_loop(
        screen=screen,
        p1_controller=lambda arena, _keys: ai.act(arena),
        p2_controller=lambda arena, _keys: bot.act(arena),
        p1_label="TRAINED AI",
        p2_label="SCRIPTED BOT",
        mode_label="WATCH: AI VS BOT",
        difficulty_label="HARD (0% rnd) | AUTO-REMATCH",
        controls_hint="Watch Mode (Auto-Rematch)  |  Press [R] Force Reset  |  [Esc] Return to Menu",
        auto_rematch=True,
        on_round_reset=bot.reset,
        max_duration_sec=max_duration_sec,
    )
