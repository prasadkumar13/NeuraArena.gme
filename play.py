"""Phase 3: Human vs Trained AI v2 and Watch AI vs Bot modes for NeuraArena.gme."""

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
from game import HumanInputReader, run_match_loop

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIR / "models" / "ppo_neuraarena_v2.zip"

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
    """Wraps a trained v2 PPO policy with observation mirroring and difficulty noise."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        perspective_player: int = 2,
        difficulty: str = "medium",
        rng: Optional[random.Random] = None,
    ) -> None:
        if perspective_player not in (1, 2):
            raise ValueError("perspective_player must be 1 or 2")
        # Single-thread CPU inference avoids per-frame CUDA launch & OpenMP overhead at 60 FPS
        torch.set_num_threads(1)
        self.model = PPO.load(model_path, device="cpu")
        self.perspective_player = perspective_player
        self.difficulty = difficulty.lower() if difficulty.lower() in DIFFICULTY_EPSILON else "medium"
        self.rng = rng if rng is not None else random.Random()

    def set_difficulty(self, difficulty: str) -> str:
        key = difficulty.lower()
        if key in DIFFICULTY_EPSILON:
            self.difficulty = key
        return DIFFICULTY_LABELS[self.difficulty]

    def act(self, arena: Arena) -> int:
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
    """Launch Human (left) vs Trained PPO AI v2 (right) with 1/2/3 difficulty hotkeys."""
    ai = TrainedAIController(
        model_path=model_path,
        perspective_player=2,
        difficulty=difficulty,
    )
    reader = HumanInputReader()

    def handle_key(key: int, _arena: Arena) -> Optional[str]:
        reader.handle_keydown(key)
        if key == pygame.K_1:
            return ai.set_difficulty("easy")
        if key == pygame.K_2:
            return ai.set_difficulty("medium")
        if key == pygame.K_3:
            return ai.set_difficulty("hard")
        return None

    run_match_loop(
        screen=screen,
        p1_controller=lambda _arena, keys: reader.read(keys),
        p2_controller=lambda arena, _keys: (ai.act(arena), 0, False),
        p1_label="SHADOW",
        p2_label="TRAINED AI",
        mode_label="VS TRAINED AI v2",
        difficulty_label=DIFFICULTY_LABELS[ai.difficulty],
        controls_hint="A/D Move | W Jump | S Block | J/K/L Attacks | Shift Dash | U/I Special | 1/2/3 Diff | Esc Menu",
        on_key_down=handle_key,
        max_duration_sec=max_duration_sec,
    )


def watch_ai_vs_bot(
    screen: pygame.Surface,
    model_path: Path = DEFAULT_MODEL_PATH,
    max_duration_sec: Optional[float] = None,
) -> None:
    """Launch Watch Mode: Trained PPO AI v2 (left) vs ScriptedBot v2 (right)."""
    ai = TrainedAIController(
        model_path=model_path,
        perspective_player=1,
        difficulty="hard",
    )
    bot = ScriptedBot(player_id=2)

    run_match_loop(
        screen=screen,
        p1_controller=lambda arena, _keys: (ai.act(arena), 0, False),
        p2_controller=lambda arena, _keys: (bot.act(arena), 0, False),
        p1_label="TRAINED AI",
        p2_label="SCRIPTED BOT",
        mode_label="WATCH: AI VS BOT",
        difficulty_label="HARD (0% rnd) | AUTO-REMATCH",
        controls_hint="Watch Mode (Auto-Rematch)  |  [R] Reset Round  |  [Esc] Return to Menu",
        auto_rematch=True,
        on_round_reset=bot.reset,
        max_duration_sec=max_duration_sec,
    )
