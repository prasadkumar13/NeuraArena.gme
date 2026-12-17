"""Gymnasium environment wrapping pure Arena logic for headless PPO training.

Also exports shared observation/action-mirroring helpers so Phase 3 AI play
uses the exact same state representation as training.
"""

from __future__ import annotations

from typing import Any, Optional
import random

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from arena import (
    ACTION_LEFT,
    ACTION_RIGHT,
    ARENA_HEIGHT,
    ARENA_WIDTH,
    Arena,
    DEFAULT_P1_X,
    DEFAULT_P2_X,
    LIGHT_RANGE,
    RL_NUM_ACTIONS,
)
from bot import ScriptedBot

SPAWN_JITTER_PX: float = 60.0
MAX_APPROACH_REWARD_PER_EPISODE: float = 1.0


def build_observation(arena: Arena, perspective_player: int = 1) -> np.ndarray:
    """Build the 11-float [-1, 1] observation vector from a fighter's viewpoint.

    When perspective_player == 2, x coordinates, facing signs, and signed horizontal
    distance are horizontally mirrored so a policy trained on the left side sees
    the exact same spatial orientation when controlling the right fighter.
    """
    if perspective_player == 1:
        me, opp = arena.p1, arena.p2
        me_x, opp_x = me.x, opp.x
        me_facing, opp_facing = float(me.facing), float(opp.facing)
    else:
        me, opp = arena.p2, arena.p1
        me_x = float(ARENA_WIDTH) - me.x
        opp_x = float(ARENA_WIDTH) - opp.x
        me_facing = float(-me.facing)
        opp_facing = float(-opp.facing)

    obs = np.array(
        [
            (me_x / ARENA_WIDTH) * 2.0 - 1.0,
            (me.y / ARENA_HEIGHT) * 2.0 - 1.0,
            me.hp / 100.0,
            me_facing,
            (opp_x / ARENA_WIDTH) * 2.0 - 1.0,
            (opp.y / ARENA_HEIGHT) * 2.0 - 1.0,
            opp.hp / 100.0,
            opp_facing,
            (opp_x - me_x) / ARENA_WIDTH,
            1.0 if opp.attacking else 0.0,
            1.0 if (me.blocking or me.hitstun_frames > 0 or me.blockstun_frames > 0) else 0.0,
        ],
        dtype=np.float32,
    )
    return np.clip(obs, -1.0, 1.0)


def map_action_for_perspective(action: int, perspective_player: int = 1) -> int:
    """Flip left/right actions when a left-trained agent plays as player 2."""
    if perspective_player == 1:
        return action
    if action == ACTION_LEFT:
        return ACTION_RIGHT
    if action == ACTION_RIGHT:
        return ACTION_LEFT
    return action


class NeuraArenaEnv(gym.Env):
    """Gymnasium environment for training a PPO fighter against ScriptedBot."""

    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, render_mode: Optional[str] = None) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(11,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(RL_NUM_ACTIONS)

        self._py_rng = random.Random()
        self.arena = Arena(rng=self._py_rng)
        self.bot = ScriptedBot(player_id=2, rng=self._py_rng)
        self._approach_reward_acc: float = 0.0
        self._renderer: Any = None

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._py_rng.seed(seed)

        jitter_p1 = self._py_rng.uniform(-SPAWN_JITTER_PX, SPAWN_JITTER_PX)
        jitter_p2 = self._py_rng.uniform(-SPAWN_JITTER_PX, SPAWN_JITTER_PX)
        self.arena.reset_round(
            p1_x=DEFAULT_P1_X + jitter_p1,
            p2_x=DEFAULT_P2_X + jitter_p2,
        )
        self.bot.reset()
        self._approach_reward_acc = 0.0

        obs = build_observation(self.arena, perspective_player=1)
        info = {"p1_hp": self.arena.p1.hp, "p2_hp": self.arena.p2.hp}
        return obs, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        prev_dist = abs(self.arena.p2.x - self.arena.p1.x)
        bot_action = self.bot.act(self.arena)
        events = self.arena.step(int(action), bot_action)
        new_dist = abs(self.arena.p2.x - self.arena.p1.x)

        # Reward shaping:
        # 1) Dense damage exchange (+0.1 dealt, -0.1 taken) teaches spacing & strikes
        # 2) Small step penalty encourages decisive fights rather than stalling
        # 3) Capped approach reward prevents agents from stalling at spawn
        # 4) Terminal +10/-10 anchors the true win/loss objective
        reward = 0.1 * events["damage_to_p2"] - 0.1 * events["damage_to_p1"] - 0.001

        if (
            prev_dist > LIGHT_RANGE
            and new_dist < prev_dist
            and self._approach_reward_acc < MAX_APPROACH_REWARD_PER_EPISODE
        ):
            step_approach = min(0.002, MAX_APPROACH_REWARD_PER_EPISODE - self._approach_reward_acc)
            reward += step_approach
            self._approach_reward_acc += step_approach

        terminated = bool(events["round_over"])
        if terminated:
            if events["winner"] == 1:
                reward += 10.0
            elif events["winner"] == 2:
                reward -= 10.0

        obs = build_observation(self.arena, perspective_player=1)
        info: dict[str, Any] = {
            "p1_hp": self.arena.p1.hp,
            "p2_hp": self.arena.p2.hp,
            "winner": events["winner"],
            "round_over": terminated,
        }

        if self.render_mode == "human":
            self.render()

        return obs, float(reward), terminated, False, info

    def render(self) -> None:
        if self.render_mode != "human":
            return
        if self._renderer is None:
            from game import ArenaRenderer
            self._renderer = ArenaRenderer()
        self._renderer.draw(self.arena, mode_label="RL ENV", difficulty_label="TRAINING")

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
