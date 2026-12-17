"""Gymnasium environment v2 wrapping pure Arena logic with 18-float observation."""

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
    MAX_HP,
    MAX_METER,
    MAX_STAMINA,
    RL_NUM_ACTIONS,
)
from bot import ScriptedBot

SPAWN_JITTER_PX: float = 60.0
MAX_APPROACH_REWARD_PER_EPISODE: float = 1.0


def build_observation(arena: Arena, perspective_player: int = 1) -> np.ndarray:
    """Build the 18-float [-1, 1] observation vector from a fighter's viewpoint.

    Features:
      0-5   : agent x, y, hp/100, stamina/100, meter/100, facing
      6-11  : opponent x, y, hp/100, stamina/100, meter/100, facing
      12    : signed horizontal distance (opp_x - me_x) / ARENA_WIDTH
      13    : opponent attacking flag
      14-15 : opponent projectile active flag + signed projectile distance (0 if none)
      16    : agent exhausted flag
      17    : opponent downed flag (knockdown or get-up)

    When perspective_player == 2, x coordinates, facing signs, and horizontal
    distances are mirrored so a policy trained on the left side generalizes
    identically to the right side in human-vs-AI play.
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

    opp_id = 2 if perspective_player == 1 else 1
    opp_proj_active = 0.0
    opp_proj_dist = 0.0
    for proj in arena.projectiles:
        if proj.active and proj.owner == opp_id:
            opp_proj_active = 1.0
            proj_x = proj.x if perspective_player == 1 else (float(ARENA_WIDTH) - proj.x)
            opp_proj_dist = (proj_x - me_x) / ARENA_WIDTH
            break

    obs = np.array(
        [
            (me_x / ARENA_WIDTH) * 2.0 - 1.0,
            (me.y / ARENA_HEIGHT) * 2.0 - 1.0,
            me.hp / float(MAX_HP),
            me.stamina / MAX_STAMINA,
            me.meter / MAX_METER,
            me_facing,
            (opp_x / ARENA_WIDTH) * 2.0 - 1.0,
            (opp.y / ARENA_HEIGHT) * 2.0 - 1.0,
            opp.hp / float(MAX_HP),
            opp.stamina / MAX_STAMINA,
            opp.meter / MAX_METER,
            opp_facing,
            (opp_x - me_x) / ARENA_WIDTH,
            1.0 if opp.attacking else 0.0,
            opp_proj_active,
            opp_proj_dist,
            1.0 if me.exhausted else 0.0,
            1.0 if (opp.knockdown_frames > 0 or opp.getup_frames > 0) else 0.0,
        ],
        dtype=np.float32,
    )
    return np.clip(obs, -1.0, 1.0)


def map_action_for_perspective(action: int, perspective_player: int = 1) -> int:
    """Flip left/right actions when a left-trained policy controls player 2."""
    if perspective_player == 1:
        return action
    if action == ACTION_LEFT:
        return ACTION_RIGHT
    if action == ACTION_RIGHT:
        return ACTION_LEFT
    return action


class NeuraArenaEnv(gym.Env):
    """Gymnasium v2 environment for Shadow Fight PPO training."""

    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, render_mode: Optional[str] = None) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(18,),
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
        act_int = int(action)
        prev_dist = abs(self.arena.p2.x - self.arena.p1.x)
        bot_action = self.bot.act(self.arena)
        events = self.arena.step(act_int, bot_action)
        new_dist = abs(self.arena.p2.x - self.arena.p1.x)

        # Reward shaping:
        # - Dense damage exchange teaches spacing, confirms, and defense
        # - Invalid resource usage (blast/ult without meter, dash exhausted) gets -0.01
        # - Parry (+0.5) and combo follow-up hits (+0.3) reward tactical skill
        # - Capped approach reward (+1.0 max) nudges engagement without stalling farms
        reward = 0.1 * events["damage_to_p2"] - 0.1 * events["damage_to_p1"] - 0.001

        if events["p1_invalid"]:
            reward -= 0.01

        p1_parries = sum(1 for p in events["parries"] if p["defender"] == 1)
        if p1_parries > 0:
            reward += 0.5 * p1_parries

        if events["combo_hits_p1"] > 0:
            reward += 0.3 * events["combo_hits_p1"]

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
            "action_taken": act_int,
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
