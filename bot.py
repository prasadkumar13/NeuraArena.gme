"""Scripted opponent AI with human-like reaction delay and tunable aggression."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional
import random

from arena import (
    ACTION_BLOCK,
    ACTION_IDLE,
    ACTION_JUMP,
    ACTION_LEFT,
    ACTION_LIGHT_ATTACK,
    ACTION_RIGHT,
    Arena,
    LIGHT_RANGE,
)


@dataclass(frozen=True)
class BotObservation:
    """Snapshot of arena state from a fighter's viewpoint for delayed decisions."""

    my_x: float
    my_hp: int
    my_on_ground: bool
    opp_x: float
    opp_hp: int
    opp_attacking: bool
    in_attack_range: bool


class ScriptedBot:
    """Rule-based fighter AI with reaction delay so combat feels human and beatable."""

    def __init__(
        self,
        player_id: int = 2,
        reaction_delay: int = 6,
        aggression: float = 0.70,
        block_prob: float = 0.45,
        defensive_hp: int = 30,
        defensive_block_prob: float = 0.60,
        jump_in_prob: float = 0.08,
        retreat_prob: float = 0.25,
        rng: Optional[random.Random] = None,
    ) -> None:
        if player_id not in (1, 2):
            raise ValueError("player_id must be 1 or 2")
        self.player_id = player_id
        self.reaction_delay = max(1, reaction_delay)
        self.aggression = aggression
        self.block_prob = block_prob
        self.defensive_hp = defensive_hp
        self.defensive_block_prob = defensive_block_prob
        self.jump_in_prob = jump_in_prob
        self.retreat_prob = retreat_prob
        self.rng = rng if rng is not None else random.Random()

        self._history: deque[BotObservation] = deque(maxlen=self.reaction_delay + 1)
        self._decision_cooldown: int = 0
        self._held_action: int = ACTION_IDLE

    def reset(self) -> None:
        """Clear delayed observation buffer and held decision between rounds."""
        self._history.clear()
        self._decision_cooldown = 0
        self._held_action = ACTION_IDLE

    def _snapshot(self, arena: Arena) -> BotObservation:
        me = arena.p1 if self.player_id == 1 else arena.p2
        opp = arena.p2 if self.player_id == 1 else arena.p1
        dist = abs(opp.x - me.x)
        return BotObservation(
            my_x=me.x,
            my_hp=me.hp,
            my_on_ground=me.on_ground,
            opp_x=opp.x,
            opp_hp=opp.hp,
            opp_attacking=opp.attacking,
            in_attack_range=dist <= (LIGHT_RANGE + 18),
        )

    def act(self, arena: Arena) -> int:
        """Observe current arena, delay perception by reaction_delay, and return action."""
        self._history.append(self._snapshot(arena))
        delayed = self._history[0]

        # Hold tactical choice across the reaction window so decisions are human-paced
        if self._decision_cooldown > 0:
            self._decision_cooldown -= 1
            return self._held_action

        self._decision_cooldown = self.reaction_delay - 1
        toward_action = ACTION_RIGHT if delayed.opp_x > delayed.my_x else ACTION_LEFT
        away_action = ACTION_LEFT if delayed.opp_x > delayed.my_x else ACTION_RIGHT

        low_hp = delayed.my_hp < self.defensive_hp
        effective_block = self.defensive_block_prob if low_hp else self.block_prob

        # React defensively when opponent is swinging nearby
        if delayed.opp_attacking and delayed.in_attack_range:
            if self.rng.random() < effective_block:
                self._held_action = ACTION_BLOCK
                return self._held_action

        # Low-HP defensive bias: occasionally block or back off
        if low_hp and delayed.in_attack_range:
            roll = self.rng.random()
            if roll < self.retreat_prob:
                self._held_action = away_action
                return self._held_action
            if roll < self.retreat_prob + 0.25:
                self._held_action = ACTION_BLOCK
                return self._held_action

        if delayed.in_attack_range:
            if self.rng.random() < self.aggression:
                self._held_action = ACTION_LIGHT_ATTACK
            elif self.rng.random() < 0.35:
                self._held_action = ACTION_BLOCK
            else:
                self._held_action = toward_action
            return self._held_action

        # Far from opponent: close distance, occasionally jump in
        if delayed.my_on_ground and self.rng.random() < self.jump_in_prob:
            self._held_action = ACTION_JUMP
        else:
            self._held_action = toward_action
        return self._held_action
