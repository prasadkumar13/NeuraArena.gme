"""Scripted opponent AI v2 with 6-frame reaction delay and full Shadow Fight kit."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional
import random

from arena import (
    ACTION_BLAST,
    ACTION_BLOCK,
    ACTION_DASH,
    ACTION_HEAVY,
    ACTION_IDLE,
    ACTION_JUMP,
    ACTION_LEFT,
    ACTION_LIGHT,
    ACTION_RIGHT,
    ACTION_SWEEP,
    ACTION_ULTIMATE,
    Arena,
    BLAST_METER_COST,
    LIGHT_RANGE,
    ULTIMATE_METER_COST,
)


@dataclass(frozen=True)
class BotObservationV2:
    """Delayed arena snapshot from the scripted bot's viewpoint."""

    my_x: float
    my_hp: int
    my_stamina: float
    my_meter: float
    my_exhausted: bool
    my_on_ground: bool
    my_dash_cd: int
    opp_x: float
    opp_hp: int
    opp_attacking: bool
    opp_attack_type: int
    opp_downed: bool
    incoming_projectile: bool
    dist: float


class ScriptedBot:
    """Human-paced v2 scripted opponent using dashes, sweeps, parries, blasts, and ultimates."""

    def __init__(
        self,
        player_id: int = 2,
        reaction_delay: int = 6,
        aggression: float = 0.68,
        block_prob: float = 0.42,
        parry_prob: float = 0.14,
        rng: Optional[random.Random] = None,
    ) -> None:
        if player_id not in (1, 2):
            raise ValueError("player_id must be 1 or 2")
        self.player_id = player_id
        self.reaction_delay = max(1, reaction_delay)
        self.aggression = aggression
        self.block_prob = block_prob
        self.parry_prob = parry_prob
        self.rng = rng if rng is not None else random.Random()

        self._history: deque[BotObservationV2] = deque(maxlen=self.reaction_delay + 1)
        self._decision_cooldown: int = 0
        self._held_action: int = ACTION_IDLE
        self._parry_hold_frames: int = 0

    def reset(self) -> None:
        """Reset delayed history and decision timers between rounds."""
        self._history.clear()
        self._decision_cooldown = 0
        self._held_action = ACTION_IDLE
        self._parry_hold_frames = 0

    def _snapshot(self, arena: Arena) -> BotObservationV2:
        me = arena.p1 if self.player_id == 1 else arena.p2
        opp = arena.p2 if self.player_id == 1 else arena.p1
        dist = abs(opp.x - me.x)

        incoming = False
        for proj in arena.projectiles:
            if proj.active and proj.owner != self.player_id:
                if abs(proj.x - me.x) < 220:
                    incoming = True
                    break

        return BotObservationV2(
            my_x=me.x,
            my_hp=me.hp,
            my_stamina=me.stamina,
            my_meter=me.meter,
            my_exhausted=me.exhausted,
            my_on_ground=me.on_ground,
            my_dash_cd=me.dash_cooldown_frames,
            opp_x=opp.x,
            opp_hp=opp.hp,
            opp_attacking=opp.attacking,
            opp_attack_type=opp.attack_type,
            opp_downed=opp.knockdown_frames > 0 or opp.getup_frames > 0,
            incoming_projectile=incoming,
            dist=dist,
        )

    def act(self, arena: Arena) -> int:
        """Observe arena with reaction_delay lag and pick one of the 11 v2 actions."""
        self._history.append(self._snapshot(arena))
        s = self._history[0]

        if self._parry_hold_frames > 0:
            self._parry_hold_frames -= 1
            return ACTION_BLOCK

        if self._decision_cooldown > 0:
            self._decision_cooldown -= 1
            return self._held_action

        self._decision_cooldown = self.reaction_delay - 1
        toward = ACTION_RIGHT if s.opp_x > s.my_x else ACTION_LEFT
        away = ACTION_LEFT if s.opp_x > s.my_x else ACTION_RIGHT

        # Evade or block incoming energy blasts
        if s.incoming_projectile:
            roll = self.rng.random()
            if s.my_on_ground and roll < 0.45:
                self._held_action = ACTION_JUMP
            elif not s.my_exhausted and s.my_dash_cd == 0 and roll < 0.70:
                self._held_action = ACTION_DASH
            else:
                self._held_action = ACTION_BLOCK
            return self._held_action

        # Defensive reaction when opponent swings nearby
        if s.opp_attacking and s.dist <= 115:
            roll = self.rng.random()
            if roll < self.parry_prob:
                self._parry_hold_frames = 3
                self._held_action = ACTION_BLOCK
                return ACTION_BLOCK
            if roll < self.parry_prob + (0.55 if s.my_hp < 30 else self.block_prob):
                self._held_action = ACTION_BLOCK
                return ACTION_BLOCK

        # Retreat briefly when exhausted or very low stamina
        if s.my_exhausted or s.my_stamina < 18:
            if s.dist < 160 and self.rng.random() < 0.65:
                self._held_action = away
            else:
                self._held_action = ACTION_IDLE
            return self._held_action

        # Spend full meter on Ultimate when in range and opponent isn't downed
        if s.my_meter >= ULTIMATE_METER_COST and s.dist <= 105 and not s.opp_downed:
            if self.rng.random() < 0.75:
                self._held_action = ACTION_ULTIMATE
                return ACTION_ULTIMATE

        # Close-range mixups: light combo, sweep low, heavy kick, or defensive block
        if s.dist <= LIGHT_RANGE + 14 and not s.opp_downed:
            roll = self.rng.random()
            if roll < self.aggression * 0.50:
                self._held_action = ACTION_LIGHT
            elif roll < self.aggression * 0.78:
                self._held_action = ACTION_SWEEP
            elif roll < self.aggression and not s.my_exhausted:
                self._held_action = ACTION_HEAVY
            elif roll < 0.88:
                self._held_action = ACTION_BLOCK
            else:
                self._held_action = away
            return self._held_action

        # Mid/long range: fire Energy Blast at range or dash/walk in
        if s.dist > 150 and s.my_meter >= BLAST_METER_COST and self.rng.random() < 0.45:
            self._held_action = ACTION_BLAST
            return ACTION_BLAST

        if s.dist > 170 and not s.my_exhausted and s.my_dash_cd == 0 and self.rng.random() < 0.25:
            self._held_action = ACTION_DASH
            return ACTION_DASH

        if s.my_on_ground and s.dist > 140 and self.rng.random() < 0.08:
            self._held_action = ACTION_JUMP
        else:
            self._held_action = toward
        return self._held_action
