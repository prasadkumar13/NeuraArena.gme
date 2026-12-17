"""Pure 2D arena fighter logic with zero pygame dependencies.

All physics, combat frame data, collision resolution, and round rules live here
so that both the pygame frontend and the headless Gymnasium environment run
the exact same deterministic simulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
import random

# Arena geometry & physics
ARENA_WIDTH: int = 900
ARENA_HEIGHT: int = 540
GROUND_Y: int = 470
GRAVITY: float = 0.8

FIGHTER_WIDTH: int = 46
FIGHTER_HEIGHT: int = 92
HALF_WIDTH: float = FIGHTER_WIDTH / 2.0

WALK_SPEED: float = 5.0
JUMP_VELOCITY: float = -14.0
MAX_HP: int = 100
FPS: int = 60
ROUND_MAX_FRAMES: int = 60 * FPS  # 3600 frames (60 seconds)

DEFAULT_P1_X: float = 220.0
DEFAULT_P2_X: float = 680.0

# Shared action space (RL uses 0..5; human adds 6 for heavy attack)
ACTION_IDLE: int = 0
ACTION_LEFT: int = 1
ACTION_RIGHT: int = 2
ACTION_JUMP: int = 3
ACTION_LIGHT_ATTACK: int = 4
ACTION_BLOCK: int = 5
ACTION_HEAVY_ATTACK: int = 6

RL_NUM_ACTIONS: int = 6

# Frame data & combat constants
LIGHT_RANGE: int = 70
LIGHT_STARTUP: int = 4
LIGHT_ACTIVE: int = 3
LIGHT_RECOVERY: int = 8
LIGHT_DAMAGE: int = 6
LIGHT_KNOCKBACK: int = 4

HEAVY_RANGE: int = 76
HEAVY_STARTUP: int = 10
HEAVY_ACTIVE: int = 4
HEAVY_RECOVERY: int = 16
HEAVY_DAMAGE: int = 13
HEAVY_KNOCKBACK: int = 9

BLOCK_CHIP_DAMAGE: int = 1
BLOCKSTUN_FRAMES: int = 4
HITSTUN_FRAMES: int = 8
HIT_FLASH_FRAMES: int = 6


@dataclass
class AttackSpec:
    """Frame-data definition for an attack move."""

    attack_range: int
    startup: int
    active: int
    recovery: int
    damage: int
    knockback: int

    @property
    def total_frames(self) -> int:
        return self.startup + self.active + self.recovery


ATTACK_SPECS: dict[int, AttackSpec] = {
    ACTION_LIGHT_ATTACK: AttackSpec(
        attack_range=LIGHT_RANGE,
        startup=LIGHT_STARTUP,
        active=LIGHT_ACTIVE,
        recovery=LIGHT_RECOVERY,
        damage=LIGHT_DAMAGE,
        knockback=LIGHT_KNOCKBACK,
    ),
    ACTION_HEAVY_ATTACK: AttackSpec(
        attack_range=HEAVY_RANGE,
        startup=HEAVY_STARTUP,
        active=HEAVY_ACTIVE,
        recovery=HEAVY_RECOVERY,
        damage=HEAVY_DAMAGE,
        knockback=HEAVY_KNOCKBACK,
    ),
}


@dataclass
class FighterState:
    """Mutable per-fighter state inside an Arena round."""

    x: float
    y: float = float(GROUND_Y)
    vx: float = 0.0
    vy: float = 0.0
    hp: int = MAX_HP
    facing: int = 1
    attacking: bool = False
    attack_type: int = 0
    attack_frame: int = 0
    swing_id: int = 0
    hit_connected_swing_id: int = 0
    blocking: bool = False
    hitstun_frames: int = 0
    blockstun_frames: int = 0
    attack_cooldown_frames: int = 0
    on_ground: bool = True
    hit_flash_frames: int = 0

    def is_attack_active(self) -> bool:
        """Return True when the current swing is in its active hitbox frames."""
        if not self.attacking or self.attack_type not in ATTACK_SPECS:
            return False
        spec = ATTACK_SPECS[self.attack_type]
        return spec.startup < self.attack_frame <= (spec.startup + spec.active)

    def current_attack_spec(self) -> Optional[AttackSpec]:
        """Return the active AttackSpec if currently attacking."""
        return ATTACK_SPECS.get(self.attack_type) if self.attacking else None


class Arena:
    """Deterministic 2D arena fighter simulation."""

    def __init__(self, rng: Optional[random.Random] = None) -> None:
        self.rng = rng
        self.p1_wins: int = 0
        self.p2_wins: int = 0
        self.draws: int = 0
        self.round_number: int = 0
        self.frame_count: int = 0
        self.round_over: bool = False
        self.winner: Optional[int] = None
        self.end_reason: str = ""
        self.screen_shake_frames: int = 0
        self.p1 = FighterState(x=DEFAULT_P1_X, facing=1)
        self.p2 = FighterState(x=DEFAULT_P2_X, facing=-1)
        self.reset_round()

    def reset_round(
        self,
        p1_x: float = DEFAULT_P1_X,
        p2_x: float = DEFAULT_P2_X,
        increment_round: bool = True,
    ) -> None:
        """Start a fresh round, preserving session win counters."""
        if increment_round:
            self.round_number += 1

        p1_clamped = self._clamp_x(p1_x)
        p2_clamped = self._clamp_x(p2_x)
        if abs(p2_clamped - p1_clamped) < FIGHTER_WIDTH:
            p1_clamped = self._clamp_x(DEFAULT_P1_X)
            p2_clamped = self._clamp_x(DEFAULT_P2_X)

        self.p1 = FighterState(x=p1_clamped, y=float(GROUND_Y), facing=1)
        self.p2 = FighterState(x=p2_clamped, y=float(GROUND_Y), facing=-1)
        self.frame_count = 0
        self.round_over = False
        self.winner = None
        self.end_reason = ""
        self.screen_shake_frames = 0

    @staticmethod
    def _clamp_x(x: float) -> float:
        return max(HALF_WIDTH, min(float(ARENA_WIDTH) - HALF_WIDTH, x))

    def _update_facing(self, f: FighterState, other: FighterState) -> None:
        """Keep fighters oriented toward their opponent when not mid-swing or stunned."""
        if not f.attacking and f.hitstun_frames == 0 and f.blockstun_frames == 0:
            if other.x > f.x:
                f.facing = 1
            elif other.x < f.x:
                f.facing = -1

    def _apply_action(self, f: FighterState, action: int) -> None:
        """Apply a single fighter's action to velocity and combat flags."""
        if f.hit_flash_frames > 0:
            f.hit_flash_frames -= 1

        if f.hitstun_frames > 0:
            f.hitstun_frames -= 1
            f.blocking = False
            f.vx = 0.0
            return

        if f.blockstun_frames > 0:
            f.blockstun_frames -= 1
            f.blocking = True
            f.vx = 0.0
            return

        if f.attack_cooldown_frames > 0:
            f.attack_cooldown_frames -= 1

        if f.attacking:
            f.blocking = False
            f.vx = 0.0
            f.attack_frame += 1
            spec = ATTACK_SPECS[f.attack_type]
            if f.attack_frame > spec.total_frames:
                f.attacking = False
                f.attack_type = 0
                f.attack_frame = 0
            return

        if action == ACTION_BLOCK:
            f.blocking = True
            f.vx = 0.0
            return

        f.blocking = False

        if action in ATTACK_SPECS and f.attack_cooldown_frames == 0:
            f.attacking = True
            f.attack_type = action
            f.attack_frame = 1
            f.swing_id += 1
            f.vx = 0.0
            spec = ATTACK_SPECS[action]
            f.attack_cooldown_frames = spec.total_frames
            return

        if action == ACTION_LEFT:
            f.vx = -WALK_SPEED
        elif action == ACTION_RIGHT:
            f.vx = WALK_SPEED
        else:
            f.vx = 0.0

        if action == ACTION_JUMP and f.on_ground:
            f.vy = JUMP_VELOCITY
            f.on_ground = False

    def _integrate_physics(self, f: FighterState) -> None:
        """Advance position with gravity and clamp to arena bounds."""
        f.x = self._clamp_x(f.x + f.vx)
        if not f.on_ground or f.vy != 0.0:
            f.vy += GRAVITY
            f.y += f.vy
            if f.y >= GROUND_Y:
                f.y = float(GROUND_Y)
                f.vy = 0.0
                f.on_ground = True

    def _resolve_overlap(self) -> None:
        """Prevent fighters from passing through each other."""
        vertical_overlap = (
            self.p1.y > (self.p2.y - FIGHTER_HEIGHT)
            and self.p2.y > (self.p1.y - FIGHTER_HEIGHT)
        )
        if not vertical_overlap:
            return

        dx = self.p2.x - self.p1.x
        overlap = FIGHTER_WIDTH - abs(dx)
        if overlap <= 0:
            return

        direction = 1.0 if dx >= 0 else -1.0
        half_push = overlap / 2.0
        self.p1.x = self._clamp_x(self.p1.x - direction * half_push)
        self.p2.x = self._clamp_x(self.p2.x + direction * half_push)

        # If one fighter is pinned against a wall, push the other out cleanly
        remaining = FIGHTER_WIDTH - abs(self.p2.x - self.p1.x)
        if remaining > 0:
            if self.p1.x <= HALF_WIDTH + 1e-6:
                self.p2.x = self._clamp_x(self.p1.x + FIGHTER_WIDTH)
            elif self.p1.x >= ARENA_WIDTH - HALF_WIDTH - 1e-6:
                self.p2.x = self._clamp_x(self.p1.x - FIGHTER_WIDTH)
            elif self.p2.x <= HALF_WIDTH + 1e-6:
                self.p1.x = self._clamp_x(self.p2.x + FIGHTER_WIDTH)
            elif self.p2.x >= ARENA_WIDTH - HALF_WIDTH - 1e-6:
                self.p1.x = self._clamp_x(self.p2.x - FIGHTER_WIDTH)

    def _hit_connects(self, attacker: FighterState, defender: FighterState) -> bool:
        """Return True if attacker's active hitbox overlaps defender and has not hit yet."""
        if not attacker.is_attack_active():
            return False
        if attacker.hit_connected_swing_id == attacker.swing_id:
            return False

        spec = ATTACK_SPECS[attacker.attack_type]
        if attacker.facing >= 0:
            atk_left = attacker.x
            atk_right = attacker.x + spec.attack_range
        else:
            atk_left = attacker.x - spec.attack_range
            atk_right = attacker.x

        atk_top = attacker.y - FIGHTER_HEIGHT + 10
        atk_bottom = attacker.y - 10

        def_left = defender.x - HALF_WIDTH
        def_right = defender.x + HALF_WIDTH
        def_top = defender.y - FIGHTER_HEIGHT
        def_bottom = defender.y

        return (atk_right >= def_left and atk_left <= def_right) and (
            atk_bottom >= def_top and atk_top <= def_bottom
        )

    def _apply_hit(
        self, attacker: FighterState, defender: FighterState, attack_type: int
    ) -> tuple[int, bool]:
        """Apply damage, stun, and knockback from a confirmed hit."""
        spec = ATTACK_SPECS[attack_type]
        attacker.hit_connected_swing_id = attacker.swing_id

        if defender.blocking:
            defender.hp = max(0, defender.hp - BLOCK_CHIP_DAMAGE)
            defender.blockstun_frames = BLOCKSTUN_FRAMES
            return BLOCK_CHIP_DAMAGE, True

        defender.hp = max(0, defender.hp - spec.damage)
        defender.hitstun_frames = HITSTUN_FRAMES
        defender.hit_flash_frames = HIT_FLASH_FRAMES
        defender.attacking = False
        defender.attack_type = 0
        defender.attack_frame = 0
        defender.x = self._clamp_x(defender.x + attacker.facing * spec.knockback)

        # Grant attacker frame advantage on clean hit by trimming recovery slightly
        attacker.attack_cooldown_frames = max(0, attacker.attack_cooldown_frames - 2)
        return spec.damage, False

    def step(self, action_p1: int, action_p2: int) -> dict[str, Any]:
        """Advance simulation by exactly one frame and return combat/round events."""
        if self.round_over:
            return {
                "hits_landed": [],
                "damage_to_p1": 0,
                "damage_to_p2": 0,
                "round_over": True,
                "winner": self.winner,
                "end_reason": self.end_reason,
            }

        if self.screen_shake_frames > 0:
            self.screen_shake_frames -= 1

        self._update_facing(self.p1, self.p2)
        self._update_facing(self.p2, self.p1)

        self._apply_action(self.p1, int(action_p1))
        self._apply_action(self.p2, int(action_p2))

        self._integrate_physics(self.p1)
        self._integrate_physics(self.p2)
        self._resolve_overlap()

        # Snapshot hit checks and attack types before applying stun/interrupts
        p1_hits = self._hit_connects(self.p1, self.p2)
        p2_hits = self._hit_connects(self.p2, self.p1)
        p1_atk_type = self.p1.attack_type
        p2_atk_type = self.p2.attack_type

        hits_landed: list[dict[str, Any]] = []
        damage_to_p2 = 0
        damage_to_p1 = 0

        if p1_hits:
            dmg, blocked = self._apply_hit(self.p1, self.p2, p1_atk_type)
            damage_to_p2 = dmg
            hits_landed.append({"attacker": 1, "defender": 2, "damage": dmg, "blocked": blocked})
            if not blocked:
                self.screen_shake_frames = 5

        if p2_hits:
            dmg, blocked = self._apply_hit(self.p2, self.p1, p2_atk_type)
            damage_to_p1 = dmg
            hits_landed.append({"attacker": 2, "defender": 1, "damage": dmg, "blocked": blocked})
            if not blocked:
                self.screen_shake_frames = 5

        self.frame_count += 1

        # Check round termination
        if self.p1.hp <= 0 or self.p2.hp <= 0:
            self.round_over = True
            self.end_reason = "K.O."
            if self.p1.hp <= 0 and self.p2.hp <= 0:
                self.winner = 0
                self.draws += 1
            elif self.p2.hp <= 0:
                self.winner = 1
                self.p1_wins += 1
            else:
                self.winner = 2
                self.p2_wins += 1
        elif self.frame_count >= ROUND_MAX_FRAMES:
            self.round_over = True
            self.end_reason = "TIME UP"
            if self.p1.hp > self.p2.hp:
                self.winner = 1
                self.p1_wins += 1
            elif self.p2.hp > self.p1.hp:
                self.winner = 2
                self.p2_wins += 1
            else:
                self.winner = 0
                self.draws += 1

        return {
            "hits_landed": hits_landed,
            "damage_to_p1": damage_to_p1,
            "damage_to_p2": damage_to_p2,
            "round_over": self.round_over,
            "winner": self.winner,
            "end_reason": self.end_reason,
        }
