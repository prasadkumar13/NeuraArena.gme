"""Pure 2D Shadow-Fight-inspired arena fighter logic (v2) with zero pygame dependencies.

Implements HP, Stamina, Meter, 11 shared actions, light-light-heavy combo chains,
parries, guard breaks, low sweeps vs crouch-block, dashes with i-frames, energy
blast projectiles, interruptible ultimates, knockdowns, and deterministic stepping.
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
EXHAUSTED_WALK_SPEED: float = 2.5
JUMP_VELOCITY: float = -14.0
DASH_SPEED: float = 14.0
DASH_FRAMES: int = 8
DASH_IFRAME_START: int = 2
DASH_IFRAME_END: int = 6
DASH_COOLDOWN_FRAMES: int = 20

MAX_HP: int = 100
MAX_STAMINA: float = 100.0
MAX_METER: float = 100.0
STAMINA_REGEN_PER_FRAME: float = 0.55
EXHAUSTED_RECOVER_STAMINA: float = 30.0

METER_PER_DAMAGE_DEALT: float = 1.2
METER_PER_DAMAGE_TAKEN: float = 0.8
PARRY_METER_GAIN: float = 15.0

FPS: int = 60
ROUND_MAX_FRAMES: int = 60 * FPS  # 3600 frames

DEFAULT_P1_X: float = 220.0
DEFAULT_P2_X: float = 680.0

# Shared 11-action space (human keys and RL Discrete(11) share one code path)
ACTION_IDLE: int = 0
ACTION_LEFT: int = 1
ACTION_RIGHT: int = 2
ACTION_JUMP: int = 3
ACTION_LIGHT: int = 4
ACTION_HEAVY: int = 5
ACTION_SWEEP: int = 6
ACTION_BLOCK: int = 7
ACTION_DASH: int = 8
ACTION_BLAST: int = 9
ACTION_ULTIMATE: int = 10

RL_NUM_ACTIONS: int = 11
ACTION_NAMES: tuple[str, ...] = (
    "idle",
    "left",
    "right",
    "jump",
    "light",
    "heavy",
    "sweep",
    "block",
    "dash",
    "blast",
    "ultimate",
)

# Resource costs & move parameters
DASH_STAMINA_COST: float = 20.0
BLAST_METER_COST: float = 25.0
ULTIMATE_METER_COST: float = 100.0
PROJECTILE_SPEED: float = 11.0
PROJECTILE_DAMAGE: int = 9
PROJECTILE_BLOCK_CHIP: int = 2
PROJECTILE_HEIGHT_OFFSET: float = 54.0  # chest height above ground/feet
PROJECTILE_RADIUS: float = 13.0

LIGHT_RANGE: int = 78
BLOCK_CHIP_DAMAGE: int = 1
BLOCK_STAMINA_DRAIN: float = 10.0
PARRY_WINDOW_FRAMES: int = 4
PARRY_STUN_FRAMES: int = 20
GUARD_BREAK_STUN_FRAMES: int = 30
CROUCH_BLOCK_HOLD_FRAMES: int = 7  # >6 frames holding block enters crouch-block

HITSTUN_FRAMES: int = 8
BLOCKSTUN_FRAMES: int = 4
KNOCKDOWN_FRAMES: int = 25
GETUP_FRAMES: int = 12
HIT_FLASH_FRAMES: int = 6
COMBO_WINDOW_FRAMES: int = 16
COMBO_DISPLAY_FRAMES: int = 75
HEAVY_LOW_HP_KNOCKDOWN: int = 30


@dataclass(frozen=True)
class MoveSpec:
    """Frame data and resource cost for a melee or special action."""

    damage: int
    stamina_cost: float
    meter_cost: float
    startup: int
    active: int
    recovery: int
    attack_range: int
    knockback: int
    is_low: bool = False
    causes_knockdown: bool = False

    @property
    def total_frames(self) -> int:
        return self.startup + self.active + self.recovery


MOVE_SPECS: dict[int, MoveSpec] = {
    ACTION_LIGHT: MoveSpec(
        damage=5,
        stamina_cost=8.0,
        meter_cost=0.0,
        startup=4,
        active=3,
        recovery=8,
        attack_range=LIGHT_RANGE,
        knockback=4,
    ),
    ACTION_HEAVY: MoveSpec(
        damage=11,
        stamina_cost=18.0,
        meter_cost=0.0,
        startup=10,
        active=4,
        recovery=16,
        attack_range=88,
        knockback=12,
    ),
    ACTION_SWEEP: MoveSpec(
        damage=7,
        stamina_cost=14.0,
        meter_cost=0.0,
        startup=8,
        active=4,
        recovery=14,
        attack_range=84,
        knockback=6,
        is_low=True,
        causes_knockdown=True,
    ),
    ACTION_BLAST: MoveSpec(
        damage=PROJECTILE_DAMAGE,
        stamina_cost=0.0,
        meter_cost=BLAST_METER_COST,
        startup=6,
        active=2,
        recovery=10,
        attack_range=0,
        knockback=5,
    ),
    ACTION_ULTIMATE: MoveSpec(
        damage=24,
        stamina_cost=0.0,
        meter_cost=ULTIMATE_METER_COST,
        startup=18,
        active=5,
        recovery=18,
        attack_range=110,
        knockback=14,
        causes_knockdown=True,
    ),
}


@dataclass
class Projectile:
    """Energy blast projectile travelling horizontally at chest height."""

    owner: int
    x: float
    y: float
    vx: float
    damage: int = PROJECTILE_DAMAGE
    active: bool = True


@dataclass
class FighterState:
    """Complete per-fighter simulation state for v2 Shadow Fight combat."""

    x: float
    y: float = float(GROUND_Y)
    vx: float = 0.0
    vy: float = 0.0
    hp: int = MAX_HP
    stamina: float = MAX_STAMINA
    meter: float = 0.0
    facing: int = 1

    # Movement & posture flags
    on_ground: bool = True
    exhausted: bool = False
    crouching: bool = False
    move_intent: int = 0  # -1 left, 0 idle, +1 right (for walk forward/back poses)

    # Combat state
    attacking: bool = False
    attack_type: int = 0
    attack_frame: int = 0
    attack_startup_override: Optional[int] = None
    attack_damage_bonus: int = 0
    swing_id: int = 0
    hit_connected_swing_id: int = 0
    attack_cooldown_frames: int = 0

    # Combo state
    combo_stage: int = 0  # 0 none, 1 after 1st light hit, 2 after 2nd light hit
    combo_window_frames: int = 0
    combo_count: int = 0
    combo_display_frames: int = 0

    # Defense & dash
    blocking: bool = False
    block_hold_frames: int = 0
    blockstun_frames: int = 0
    hitstun_frames: int = 0
    knockdown_frames: int = 0
    getup_frames: int = 0
    dash_frames: int = 0
    dash_dir: int = 1
    dash_cooldown_frames: int = 0
    dash_trail: list[tuple[float, float]] = None  # type: ignore[assignment]

    # Visual feedback timers (pure integers, zero pygame)
    hit_flash_frames: int = 0
    parry_flash_frames: int = 0
    last_action: int = ACTION_IDLE
    infinite_hp: bool = False

    def __post_init__(self) -> None:
        if self.dash_trail is None:
            self.dash_trail = []

    def is_invulnerable(self) -> bool:
        """Return True during dash i-frames, knockdown, or get-up recovery."""
        if self.knockdown_frames > 0 or self.getup_frames > 0:
            return True
        if self.dash_frames > 0:
            elapsed = DASH_FRAMES - self.dash_frames + 1
            return DASH_IFRAME_START <= elapsed <= DASH_IFRAME_END
        return False

    def current_startup(self) -> int:
        if self.attack_type not in MOVE_SPECS:
            return 0
        if self.attack_startup_override is not None:
            return self.attack_startup_override
        return MOVE_SPECS[self.attack_type].startup

    def current_total_frames(self) -> int:
        if self.attack_type not in MOVE_SPECS:
            return 0
        spec = MOVE_SPECS[self.attack_type]
        return self.current_startup() + spec.active + spec.recovery

    def is_attack_active(self) -> bool:
        """Return True when the current attack is in its active hitbox frames."""
        if not self.attacking or self.attack_type not in MOVE_SPECS:
            return False
        spec = MOVE_SPECS[self.attack_type]
        if spec.attack_range <= 0:
            return False
        startup = self.current_startup()
        return startup < self.attack_frame <= (startup + spec.active)


class Arena:
    """Deterministic v2 2D Shadow-Fight-inspired arena simulation."""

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
        self.screen_flash_frames: int = 0
        self.slowmo_frames: int = 0
        self.projectiles: list[Projectile] = []
        self.p1 = FighterState(x=DEFAULT_P1_X, facing=1)
        self.p2 = FighterState(x=DEFAULT_P2_X, facing=-1)
        self.reset_round()

    def reset_round(
        self,
        p1_x: float = DEFAULT_P1_X,
        p2_x: float = DEFAULT_P2_X,
        increment_round: bool = True,
        p2_infinite_hp: bool = False,
    ) -> None:
        """Start a fresh round while preserving session win counters."""
        if increment_round:
            self.round_number += 1

        p1_c = self._clamp_x(p1_x)
        p2_c = self._clamp_x(p2_x)
        if abs(p2_c - p1_c) < FIGHTER_WIDTH:
            p1_c = self._clamp_x(DEFAULT_P1_X)
            p2_c = self._clamp_x(DEFAULT_P2_X)

        self.p1 = FighterState(x=p1_c, y=float(GROUND_Y), facing=1)
        self.p2 = FighterState(
            x=p2_c, y=float(GROUND_Y), facing=-1, infinite_hp=p2_infinite_hp
        )
        self.projectiles = []
        self.frame_count = 0
        self.round_over = False
        self.winner = None
        self.end_reason = ""
        self.screen_shake_frames = 0
        self.screen_flash_frames = 0
        self.slowmo_frames = 0

    @staticmethod
    def _clamp_x(x: float) -> float:
        return max(HALF_WIDTH, min(float(ARENA_WIDTH) - HALF_WIDTH, x))

    def _has_active_projectile(self, owner: int) -> bool:
        return any(p.active and p.owner == owner for p in self.projectiles)

    def _update_facing(self, f: FighterState, other: FighterState) -> None:
        if (
            not f.attacking
            and f.dash_frames == 0
            and f.hitstun_frames == 0
            and f.blockstun_frames == 0
            and f.knockdown_frames == 0
            and f.getup_frames == 0
        ):
            if other.x > f.x:
                f.facing = 1
            elif other.x < f.x:
                f.facing = -1

    def _spend_stamina(self, f: FighterState, amount: float) -> None:
        f.stamina = max(0.0, f.stamina - amount)
        if f.stamina <= 0.0:
            f.stamina = 0.0
            f.exhausted = True

    def _start_attack(
        self,
        f: FighterState,
        attack_type: int,
        startup_override: Optional[int] = None,
        damage_bonus: int = 0,
    ) -> None:
        spec = MOVE_SPECS[attack_type]
        if spec.stamina_cost > 0:
            self._spend_stamina(f, spec.stamina_cost)
        if spec.meter_cost > 0:
            f.meter = max(0.0, f.meter - spec.meter_cost)

        f.attacking = True
        f.attack_type = attack_type
        f.attack_frame = 1
        f.attack_startup_override = startup_override
        f.attack_damage_bonus = damage_bonus
        f.swing_id += 1
        f.vx = 0.0
        f.blocking = False
        f.block_hold_frames = 0
        f.crouching = False
        f.attack_cooldown_frames = f.current_total_frames()

    def _apply_action(
        self,
        player_id: int,
        f: FighterState,
        action: int,
        dash_dir_override: int = 0,
        force_crouch_block: bool = False,
    ) -> bool:
        """Apply one frame of action for fighter f. Returns True if resource-invalid."""
        invalid_resource = False
        f.last_action = action
        f.move_intent = 0

        if f.hit_flash_frames > 0:
            f.hit_flash_frames -= 1
        if f.parry_flash_frames > 0:
            f.parry_flash_frames -= 1
        if f.dash_cooldown_frames > 0:
            f.dash_cooldown_frames -= 1
        if f.combo_window_frames > 0:
            f.combo_window_frames -= 1
        else:
            f.combo_stage = 0
        if f.combo_display_frames > 0:
            f.combo_display_frames -= 1
            if f.combo_display_frames == 0:
                f.combo_count = 0

        # Knockdown & get-up sequence
        if f.knockdown_frames > 0:
            f.knockdown_frames -= 1
            f.vx = 0.0
            f.blocking = False
            f.block_hold_frames = 0
            f.crouching = False
            if f.knockdown_frames == 0:
                f.getup_frames = GETUP_FRAMES
            return False

        if f.getup_frames > 0:
            f.getup_frames -= 1
            f.vx = 0.0
            f.blocking = False
            return False

        # Hitstun (note: guard break uses hitstun_frames = 30)
        if f.hitstun_frames > 0:
            f.hitstun_frames -= 1
            f.blocking = False
            f.block_hold_frames = 0
            f.crouching = False
            f.vx = 0.0
            return False

        # Dash motion
        if f.dash_frames > 0:
            f.dash_trail.append((f.x, f.y))
            if len(f.dash_trail) > 5:
                f.dash_trail.pop(0)
            f.vx = DASH_SPEED * f.dash_dir
            f.dash_frames -= 1
            f.blocking = False
            f.block_hold_frames = 0
            return False
        else:
            if f.dash_trail:
                f.dash_trail.pop(0)

        # Blockstun
        if f.blockstun_frames > 0:
            f.blockstun_frames -= 1
            f.blocking = True
            f.block_hold_frames += 1
            f.vx = 0.0
            return False

        if f.attack_cooldown_frames > 0:
            f.attack_cooldown_frames -= 1

        # Ongoing attack + light->light->heavy combo cancel window
        if f.attacking:
            f.blocking = False
            f.block_hold_frames = 0
            f.vx = 0.0

            spec = MOVE_SPECS[f.attack_type]
            startup = f.current_startup()
            in_recovery = f.attack_frame >= (startup + spec.active)

            # Spawn projectile once on active frame 1 of Energy Blast
            if f.attack_type == ACTION_BLAST and f.attack_frame == startup + 1:
                if not self._has_active_projectile(player_id):
                    proj_x = f.x + f.facing * (HALF_WIDTH + 10)
                    proj_y = min(float(GROUND_Y) - 20.0, f.y - PROJECTILE_HEIGHT_OFFSET)
                    self.projectiles.append(
                        Projectile(
                            owner=player_id,
                            x=proj_x,
                            y=proj_y,
                            vx=PROJECTILE_SPEED * f.facing,
                        )
                    )

            # Combo chaining during recovery after a clean light punch hit
            if (
                in_recovery
                and f.attack_type == ACTION_LIGHT
                and f.hit_connected_swing_id == f.swing_id
                and f.combo_window_frames > 0
            ):
                if action == ACTION_LIGHT and f.combo_stage == 1 and f.stamina > 0:
                    self._start_attack(f, ACTION_LIGHT, startup_override=3, damage_bonus=0)
                    return False
                if (
                    action == ACTION_HEAVY
                    and f.combo_stage == 2
                    and not f.exhausted
                    and f.stamina > 0
                ):
                    self._start_attack(f, ACTION_HEAVY, damage_bonus=3)
                    return False

            f.attack_frame += 1
            if f.attack_frame > f.current_total_frames():
                f.attacking = False
                f.attack_type = 0
                f.attack_frame = 0
                f.attack_startup_override = None
                f.attack_damage_bonus = 0
            return False

        # Stamina regeneration when idle/moving/jumping/blocking (not attacking or dashing)
        if f.stamina < MAX_STAMINA:
            f.stamina = min(MAX_STAMINA, f.stamina + STAMINA_REGEN_PER_FRAME)
            if f.exhausted and f.stamina > EXHAUSTED_RECOVER_STAMINA:
                f.exhausted = False

        # Block handling (standing parry window 1-4 frames, crouch-block after >6 frames or force)
        if action == ACTION_BLOCK:
            f.blocking = True
            f.block_hold_frames += 1
            f.crouching = force_crouch_block or (f.block_hold_frames >= CROUCH_BLOCK_HOLD_FRAMES)
            f.vx = 0.0
            return False

        f.blocking = False
        f.block_hold_frames = 0
        f.crouching = False

        # Validate resource-gated actions (RL treats invalid resource moves as idle + penalty)
        if action == ACTION_ULTIMATE:
            if f.meter < ULTIMATE_METER_COST:
                f.vx = 0.0
                return True
            if f.attack_cooldown_frames == 0:
                self._start_attack(f, ACTION_ULTIMATE)
            return False

        if action == ACTION_BLAST:
            if f.meter < BLAST_METER_COST or self._has_active_projectile(player_id):
                f.vx = 0.0
                return True
            if f.attack_cooldown_frames == 0:
                self._start_attack(f, ACTION_BLAST)
            return False

        if action == ACTION_DASH:
            if f.exhausted or f.stamina <= 0.0 or f.dash_cooldown_frames > 0:
                f.vx = 0.0
                return f.exhausted or f.stamina <= 0.0
            self._spend_stamina(f, DASH_STAMINA_COST)
            f.dash_dir = dash_dir_override if dash_dir_override in (-1, 1) else f.facing
            f.dash_frames = DASH_FRAMES
            f.dash_cooldown_frames = DASH_COOLDOWN_FRAMES
            f.dash_trail = [(f.x, f.y)]
            f.vx = DASH_SPEED * f.dash_dir
            return False

        if action == ACTION_HEAVY:
            if f.exhausted or f.stamina <= 0.0:
                f.vx = 0.0
                return True
            if f.attack_cooldown_frames == 0:
                self._start_attack(f, ACTION_HEAVY)
            return False

        if action in (ACTION_LIGHT, ACTION_SWEEP):
            if f.stamina <= 0.0:
                f.vx = 0.0
                return True
            if f.attack_cooldown_frames == 0:
                self._start_attack(f, action)
            return False

        walk_speed = EXHAUSTED_WALK_SPEED if f.exhausted else WALK_SPEED
        if action == ACTION_LEFT:
            f.vx = -walk_speed
            f.move_intent = -1
        elif action == ACTION_RIGHT:
            f.vx = walk_speed
            f.move_intent = 1
        else:
            f.vx = 0.0

        if action == ACTION_JUMP and f.on_ground:
            f.vy = JUMP_VELOCITY
            f.on_ground = False

        return invalid_resource

    def _integrate_physics(self, f: FighterState) -> None:
        f.x = self._clamp_x(f.x + f.vx)
        if not f.on_ground or f.vy != 0.0:
            f.vy += GRAVITY
            f.y += f.vy
            if f.y >= GROUND_Y:
                f.y = float(GROUND_Y)
                f.vy = 0.0
                f.on_ground = True

    def _resolve_overlap(self) -> None:
        # Dashing through with i-frames ignores body collision so dash can cross up or evade
        if self.p1.is_invulnerable() or self.p2.is_invulnerable():
            return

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
        if not attacker.is_attack_active():
            return False
        if attacker.hit_connected_swing_id == attacker.swing_id:
            return False
        if defender.is_invulnerable():
            return False

        spec = MOVE_SPECS[attacker.attack_type]
        if attacker.facing >= 0:
            atk_left = attacker.x
            atk_right = attacker.x + spec.attack_range
        else:
            atk_left = attacker.x - spec.attack_range
            atk_right = attacker.x

        if spec.is_low:
            atk_top = attacker.y - 34
            atk_bottom = attacker.y
        else:
            atk_top = attacker.y - FIGHTER_HEIGHT + 10
            atk_bottom = attacker.y - 10

        def_left = defender.x - HALF_WIDTH
        def_right = defender.x + HALF_WIDTH
        def_top = defender.y - FIGHTER_HEIGHT + (28 if defender.crouching else 0)
        def_bottom = defender.y

        return (atk_right >= def_left and atk_left <= def_right) and (
            atk_bottom >= def_top and atk_top <= def_bottom
        )

    def _apply_damage_to_fighter(self, defender: FighterState, dmg: int) -> None:
        if defender.infinite_hp:
            defender.hp = MAX_HP
        else:
            defender.hp = max(0, defender.hp - dmg)

    def _apply_melee_hit(
        self,
        attacker_id: int,
        attacker: FighterState,
        defender: FighterState,
        attack_type: int,
        damage_bonus: int,
    ) -> dict[str, Any]:
        spec = MOVE_SPECS[attack_type]
        attacker.hit_connected_swing_id = attacker.swing_id

        # Check parry first: block started within 4 frames before impact
        if defender.blocking and 1 <= defender.block_hold_frames <= PARRY_WINDOW_FRAMES:
            attacker.hitstun_frames = PARRY_STUN_FRAMES
            attacker.attacking = False
            attacker.attack_type = 0
            attacker.attack_frame = 0
            attacker.attack_cooldown_frames = 0
            defender.meter = min(MAX_METER, defender.meter + PARRY_METER_GAIN)
            defender.parry_flash_frames = 10
            spark_x = (attacker.x + defender.x) / 2.0
            spark_y = defender.y - FIGHTER_HEIGHT * 0.6
            return {
                "damage": 0,
                "blocked": True,
                "parried": True,
                "combo_bonus": False,
                "spark": (spark_x, spark_y, "parry"),
            }

        # Standing block stops high/mid moves, but LOW sweep beats standing block
        block_effective = defender.blocking and (not spec.is_low or defender.crouching)
        if block_effective:
            self._apply_damage_to_fighter(defender, BLOCK_CHIP_DAMAGE)
            self._spend_stamina(defender, BLOCK_STAMINA_DRAIN)
            attacker.meter = min(MAX_METER, attacker.meter + BLOCK_CHIP_DAMAGE * METER_PER_DAMAGE_DEALT)
            defender.meter = min(MAX_METER, defender.meter + BLOCK_CHIP_DAMAGE * METER_PER_DAMAGE_TAKEN)

            guard_broken = defender.stamina <= 0.0
            if guard_broken:
                defender.blocking = False
                defender.block_hold_frames = 0
                defender.blockstun_frames = 0
                defender.hitstun_frames = GUARD_BREAK_STUN_FRAMES
                defender.hit_flash_frames = HIT_FLASH_FRAMES
            else:
                defender.blockstun_frames = BLOCKSTUN_FRAMES

            spark_x = (attacker.x + defender.x) / 2.0
            spark_y = defender.y - (22.0 if spec.is_low else FIGHTER_HEIGHT * 0.6)
            return {
                "damage": BLOCK_CHIP_DAMAGE,
                "blocked": True,
                "parried": False,
                "guard_broken": guard_broken,
                "combo_bonus": False,
                "spark": (spark_x, spark_y, "block"),
            }

        # Clean hit
        total_dmg = spec.damage + damage_bonus
        self._apply_damage_to_fighter(defender, total_dmg)
        attacker.meter = min(MAX_METER, attacker.meter + total_dmg * METER_PER_DAMAGE_DEALT)
        defender.meter = min(MAX_METER, defender.meter + total_dmg * METER_PER_DAMAGE_TAKEN)

        # Combo tracking
        continued_combo = defender.hitstun_frames > 0 or attacker.combo_window_frames > 0
        if continued_combo and attacker.combo_count >= 1:
            attacker.combo_count += 1
        else:
            attacker.combo_count = 1
        attacker.combo_display_frames = COMBO_DISPLAY_FRAMES

        if attack_type == ACTION_LIGHT:
            attacker.combo_stage = min(2, attacker.combo_stage + 1)
            attacker.combo_window_frames = COMBO_WINDOW_FRAMES
        else:
            attacker.combo_stage = 0
            attacker.combo_window_frames = 0

        # Interrupt defender (including Ultimate startup — meter already spent!)
        defender.attacking = False
        defender.attack_type = 0
        defender.attack_frame = 0
        defender.attack_startup_override = None
        defender.attack_damage_bonus = 0
        defender.blocking = False
        defender.block_hold_frames = 0
        defender.crouching = False
        defender.hit_flash_frames = HIT_FLASH_FRAMES
        defender.x = self._clamp_x(defender.x + attacker.facing * spec.knockback)

        low_hp_kd = (
            attack_type == ACTION_HEAVY
            and not defender.infinite_hp
            and 0 < defender.hp <= HEAVY_LOW_HP_KNOCKDOWN
        )
        if spec.causes_knockdown or low_hp_kd:
            defender.knockdown_frames = KNOCKDOWN_FRAMES
            defender.hitstun_frames = 0
        else:
            defender.hitstun_frames = HITSTUN_FRAMES

        if attack_type in (ACTION_HEAVY, ACTION_ULTIMATE):
            self.screen_shake_frames = 10 if attack_type == ACTION_ULTIMATE else 6
        if attack_type == ACTION_ULTIMATE:
            self.screen_flash_frames = 10
            self.slowmo_frames = 18

        spark_x = (attacker.x + defender.x) / 2.0
        spark_y = defender.y - (20.0 if spec.is_low else FIGHTER_HEIGHT * 0.62)
        return {
            "damage": total_dmg,
            "blocked": False,
            "parried": False,
            "combo_bonus": attacker.combo_count > 1,
            "spark": (spark_x, spark_y, "heavy" if attack_type in (ACTION_HEAVY, ACTION_ULTIMATE) else "hit"),
        }

    def _update_projectiles(self) -> tuple[int, int, list[dict[str, Any]], list[tuple[float, float, str]]]:
        """Advance active energy blasts and resolve hits/blocks/parries/clashes."""
        dmg_to_p1 = 0
        dmg_to_p2 = 0
        parries: list[dict[str, Any]] = []
        sparks: list[tuple[float, float, str]] = []

        for proj in self.projectiles:
            if not proj.active:
                continue
            proj.x += proj.vx
            if proj.x < -30 or proj.x > ARENA_WIDTH + 30:
                proj.active = False
                continue

            target_id = 2 if proj.owner == 1 else 1
            defender = self.p2 if target_id == 2 else self.p1
            attacker = self.p1 if proj.owner == 1 else self.p2

            if defender.is_invulnerable():
                continue

            def_left = defender.x - HALF_WIDTH
            def_right = defender.x + HALF_WIDTH
            def_top = defender.y - FIGHTER_HEIGHT + (28 if defender.crouching else 0)
            def_bottom = defender.y

            x_hit = (proj.x + PROJECTILE_RADIUS) >= def_left and (proj.x - PROJECTILE_RADIUS) <= def_right
            y_hit = (proj.y + PROJECTILE_RADIUS) >= def_top and (proj.y - PROJECTILE_RADIUS) <= def_bottom
            if not (x_hit and y_hit):
                continue

            proj.active = False

            if defender.blocking and 1 <= defender.block_hold_frames <= PARRY_WINDOW_FRAMES:
                defender.meter = min(MAX_METER, defender.meter + PARRY_METER_GAIN)
                defender.parry_flash_frames = 10
                parries.append({"defender": target_id, "x": proj.x, "y": proj.y})
                sparks.append((proj.x, proj.y, "parry"))
                continue

            if defender.blocking:
                self._apply_damage_to_fighter(defender, PROJECTILE_BLOCK_CHIP)
                self._spend_stamina(defender, BLOCK_STAMINA_DRAIN)
                attacker.meter = min(MAX_METER, attacker.meter + PROJECTILE_BLOCK_CHIP * METER_PER_DAMAGE_DEALT)
                defender.meter = min(MAX_METER, defender.meter + PROJECTILE_BLOCK_CHIP * METER_PER_DAMAGE_TAKEN)
                if defender.stamina <= 0.0:
                    defender.blocking = False
                    defender.hitstun_frames = GUARD_BREAK_STUN_FRAMES
                else:
                    defender.blockstun_frames = BLOCKSTUN_FRAMES
                dmg = PROJECTILE_BLOCK_CHIP
                sparks.append((proj.x, proj.y, "block"))
            else:
                self._apply_damage_to_fighter(defender, proj.damage)
                attacker.meter = min(MAX_METER, attacker.meter + proj.damage * METER_PER_DAMAGE_DEALT)
                defender.meter = min(MAX_METER, defender.meter + proj.damage * METER_PER_DAMAGE_TAKEN)
                defender.attacking = False
                defender.attack_type = 0
                defender.attack_frame = 0
                defender.hitstun_frames = HITSTUN_FRAMES
                defender.hit_flash_frames = HIT_FLASH_FRAMES
                push_dir = 1.0 if proj.vx > 0 else -1.0
                defender.x = self._clamp_x(defender.x + push_dir * 6.0)
                dmg = proj.damage
                sparks.append((proj.x, proj.y, "blast"))

            if target_id == 1:
                dmg_to_p1 += dmg
            else:
                dmg_to_p2 += dmg

        # Clean inactive projectiles
        self.projectiles = [p for p in self.projectiles if p.active]
        return dmg_to_p1, dmg_to_p2, parries, sparks

    def step(
        self,
        action_p1: int,
        action_p2: int,
        p1_dash_dir: int = 0,
        p2_dash_dir: int = 0,
        p1_force_crouch_block: bool = False,
        p2_force_crouch_block: bool = False,
    ) -> dict[str, Any]:
        """Advance simulation by one frame and return combat/round events."""
        if self.round_over:
            return {
                "hits_landed": [],
                "damage_to_p1": 0,
                "damage_to_p2": 0,
                "parries": [],
                "sparks": [],
                "combo_hits_p1": 0,
                "combo_hits_p2": 0,
                "p1_invalid": False,
                "p2_invalid": False,
                "round_over": True,
                "winner": self.winner,
                "end_reason": self.end_reason,
            }

        if self.screen_shake_frames > 0:
            self.screen_shake_frames -= 1
        if self.screen_flash_frames > 0:
            self.screen_flash_frames -= 1
        if self.slowmo_frames > 0:
            self.slowmo_frames -= 1

        self._update_facing(self.p1, self.p2)
        self._update_facing(self.p2, self.p1)

        p1_invalid = self._apply_action(
            1, self.p1, int(action_p1), p1_dash_dir, p1_force_crouch_block
        )
        p2_invalid = self._apply_action(
            2, self.p2, int(action_p2), p2_dash_dir, p2_force_crouch_block
        )

        self._integrate_physics(self.p1)
        self._integrate_physics(self.p2)
        self._resolve_overlap()

        # Snapshot melee checks before applying interruptions
        p1_hits = self._hit_connects(self.p1, self.p2)
        p2_hits = self._hit_connects(self.p2, self.p1)
        p1_atk = self.p1.attack_type
        p2_atk = self.p2.attack_type
        p1_bonus = self.p1.attack_damage_bonus
        p2_bonus = self.p2.attack_damage_bonus

        hits_landed: list[dict[str, Any]] = []
        parries: list[dict[str, Any]] = []
        sparks: list[tuple[float, float, str]] = []
        damage_to_p1 = 0
        damage_to_p2 = 0
        combo_hits_p1 = 0
        combo_hits_p2 = 0

        if p1_hits:
            res = self._apply_melee_hit(1, self.p1, self.p2, p1_atk, p1_bonus)
            damage_to_p2 += res["damage"]
            sparks.append(res["spark"])
            hits_landed.append({"attacker": 1, "defender": 2, **res})
            if res["parried"]:
                parries.append({"defender": 2, "x": res["spark"][0], "y": res["spark"][1]})
            if res["combo_bonus"]:
                combo_hits_p1 += 1

        if p2_hits:
            res = self._apply_melee_hit(2, self.p2, self.p1, p2_atk, p2_bonus)
            damage_to_p1 += res["damage"]
            sparks.append(res["spark"])
            hits_landed.append({"attacker": 2, "defender": 1, **res})
            if res["parried"]:
                parries.append({"defender": 1, "x": res["spark"][0], "y": res["spark"][1]})
            if res["combo_bonus"]:
                combo_hits_p2 += 1

        p_dmg1, p_dmg2, p_parries, p_sparks = self._update_projectiles()
        damage_to_p1 += p_dmg1
        damage_to_p2 += p_dmg2
        parries.extend(p_parries)
        sparks.extend(p_sparks)

        self.frame_count += 1

        # Round termination check
        if self.p1.hp <= 0 or self.p2.hp <= 0:
            self.round_over = True
            self.end_reason = "K.O."
            self.slowmo_frames = max(self.slowmo_frames, 18)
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
            "parries": parries,
            "sparks": sparks,
            "combo_hits_p1": combo_hits_p1,
            "combo_hits_p2": combo_hits_p2,
            "p1_invalid": p1_invalid,
            "p2_invalid": p2_invalid,
            "round_over": self.round_over,
            "winner": self.winner,
            "end_reason": self.end_reason,
        }
