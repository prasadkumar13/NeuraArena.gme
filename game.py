"""Pygame Shadow-Fight-inspired renderer, particle effects, and v2 input handling."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable, Optional

import pygame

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
    ARENA_HEIGHT,
    ARENA_WIDTH,
    FPS,
    GROUND_Y,
    MAX_HP,
    MAX_METER,
    MAX_STAMINA,
    MOVE_SPECS,
    ROUND_MAX_FRAMES,
    Arena,
    FighterState,
)
from bot import ScriptedBot
from stickman import SkeletonPose, compute_skeleton

# Shadow Fight moody palette
BG_TOP = (8, 13, 20)
BG_BOTTOM = (22, 34, 46)
FLOOR_TOP = (12, 18, 26)
FLOOR_LINE = (72, 98, 120)

P1_GLOW = (166, 255, 0)       # Acid lime glow
P1_SILHOUETTE = (18, 26, 14)
P2_GLOW = (255, 59, 48)       # Crimson glow
P2_SILHOUETTE = (32, 12, 16)

WHITE = (245, 248, 250)
MUTED_TEXT = (148, 163, 184)
BAR_BG = (24, 32, 44)
STAMINA_COLOR = (56, 189, 248)
EXHAUSTED_COLOR = (249, 115, 22)
METER_COLOR = (168, 85, 247)
METER_READY_COLOR = (250, 204, 21)
SHIELD_COLOR = (96, 165, 250)
PARRY_COLOR = (253, 224, 71)
BLAST_COLOR = (192, 132, 252)


@dataclass
class SparkParticle:
    """Short-lived hit/parry/blast spark particle."""

    x: float
    y: float
    vx: float
    vy: float
    life: int
    max_life: int
    color: tuple[int, int, int]
    size: float


class HumanInputReader:
    """Reads keyboard state including double-tap A/D dash detection."""

    def __init__(self) -> None:
        self._last_tap_dir: int = 0
        self._last_tap_frame: int = -100
        self._double_tap_dash_dir: int = 0
        self._frame: int = 0

    def handle_keydown(self, key: int) -> None:
        """Detect quick double-taps of A/D or Left/Right for dash."""
        tap_dir = 0
        if key in (pygame.K_a, pygame.K_LEFT):
            tap_dir = -1
        elif key in (pygame.K_d, pygame.K_RIGHT):
            tap_dir = 1
        if tap_dir != 0:
            if tap_dir == self._last_tap_dir and (self._frame - self._last_tap_frame) <= 14:
                self._double_tap_dash_dir = tap_dir
                self._last_tap_dir = 0
            else:
                self._last_tap_dir = tap_dir
                self._last_tap_frame = self._frame

    def read(self, keys: pygame.key.ScancodeWrapper) -> tuple[int, int, bool]:
        """Return (action_id, dash_dir_override, force_crouch_block)."""
        self._frame += 1

        left = keys[pygame.K_a] or keys[pygame.K_LEFT]
        right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
        move_dir = -1 if (left and not right) else (1 if (right and not left) else 0)

        if self._double_tap_dash_dir != 0:
            d_dir = self._double_tap_dash_dir
            self._double_tap_dash_dir = 0
            return ACTION_DASH, d_dir, False

        if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT] or keys[pygame.K_v]:
            return ACTION_DASH, move_dir, False

        if keys[pygame.K_i] or keys[pygame.K_n]:
            return ACTION_ULTIMATE, 0, False
        if keys[pygame.K_u] or keys[pygame.K_b]:
            return ACTION_BLAST, 0, False
        if keys[pygame.K_l] or keys[pygame.K_c]:
            return ACTION_SWEEP, 0, False
        if keys[pygame.K_k] or keys[pygame.K_x] or keys[pygame.K_KP2]:
            return ACTION_HEAVY, 0, False
        if keys[pygame.K_j] or keys[pygame.K_z] or keys[pygame.K_KP1]:
            return ACTION_LIGHT, 0, False

        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            # S held >6 frames enters crouch-block automatically in arena.py;
            # holding Down arrow explicitly also enters crouch-block immediately.
            return ACTION_BLOCK, 0, bool(keys[pygame.K_DOWN] and not keys[pygame.K_s])

        if keys[pygame.K_w] or keys[pygame.K_UP] or keys[pygame.K_SPACE]:
            return ACTION_JUMP, 0, False

        if move_dir == -1:
            return ACTION_LEFT, 0, False
        if move_dir == 1:
            return ACTION_RIGHT, 0, False
        return ACTION_IDLE, 0, False


def _draw_thick_capsule(
    surface: pygame.Surface,
    color: tuple[int, int, int],
    p1: tuple[float, float],
    p2: tuple[float, float],
    width: int,
) -> None:
    """Draw a thick rounded limb segment between two joint coordinates."""
    ix1, iy1 = int(round(p1[0])), int(round(p1[1]))
    ix2, iy2 = int(round(p2[0])), int(round(p2[1]))
    pygame.draw.line(surface, color, (ix1, iy1), (ix2, iy2), width)
    r = max(2, width // 2)
    pygame.draw.circle(surface, color, (ix1, iy1), r)
    pygame.draw.circle(surface, color, (ix2, iy2), r)


def _draw_skeleton(
    surface: pygame.Surface,
    pose: SkeletonPose,
    color: tuple[int, int, int],
    limb_scale: int = 0,
    ox: int = 0,
    oy: int = 0,
) -> None:
    """Draw all limbs, torso, and head of a SkeletonPose onto surface."""
    def pt(p: tuple[float, float]) -> tuple[float, float]:
        return (p[0] + ox, p[1] + oy)

    thick = 8 + limb_scale
    thin = 7 + limb_scale

    # Back limbs first for clean silhouette layering
    _draw_thick_capsule(surface, color, pt(pose.r_shoulder), pt(pose.r_elbow), thin)
    _draw_thick_capsule(surface, color, pt(pose.r_elbow), pt(pose.r_hand), max(5, thin - 1))
    _draw_thick_capsule(surface, color, pt(pose.hips), pt(pose.r_knee), thick)
    _draw_thick_capsule(surface, color, pt(pose.r_knee), pt(pose.r_foot), thin)

    # Spine & shoulders
    _draw_thick_capsule(surface, color, pt(pose.hips), pt(pose.chest), thick + 2)
    _draw_thick_capsule(surface, color, pt(pose.chest), pt(pose.neck), thin)
    _draw_thick_capsule(surface, color, pt(pose.l_shoulder), pt(pose.r_shoulder), thin)

    # Front limbs
    _draw_thick_capsule(surface, color, pt(pose.hips), pt(pose.l_knee), thick)
    _draw_thick_capsule(surface, color, pt(pose.l_knee), pt(pose.l_foot), thin)
    _draw_thick_capsule(surface, color, pt(pose.l_shoulder), pt(pose.l_elbow), thin)
    _draw_thick_capsule(surface, color, pt(pose.l_elbow), pt(pose.l_hand), max(5, thin - 1))

    # Head
    hx, hy = int(round(pose.head[0] + ox)), int(round(pose.head[1] + oy))
    pygame.draw.circle(surface, color, (hx, hy), int(round(pose.head_radius + limb_scale * 0.5)))


class ArenaRenderer:
    """Shadow Fight visual renderer with backdrop moon, floor reflection, and sparks."""

    def __init__(self, screen: Optional[pygame.Surface] = None) -> None:
        if not pygame.get_init():
            pygame.init()
        self.owns_display = screen is None
        if screen is not None:
            self.screen = screen
        else:
            self.screen = pygame.display.set_mode((ARENA_WIDTH, ARENA_HEIGHT))
            pygame.display.set_caption("NeuraArena.gme v2 — Shadow Fight Edition")

        self.clock = pygame.time.Clock()
        self.font_large = pygame.font.SysFont("impact", 42)
        self.font_med = pygame.font.SysFont("consolas", 20, bold=True)
        self.font_small = pygame.font.SysFont("consolas", 14, bold=True)
        self.font_tiny = pygame.font.SysFont("consolas", 12)

        self._backdrop = self._build_backdrop()
        self._reflection_surface = pygame.Surface((ARENA_WIDTH, ARENA_HEIGHT - GROUND_Y), pygame.SRCALPHA)
        self._fx_surface = pygame.Surface((ARENA_WIDTH, ARENA_HEIGHT), pygame.SRCALPHA)

        self._p1_trail_hp: float = float(MAX_HP)
        self._p2_trail_hp: float = float(MAX_HP)
        self._sparks: list[SparkParticle] = []
        self._rng = random.Random(42)

    def _build_backdrop(self) -> pygame.Surface:
        """Pre-render dark moody gradient sky + large soft Shadow-Fight moon."""
        surf = pygame.Surface((ARENA_WIDTH, ARENA_HEIGHT))
        for y in range(GROUND_Y):
            t = y / float(GROUND_Y)
            r = int(BG_TOP[0] + (BG_BOTTOM[0] - BG_TOP[0]) * t)
            g = int(BG_TOP[1] + (BG_BOTTOM[1] - BG_TOP[1]) * t)
            b = int(BG_TOP[2] + (BG_BOTTOM[2] - BG_TOP[2]) * t)
            pygame.draw.line(surf, (r, g, b), (0, y), (ARENA_WIDTH, y))

        # Soft glowing spotlight / moon behind fighters
        moon_surf = pygame.Surface((460, 460), pygame.SRCALPHA)
        cx, cy = 230, 230
        for rad in range(215, 30, -6):
            alpha = int(16 * (1.0 - rad / 215.0) ** 1.4) + 2
            pygame.draw.circle(moon_surf, (135, 175, 215, alpha), (cx, cy), rad)
        pygame.draw.circle(moon_surf, (195, 220, 245, 38), (cx, cy), 118)
        surf.blit(moon_surf, (ARENA_WIDTH // 2 - cx, 265 - cy))

        # Dark floor plane
        pygame.draw.rect(surf, FLOOR_TOP, (0, GROUND_Y, ARENA_WIDTH, ARENA_HEIGHT - GROUND_Y))
        pygame.draw.line(surf, FLOOR_LINE, (0, GROUND_Y), (ARENA_WIDTH, GROUND_Y), 3)
        return surf

    def reset_hud(self) -> None:
        self._p1_trail_hp = float(MAX_HP)
        self._p2_trail_hp = float(MAX_HP)
        self._sparks.clear()

    def spawn_sparks(self, sparks: list[tuple[float, float, str]]) -> None:
        """Convert arena spark events into short-lived particles."""
        for sx, sy, tag in sparks:
            if tag == "parry":
                color, count, spd = PARRY_COLOR, 16, 6.5
            elif tag == "heavy":
                color, count, spd = WHITE, 14, 6.0
            elif tag == "blast":
                color, count, spd = BLAST_COLOR, 12, 5.5
            elif tag == "block":
                color, count, spd = SHIELD_COLOR, 8, 4.0
            else:
                color, count, spd = (255, 230, 140), 10, 4.8

            for _ in range(count):
                ang = self._rng.uniform(0, math.tau)
                vel = self._rng.uniform(1.2, spd)
                life = self._rng.randint(10, 20)
                self._sparks.append(
                    SparkParticle(
                        x=sx,
                        y=sy,
                        vx=math.cos(ang) * vel,
                        vy=math.sin(ang) * vel - 1.2,
                        life=life,
                        max_life=life,
                        color=color,
                        size=self._rng.uniform(2.0, 4.2),
                    )
                )

    def _update_and_draw_sparks(self, surface: pygame.Surface, ox: int, oy: int) -> None:
        alive: list[SparkParticle] = []
        for sp in self._sparks:
            sp.x += sp.vx
            sp.y += sp.vy
            sp.vy += 0.25
            sp.life -= 1
            if sp.life > 0:
                alpha = int(255 * (sp.life / sp.max_life))
                rad = max(1, int(round(sp.size * (sp.life / sp.max_life))))
                pygame.draw.circle(
                    surface,
                    (*sp.color, alpha),
                    (int(round(sp.x + ox)), int(round(sp.y + oy))),
                    rad,
                )
                alive.append(sp)
        self._sparks = alive

    def _draw_stickman_with_effects(
        self,
        f: FighterState,
        pose: SkeletonPose,
        silhouette_color: tuple[int, int, int],
        glow_color: tuple[int, int, int],
        ox: int,
        oy: int,
    ) -> None:
        # Dash motion-blur afterimage trail
        if f.dash_trail:
            for idx, (tx, ty) in enumerate(f.dash_trail):
                alpha = int(28 + 25 * idx)
                ghost_state = FighterState(x=tx, y=ty, facing=f.facing, dash_frames=1)
                ghost_pose = compute_skeleton(ghost_state, frame_count=0)
                _draw_skeleton(self._fx_surface, ghost_pose, (*glow_color, alpha), limb_scale=0, ox=ox, oy=oy)

        # Shadow Fight glow outline + dark silhouette core
        if f.hit_flash_frames > 0:
            _draw_skeleton(self.screen, pose, WHITE, limb_scale=4, ox=ox, oy=oy)
            _draw_skeleton(self.screen, pose, WHITE, limb_scale=0, ox=ox, oy=oy)
        else:
            _draw_skeleton(self.screen, pose, glow_color, limb_scale=4, ox=ox, oy=oy)
            _draw_skeleton(self.screen, pose, silhouette_color, limb_scale=0, ox=ox, oy=oy)

        # Floor reflection (mirrored vertically around GROUND_Y with low alpha)
        ref_pose = SkeletonPose(
            anim_name=pose.anim_name,
            head=(pose.head[0], 2 * GROUND_Y - pose.head[1] - GROUND_Y),
            head_radius=pose.head_radius,
            neck=(pose.neck[0], 2 * GROUND_Y - pose.neck[1] - GROUND_Y),
            chest=(pose.chest[0], 2 * GROUND_Y - pose.chest[1] - GROUND_Y),
            hips=(pose.hips[0], 2 * GROUND_Y - pose.hips[1] - GROUND_Y),
            l_shoulder=(pose.l_shoulder[0], 2 * GROUND_Y - pose.l_shoulder[1] - GROUND_Y),
            r_shoulder=(pose.r_shoulder[0], 2 * GROUND_Y - pose.r_shoulder[1] - GROUND_Y),
            l_elbow=(pose.l_elbow[0], 2 * GROUND_Y - pose.l_elbow[1] - GROUND_Y),
            r_elbow=(pose.r_elbow[0], 2 * GROUND_Y - pose.r_elbow[1] - GROUND_Y),
            l_hand=(pose.l_hand[0], 2 * GROUND_Y - pose.l_hand[1] - GROUND_Y),
            r_hand=(pose.r_hand[0], 2 * GROUND_Y - pose.r_hand[1] - GROUND_Y),
            l_knee=(pose.l_knee[0], 2 * GROUND_Y - pose.l_knee[1] - GROUND_Y),
            r_knee=(pose.r_knee[0], 2 * GROUND_Y - pose.r_knee[1] - GROUND_Y),
            l_foot=(pose.l_foot[0], 2 * GROUND_Y - pose.l_foot[1] - GROUND_Y),
            r_foot=(pose.r_foot[0], 2 * GROUND_Y - pose.r_foot[1] - GROUND_Y),
        )
        _draw_skeleton(self._reflection_surface, ref_pose, (*glow_color, 36), limb_scale=1, ox=ox, oy=0)

        # Attack slash arc / Ultimate aura
        if f.attacking and f.attack_type in MOVE_SPECS:
            spec = MOVE_SPECS[f.attack_type]
            if f.is_attack_active():
                reach = spec.attack_range
                arc_color = METER_READY_COLOR if f.attack_type == ACTION_ULTIMATE else glow_color
                arc_w = reach
                arc_h = 34 if spec.is_low else (66 if f.attack_type == ACTION_ULTIMATE else 48)
                arc_x = int(f.x + ox) if f.facing >= 0 else int(f.x - reach + ox)
                arc_y = int((f.y - 36 if spec.is_low else f.y - 78) + oy)
                arc_rect = pygame.Rect(arc_x, arc_y, arc_w, arc_h)
                sa = -0.85 if f.facing >= 0 else math.pi - 0.85
                ea = 0.85 if f.facing >= 0 else math.pi + 0.85
                pygame.draw.arc(self.screen, arc_color, arc_rect, sa, ea, 6 if f.attack_type in (ACTION_HEAVY, ACTION_ULTIMATE) else 4)

        # Block / Parry shield arc
        if f.blocking:
            shield_h = 54 if f.crouching else 76
            shield_y = f.y - shield_h - 4 + oy
            shield_x = f.x + (16 if f.facing >= 0 else -42) + ox
            shield_rect = pygame.Rect(int(shield_x), int(shield_y), 26, shield_h)
            sa = -math.pi / 2 if f.facing >= 0 else math.pi / 2
            ea = math.pi / 2 if f.facing >= 0 else 3 * math.pi / 2
            col = PARRY_COLOR if f.parry_flash_frames > 0 else SHIELD_COLOR
            pygame.draw.arc(self.screen, col, shield_rect, sa, ea, 5 if f.parry_flash_frames > 0 else 3)

    def _draw_projectiles(self, arena: Arena, ox: int, oy: int) -> None:
        for proj in arena.projectiles:
            if not proj.active:
                continue
            px = int(round(proj.x + ox))
            py = int(round(proj.y + oy))
            core_col = P1_GLOW if proj.owner == 1 else P2_GLOW
            pygame.draw.circle(self._fx_surface, (*BLAST_COLOR, 75), (px, py), 22)
            pygame.draw.circle(self._fx_surface, (*core_col, 150), (px, py), 14)
            pygame.draw.circle(self.screen, WHITE, (px, py), 8)
            tail_x = int(round(px - (18 if proj.vx > 0 else -18)))
            pygame.draw.line(self._fx_surface, (*core_col, 120), (tail_x, py), (px, py), 6)

    def _draw_fighter_hud_block(
        self,
        f: FighterState,
        trail_hp: float,
        label: str,
        wins: int,
        x: int,
        bar_w: int,
        align_right: bool,
        accent_color: tuple[int, int, int],
        frame_count: int,
    ) -> None:
        hp_y, hp_h = 22, 20
        stam_y, stam_h = 46, 8
        meter_y, meter_h = 58, 8

        # HP bar with white trailing damage
        pygame.draw.rect(self.screen, BAR_BG, (x, hp_y, bar_w, hp_h), border_radius=4)
        trail_w = int(bar_w * max(0.0, trail_hp) / MAX_HP)
        hp_w = int(bar_w * max(0, f.hp) / MAX_HP)
        if align_right:
            if trail_w > 0:
                pygame.draw.rect(self.screen, WHITE, (x + bar_w - trail_w, hp_y, trail_w, hp_h), border_radius=4)
            if hp_w > 0:
                pygame.draw.rect(self.screen, accent_color, (x + bar_w - hp_w, hp_y, hp_w, hp_h), border_radius=4)
        else:
            if trail_w > 0:
                pygame.draw.rect(self.screen, WHITE, (x, hp_y, trail_w, hp_h), border_radius=4)
            if hp_w > 0:
                pygame.draw.rect(self.screen, accent_color, (x, hp_y, hp_w, hp_h), border_radius=4)
        pygame.draw.rect(self.screen, WHITE, (x, hp_y, bar_w, hp_h), width=2, border_radius=4)

        # Stamina bar below HP
        pygame.draw.rect(self.screen, BAR_BG, (x, stam_y, bar_w, stam_h), border_radius=3)
        stam_w = int(bar_w * max(0.0, f.stamina) / MAX_STAMINA)
        stam_col = EXHAUSTED_COLOR if f.exhausted else STAMINA_COLOR
        if stam_w > 0:
            sx = x + bar_w - stam_w if align_right else x
            pygame.draw.rect(self.screen, stam_col, (sx, stam_y, stam_w, stam_h), border_radius=3)

        # Meter bar below Stamina (glows gold when Ultimate ready)
        pygame.draw.rect(self.screen, BAR_BG, (x, meter_y, bar_w, meter_h), border_radius=3)
        meter_w = int(bar_w * max(0.0, f.meter) / MAX_METER)
        ult_ready = f.meter >= MAX_METER
        pulse = 0.65 + 0.35 * math.sin(frame_count * 0.25)
        m_col = (
            (int(250 * pulse), int(204 * pulse), 21)
            if ult_ready
            else METER_COLOR
        )
        if meter_w > 0:
            mx = x + bar_w - meter_w if align_right else x
            pygame.draw.rect(self.screen, m_col, (mx, meter_y, meter_w, meter_h), border_radius=3)

        # Name + HP + Ultimate Ready / Exhausted + Win Pips
        hp_txt = f"{label} [{f.hp}]" if not align_right else f"[{f.hp}] {label}"
        if f.infinite_hp:
            hp_txt = f"{label} [INF]" if not align_right else f"[INF] {label}"
        name_surf = self.font_small.render(hp_txt, True, accent_color)
        nx = x + bar_w - name_surf.get_width() if align_right else x
        self.screen.blit(name_surf, (nx, 4))

        for i in range(min(5, wins)):
            px = (x + 14 + i * 13) if not align_right else (x + bar_w - 14 - i * 13)
            pygame.draw.circle(self.screen, accent_color, (px, 76), 4)

        if ult_ready and not align_right:
            ult_surf = self.font_tiny.render("ULTIMATE READY — press I", True, METER_READY_COLOR)
            self.screen.blit(ult_surf, (x + 90, 70))
        elif ult_ready and align_right:
            ult_surf = self.font_tiny.render("ULTIMATE READY", True, METER_READY_COLOR)
            self.screen.blit(ult_surf, (x + bar_w - 90 - ult_surf.get_width(), 70))
        elif f.exhausted:
            ex_surf = self.font_tiny.render("EXHAUSTED", True, EXHAUSTED_COLOR)
            ex_x = x + bar_w - 90 - ex_surf.get_width() if align_right else x + 90
            self.screen.blit(ex_surf, (ex_x, 70))

        # Combo counter
        if f.combo_count >= 2 and f.combo_display_frames > 0:
            combo_surf = self.font_med.render(f"{f.combo_count} HITS!", True, METER_READY_COLOR)
            cx = x + bar_w - combo_surf.get_width() if align_right else x
            self.screen.blit(combo_surf, (cx, 94))

    def _draw_hud(
        self,
        arena: Arena,
        p1_label: str,
        p2_label: str,
        mode_label: str,
        difficulty_label: str,
        controls_hint: str,
    ) -> None:
        self._p1_trail_hp += (arena.p1.hp - self._p1_trail_hp) * 0.12
        self._p2_trail_hp += (arena.p2.hp - self._p2_trail_hp) * 0.12

        bar_w = 340
        self._draw_fighter_hud_block(
            arena.p1, self._p1_trail_hp, p1_label, arena.p1_wins, 28, bar_w, False, P1_GLOW, arena.frame_count
        )
        self._draw_fighter_hud_block(
            arena.p2, self._p2_trail_hp, p2_label, arena.p2_wins, ARENA_WIDTH - 28 - bar_w, bar_w, True, P2_GLOW, arena.frame_count
        )

        # Center timer + mode/difficulty badge
        remaining_sec = max(0, math.ceil((ROUND_MAX_FRAMES - arena.frame_count) / FPS))
        timer_surf = self.font_large.render(f"{remaining_sec:02d}", True, WHITE)
        self.screen.blit(timer_surf, (ARENA_WIDTH // 2 - timer_surf.get_width() // 2, 10))

        mode_str = f"{mode_label} | {difficulty_label}" if difficulty_label else mode_label
        mode_surf = self.font_tiny.render(mode_str, True, MUTED_TEXT)
        self.screen.blit(mode_surf, (ARENA_WIDTH // 2 - mode_surf.get_width() // 2, 60))

        hint_surf = self.font_tiny.render(controls_hint, True, MUTED_TEXT)
        self.screen.blit(
            hint_surf, (ARENA_WIDTH // 2 - hint_surf.get_width() // 2, ARENA_HEIGHT - 22)
        )

    def draw(
        self,
        arena: Arena,
        p1_label: str = "SHADOW",
        p2_label: str = "BOT",
        mode_label: str = "ARENA",
        difficulty_label: str = "",
        controls_hint: str = "A/D Move | W Jump | S Block | J Light | K Heavy | L Sweep | Shift Dash | U Blast | I Ult",
        banner_title: Optional[str] = None,
        banner_sub: Optional[str] = None,
        flip_display: bool = True,
    ) -> None:
        """Render complete Shadow Fight scene."""
        ox, oy = 0, 0
        if arena.screen_shake_frames > 0:
            ox = self._rng.randint(-5, 5)
            oy = self._rng.randint(-4, 4)

        self.screen.blit(self._backdrop, (0, 0))
        self._reflection_surface.fill((0, 0, 0, 0))
        self._fx_surface.fill((0, 0, 0, 0))

        p1_pose = compute_skeleton(
            arena.p1,
            frame_count=arena.frame_count,
            is_ko=(arena.round_over and arena.p1.hp <= 0),
            is_winner=(arena.round_over and arena.winner == 1),
        )
        p2_pose = compute_skeleton(
            arena.p2,
            frame_count=arena.frame_count,
            is_ko=(arena.round_over and arena.p2.hp <= 0),
            is_winner=(arena.round_over and arena.winner == 2),
        )

        self._draw_stickman_with_effects(arena.p1, p1_pose, P1_SILHOUETTE, P1_GLOW, ox, oy)
        self._draw_stickman_with_effects(arena.p2, p2_pose, P2_SILHOUETTE, P2_GLOW, ox, oy)
        self.screen.blit(self._reflection_surface, (0, GROUND_Y))

        self._draw_projectiles(arena, ox, oy)
        self._update_and_draw_sparks(self._fx_surface, ox, oy)
        self.screen.blit(self._fx_surface, (0, 0))

        if arena.screen_flash_frames > 0:
            flash = pygame.Surface((ARENA_WIDTH, ARENA_HEIGHT), pygame.SRCALPHA)
            flash.fill((255, 250, 220, int(18 * arena.screen_flash_frames)))
            self.screen.blit(flash, (0, 0))

        self._draw_hud(arena, p1_label, p2_label, mode_label, difficulty_label, controls_hint)

        if banner_title:
            overlay = pygame.Surface((ARENA_WIDTH, 128), pygame.SRCALPHA)
            overlay.fill((8, 12, 18, 210))
            self.screen.blit(overlay, (0, ARENA_HEIGHT // 2 - 64))
            title_surf = self.font_large.render(banner_title, True, WHITE)
            self.screen.blit(
                title_surf,
                (ARENA_WIDTH // 2 - title_surf.get_width() // 2, ARENA_HEIGHT // 2 - 46),
            )
            if banner_sub:
                sub_surf = self.font_med.render(banner_sub, True, P1_GLOW)
                self.screen.blit(
                    sub_surf,
                    (ARENA_WIDTH // 2 - sub_surf.get_width() // 2, ARENA_HEIGHT // 2 + 12),
                )

        if flip_display:
            pygame.display.flip()

    def close(self) -> None:
        if self.owns_display and pygame.get_init():
            pygame.quit()


def run_match_loop(
    screen: pygame.Surface,
    p1_controller: Callable[[Arena, pygame.key.ScancodeWrapper], tuple[int, int, bool]],
    p2_controller: Callable[[Arena, pygame.key.ScancodeWrapper], tuple[int, int, bool]],
    p1_label: str,
    p2_label: str,
    mode_label: str,
    difficulty_label: str,
    controls_hint: str,
    auto_rematch: bool = False,
    p2_infinite_hp: bool = False,
    on_round_reset: Optional[Callable[[], None]] = None,
    on_key_down: Optional[Callable[[int, Arena], Optional[str]]] = None,
    max_duration_sec: Optional[float] = None,
) -> None:
    """Shared 60-FPS interactive match loop with slow-motion KO and spark effects."""
    renderer = ArenaRenderer(screen=screen)
    arena = Arena()
    arena.reset_round(increment_round=False, p2_infinite_hp=p2_infinite_hp)
    if on_round_reset:
        on_round_reset()
    renderer.reset_hud()

    intro_frames = FPS
    auto_rematch_frames = 0
    ko_slowmo_display_frames = 0
    elapsed_frames = 0
    dynamic_diff_label = difficulty_label

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return
                if arena.round_over and event.key == pygame.K_r:
                    arena.reset_round(p2_infinite_hp=p2_infinite_hp)
                    if on_round_reset:
                        on_round_reset()
                    renderer.reset_hud()
                    intro_frames = FPS
                    ko_slowmo_display_frames = 0
                if on_key_down is not None:
                    updated_label = on_key_down(event.key, arena)
                    if updated_label is not None:
                        dynamic_diff_label = updated_label

        keys = pygame.key.get_pressed()

        if intro_frames > 0:
            intro_frames -= 1
            banner_title = f"ROUND {arena.round_number} — FIGHT!"
            banner_sub = None
        elif not arena.round_over:
            a1, d1, cb1 = p1_controller(arena, keys)
            a2, d2, cb2 = p2_controller(arena, keys)
            events = arena.step(
                a1, a2, p1_dash_dir=d1, p2_dash_dir=d2,
                p1_force_crouch_block=cb1, p2_force_crouch_block=cb2,
            )
            if events["sparks"]:
                renderer.spawn_sparks(events["sparks"])
            banner_title = None
            banner_sub = None
            if arena.round_over:
                ko_slowmo_display_frames = 36  # 0.6s dramatic slow-mo finish
                auto_rematch_frames = 90
        else:
            if ko_slowmo_display_frames > 0:
                ko_slowmo_display_frames -= 1
                banner_title = arena.end_reason
                banner_sub = None
            else:
                if arena.winner == 1:
                    win_str = f"{p1_label} WINS!"
                elif arena.winner == 2:
                    win_str = f"{p2_label} WINS!"
                else:
                    win_str = "DRAW!"
                banner_title = f"{arena.end_reason} — {win_str}"
                if auto_rematch:
                    banner_sub = "Next round starting..."
                    auto_rematch_frames -= 1
                    if auto_rematch_frames <= 0:
                        arena.reset_round(p2_infinite_hp=p2_infinite_hp)
                        if on_round_reset:
                            on_round_reset()
                        renderer.reset_hud()
                        intro_frames = FPS
                else:
                    banner_sub = "Press [R] for Rematch  |  [Esc] for Menu"

        renderer.draw(
            arena,
            p1_label=p1_label,
            p2_label=p2_label,
            mode_label=mode_label,
            difficulty_label=dynamic_diff_label,
            controls_hint=controls_hint,
            banner_title=banner_title,
            banner_sub=banner_sub,
        )

        # 0.3x slow-motion (18 FPS) during KO slow-mo or Ultimate impact
        if ko_slowmo_display_frames > 0 or arena.slowmo_frames > 0:
            renderer.clock.tick(int(FPS * 0.3))
        else:
            renderer.clock.tick(FPS)

        elapsed_frames += 1
        if max_duration_sec is not None and elapsed_frames >= int(max_duration_sec * FPS):
            return


def play_vs_bot(screen: pygame.Surface, max_duration_sec: Optional[float] = None) -> None:
    """Launch Human vs ScriptedBot v2 match."""
    bot = ScriptedBot(player_id=2)
    reader = HumanInputReader()

    def on_key(key: int, _arena: Arena) -> Optional[str]:
        reader.handle_keydown(key)
        return None

    run_match_loop(
        screen=screen,
        p1_controller=lambda _arena, keys: reader.read(keys),
        p2_controller=lambda arena, _keys: (bot.act(arena), 0, False),
        p1_label="SHADOW",
        p2_label="SCRIPTED BOT",
        mode_label="VS SCRIPTED BOT",
        difficulty_label="STANDARD",
        controls_hint="A/D Move | W Jump | S Block | J Light | K Heavy | L Sweep | Shift Dash | U Blast | I Ult | Esc Menu",
        on_round_reset=bot.reset,
        on_key_down=on_key,
        max_duration_sec=max_duration_sec,
    )


def play_training_dummy(screen: pygame.Surface, max_duration_sec: Optional[float] = None) -> None:
    """Launch Training Dummy mode (bot stands still, [T] toggles Infinite HP)."""
    reader = HumanInputReader()
    inf_state = {"enabled": True}

    def on_key(key: int, arena: Arena) -> Optional[str]:
        reader.handle_keydown(key)
        if key == pygame.K_t:
            inf_state["enabled"] = not inf_state["enabled"]
            arena.p2.infinite_hp = inf_state["enabled"]
            if inf_state["enabled"]:
                arena.p2.hp = MAX_HP
            return "INF HP: ON" if inf_state["enabled"] else "INF HP: OFF"
        return None

    run_match_loop(
        screen=screen,
        p1_controller=lambda _arena, keys: reader.read(keys),
        p2_controller=lambda _arena, _keys: (ACTION_IDLE, 0, False),
        p1_label="SHADOW",
        p2_label="DUMMY",
        mode_label="TRAINING DOJO",
        difficulty_label="INF HP: ON",
        controls_hint="Practice Combos! [T] Toggle Inf HP | J-J-K Combo | L Sweep | Shift Dash | U Blast | I Ult | Esc Menu",
        p2_infinite_hp=True,
        on_key_down=on_key,
        max_duration_sec=max_duration_sec,
    )
