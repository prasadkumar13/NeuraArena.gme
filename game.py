"""Pygame rendering and human input handling for NeuraArena.gme."""

from __future__ import annotations

import math
import random
from typing import Callable, Optional

import pygame

from arena import (
    ACTION_BLOCK,
    ACTION_HEAVY_ATTACK,
    ACTION_IDLE,
    ACTION_JUMP,
    ACTION_LEFT,
    ACTION_LIGHT_ATTACK,
    ACTION_RIGHT,
    ARENA_HEIGHT,
    ARENA_WIDTH,
    ATTACK_SPECS,
    FIGHTER_HEIGHT,
    FIGHTER_WIDTH,
    FPS,
    GROUND_Y,
    MAX_HP,
    ROUND_MAX_FRAMES,
    Arena,
    FighterState,
)
from bot import ScriptedBot

# Palette
BG_COLOR = (14, 22, 28)          # #0E161C
GRID_COLOR = (24, 36, 46)
FLOOR_COLOR = (48, 68, 84)
FLOOR_FILL = (10, 16, 21)

P1_BODY = (32, 46, 54)
P1_ACCENT = (166, 255, 0)        # #A6FF00 acid lime
P2_BODY = (52, 32, 38)
P2_ACCENT = (255, 59, 48)        # #FF3B30 crimson

WHITE = (245, 248, 250)
MUTED_TEXT = (148, 163, 184)
BAR_BG = (30, 41, 59)
BAR_TRAIL = (250, 204, 21)
SHIELD_COLOR = (96, 165, 250)


def read_human_action(keys: pygame.key.ScancodeWrapper) -> int:
    """Map current keyboard state to one shared Arena action."""
    if keys[pygame.K_s] or keys[pygame.K_DOWN]:
        return ACTION_BLOCK
    if keys[pygame.K_k] or keys[pygame.K_KP2] or keys[pygame.K_x]:
        return ACTION_HEAVY_ATTACK
    if keys[pygame.K_j] or keys[pygame.K_KP1] or keys[pygame.K_z]:
        return ACTION_LIGHT_ATTACK
    if keys[pygame.K_w] or keys[pygame.K_UP] or keys[pygame.K_SPACE]:
        return ACTION_JUMP

    left = keys[pygame.K_a] or keys[pygame.K_LEFT]
    right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
    if left and not right:
        return ACTION_LEFT
    if right and not left:
        return ACTION_RIGHT
    return ACTION_IDLE


class ArenaRenderer:
    """Stateless-per-frame pygame renderer for an Arena instance."""

    def __init__(self, screen: Optional[pygame.Surface] = None) -> None:
        if not pygame.get_init():
            pygame.init()
        self.owns_display = screen is None
        if screen is not None:
            self.screen = screen
        else:
            self.screen = pygame.display.set_mode((ARENA_WIDTH, ARENA_HEIGHT))
            pygame.display.set_caption("NeuraArena.gme")

        self.clock = pygame.time.Clock()
        self.font_large = pygame.font.SysFont("consolas", 40, bold=True)
        self.font_med = pygame.font.SysFont("consolas", 22, bold=True)
        self.font_small = pygame.font.SysFont("consolas", 15)
        self.font_tiny = pygame.font.SysFont("consolas", 13)

        self._p1_trail_hp: float = float(MAX_HP)
        self._p2_trail_hp: float = float(MAX_HP)
        self._shake_rng = random.Random(42)

    def reset_hud(self) -> None:
        """Reset smooth trailing health indicators for a fresh round."""
        self._p1_trail_hp = float(MAX_HP)
        self._p2_trail_hp = float(MAX_HP)

    def _draw_background(self, surface: pygame.Surface, ox: int, oy: int) -> None:
        surface.fill(BG_COLOR)
        # Subtle grid lines
        for gx in range(0, ARENA_WIDTH + 1, 60):
            pygame.draw.line(surface, GRID_COLOR, (gx + ox, 0), (gx + ox, GROUND_Y + oy), 1)
        for gy in range(60, GROUND_Y, 60):
            pygame.draw.line(surface, GRID_COLOR, (0, gy + oy), (ARENA_WIDTH, gy + oy), 1)

        # Arena floor
        pygame.draw.rect(
            surface,
            FLOOR_FILL,
            (0, GROUND_Y + oy, ARENA_WIDTH, ARENA_HEIGHT - GROUND_Y + abs(oy) + 10),
        )
        pygame.draw.line(
            surface,
            FLOOR_COLOR,
            (0, GROUND_Y + oy),
            (ARENA_WIDTH, GROUND_Y + oy),
            3,
        )

    def _draw_fighter(
        self,
        surface: pygame.Surface,
        fighter: FighterState,
        body_color: tuple[int, int, int],
        accent_color: tuple[int, int, int],
        ox: int,
        oy: int,
    ) -> None:
        rect = pygame.Rect(
            int(round(fighter.x - FIGHTER_WIDTH / 2 + ox)),
            int(round(fighter.y - FIGHTER_HEIGHT + oy)),
            FIGHTER_WIDTH,
            FIGHTER_HEIGHT,
        )

        fill = WHITE if fighter.hit_flash_frames > 0 else body_color
        outline = WHITE if fighter.hit_flash_frames > 0 else accent_color

        pygame.draw.rect(surface, fill, rect, border_radius=8)
        pygame.draw.rect(surface, outline, rect, width=3, border_radius=8)

        # Visor / facing indicator stripe near upper body
        visor_w = 18
        visor_h = 8
        if fighter.facing >= 0:
            visor_x = rect.right - visor_w - 5
        else:
            visor_x = rect.left + 5
        visor_rect = pygame.Rect(visor_x, rect.top + 16, visor_w, visor_h)
        pygame.draw.rect(surface, accent_color, visor_rect, border_radius=3)

        # Block shield arc in front of fighter
        if fighter.blocking:
            shield_rect = pygame.Rect(
                rect.centerx - 36 if fighter.facing < 0 else rect.centerx - 12,
                rect.top + 8,
                48,
                FIGHTER_HEIGHT - 16,
            )
            start_angle = -math.pi / 2 if fighter.facing >= 0 else math.pi / 2
            end_angle = math.pi / 2 if fighter.facing >= 0 else 3 * math.pi / 2
            pygame.draw.arc(surface, SHIELD_COLOR, shield_rect, start_angle, end_angle, 4)

        # Attack swing arc flash
        if fighter.attacking and fighter.attack_type in ATTACK_SPECS:
            spec = ATTACK_SPECS[fighter.attack_type]
            is_active = fighter.is_attack_active()
            is_heavy = spec.damage >= 13
            arc_color = (255, 220, 90) if is_heavy else accent_color
            reach = spec.attack_range
            arc_w = reach
            arc_h = 54 if is_heavy else 42
            arc_x = int(fighter.x + ox) if fighter.facing >= 0 else int(fighter.x - reach + ox)
            arc_y = int(fighter.y - FIGHTER_HEIGHT + 22 + oy)
            arc_rect = pygame.Rect(arc_x, arc_y, arc_w, arc_h)

            if is_active:
                start_a = -0.9 if fighter.facing >= 0 else math.pi - 0.9
                end_a = 0.9 if fighter.facing >= 0 else math.pi + 0.9
                pygame.draw.arc(surface, arc_color, arc_rect, start_a, end_a, 6 if is_heavy else 4)
            elif fighter.attack_frame <= spec.startup:
                # Subtle windup indicator during startup
                wind_x = int(fighter.x + (14 * fighter.facing) + ox)
                wind_y = int(fighter.y - FIGHTER_HEIGHT + 36 + oy)
                pygame.draw.circle(surface, arc_color, (wind_x, wind_y), 5 if is_heavy else 3)

    def _draw_hud(
        self,
        surface: pygame.Surface,
        arena: Arena,
        p1_label: str,
        p2_label: str,
        mode_label: str,
        difficulty_label: str,
        controls_hint: str,
    ) -> None:
        # Smoothly decay trailing health bars
        self._p1_trail_hp += (arena.p1.hp - self._p1_trail_hp) * 0.14
        self._p2_trail_hp += (arena.p2.hp - self._p2_trail_hp) * 0.14

        bar_w = 340
        bar_h = 22
        top_y = 26
        p1_x = 32
        p2_x = ARENA_WIDTH - 32 - bar_w

        # Player 1 bar (drains right-to-left toward left edge)
        pygame.draw.rect(surface, BAR_BG, (p1_x, top_y, bar_w, bar_h), border_radius=5)
        trail_w1 = int(bar_w * max(0.0, self._p1_trail_hp) / MAX_HP)
        hp_w1 = int(bar_w * max(0, arena.p1.hp) / MAX_HP)
        if trail_w1 > 0:
            pygame.draw.rect(surface, BAR_TRAIL, (p1_x, top_y, trail_w1, bar_h), border_radius=5)
        if hp_w1 > 0:
            pygame.draw.rect(surface, P1_ACCENT, (p1_x, top_y, hp_w1, bar_h), border_radius=5)
        pygame.draw.rect(surface, WHITE, (p1_x, top_y, bar_w, bar_h), width=2, border_radius=5)

        # Player 2 bar (drains left-to-right toward right edge)
        pygame.draw.rect(surface, BAR_BG, (p2_x, top_y, bar_w, bar_h), border_radius=5)
        trail_w2 = int(bar_w * max(0.0, self._p2_trail_hp) / MAX_HP)
        hp_w2 = int(bar_w * max(0, arena.p2.hp) / MAX_HP)
        if trail_w2 > 0:
            pygame.draw.rect(
                surface, BAR_TRAIL, (p2_x + (bar_w - trail_w2), top_y, trail_w2, bar_h), border_radius=5
            )
        if hp_w2 > 0:
            pygame.draw.rect(
                surface, P2_ACCENT, (p2_x + (bar_w - hp_w2), top_y, hp_w2, bar_h), border_radius=5
            )
        pygame.draw.rect(surface, WHITE, (p2_x, top_y, bar_w, bar_h), width=2, border_radius=5)

        # Labels + win pips
        lbl1 = self.font_small.render(f"{p1_label}  [{arena.p1.hp}]", True, P1_ACCENT)
        lbl2 = self.font_small.render(f"[{arena.p2.hp}]  {p2_label}", True, P2_ACCENT)
        surface.blit(lbl1, (p1_x, top_y + bar_h + 6))
        surface.blit(lbl2, (p2_x + bar_w - lbl2.get_width(), top_y + bar_h + 6))

        # Win score pips (show up to 5 pips + numeric count if higher)
        pips_text_1 = self.font_small.render(f"WINS: {arena.p1_wins}", True, WHITE)
        pips_text_2 = self.font_small.render(f"WINS: {arena.p2_wins}", True, WHITE)
        surface.blit(pips_text_1, (p1_x, 6))
        surface.blit(pips_text_2, (p2_x + bar_w - pips_text_2.get_width(), 6))

        for i in range(min(5, arena.p1_wins)):
            pygame.draw.circle(surface, P1_ACCENT, (p1_x + 88 + i * 14, 14), 4)
        for i in range(min(5, arena.p2_wins)):
            pygame.draw.circle(surface, P2_ACCENT, (p2_x + bar_w - 88 - i * 14, 14), 4)

        # Center timer + mode/difficulty badge
        remaining_sec = max(0, math.ceil((ROUND_MAX_FRAMES - arena.frame_count) / FPS))
        timer_surf = self.font_large.render(f"{remaining_sec:02d}", True, WHITE)
        surface.blit(timer_surf, (ARENA_WIDTH // 2 - timer_surf.get_width() // 2, 14))

        mode_str = f"{mode_label} | {difficulty_label}" if difficulty_label else mode_label
        mode_surf = self.font_tiny.render(mode_str, True, MUTED_TEXT)
        surface.blit(mode_surf, (ARENA_WIDTH // 2 - mode_surf.get_width() // 2, 60))

        # Controls hint at bottom
        hint_surf = self.font_tiny.render(controls_hint, True, MUTED_TEXT)
        surface.blit(
            hint_surf,
            (ARENA_WIDTH // 2 - hint_surf.get_width() // 2, ARENA_HEIGHT - 26),
        )

    def draw(
        self,
        arena: Arena,
        p1_label: str = "PLAYER 1",
        p2_label: str = "PLAYER 2",
        mode_label: str = "ARENA",
        difficulty_label: str = "",
        controls_hint: str = "A/D Move | W Jump | S Block | J Light | K Heavy | Esc Menu",
        banner_title: Optional[str] = None,
        banner_sub: Optional[str] = None,
        flip_display: bool = True,
    ) -> None:
        """Draw full arena frame, HUD, and optional center splash banner."""
        ox, oy = 0, 0
        if arena.screen_shake_frames > 0:
            ox = self._shake_rng.randint(-4, 4)
            oy = self._shake_rng.randint(-3, 3)

        self._draw_background(self.screen, ox, oy)
        self._draw_fighter(self.screen, arena.p1, P1_BODY, P1_ACCENT, ox, oy)
        self._draw_fighter(self.screen, arena.p2, P2_BODY, P2_ACCENT, ox, oy)
        self._draw_hud(
            self.screen,
            arena,
            p1_label,
            p2_label,
            mode_label,
            difficulty_label,
            controls_hint,
        )

        if banner_title:
            overlay = pygame.Surface((ARENA_WIDTH, 124), pygame.SRCALPHA)
            overlay.fill((10, 15, 20, 205))
            self.screen.blit(overlay, (0, ARENA_HEIGHT // 2 - 62))

            title_surf = self.font_large.render(banner_title, True, WHITE)
            self.screen.blit(
                title_surf,
                (ARENA_WIDTH // 2 - title_surf.get_width() // 2, ARENA_HEIGHT // 2 - 44),
            )
            if banner_sub:
                sub_surf = self.font_med.render(banner_sub, True, P1_ACCENT)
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
    p1_controller: Callable[[Arena, pygame.key.ScancodeWrapper], int],
    p2_controller: Callable[[Arena, pygame.key.ScancodeWrapper], int],
    p1_label: str,
    p2_label: str,
    mode_label: str,
    difficulty_label: str,
    controls_hint: str,
    auto_rematch: bool = False,
    on_round_reset: Optional[Callable[[], None]] = None,
    on_key_down: Optional[Callable[[int], Optional[str]]] = None,
    max_duration_sec: Optional[float] = None,
) -> None:
    """Shared interactive 60-FPS match loop for Bot, Trained AI, and Watch modes."""
    renderer = ArenaRenderer(screen=screen)
    arena = Arena()
    if on_round_reset:
        on_round_reset()
    renderer.reset_hud()

    intro_frames = FPS  # 1 second "ROUND N — FIGHT!" splash
    auto_rematch_frames = 0
    elapsed_frames = 0
    dynamic_diff_label = difficulty_label

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return
                if arena.round_over and event.key == pygame.K_r:
                    arena.reset_round()
                    if on_round_reset:
                        on_round_reset()
                    renderer.reset_hud()
                    intro_frames = FPS
                if on_key_down is not None:
                    updated_label = on_key_down(event.key)
                    if updated_label is not None:
                        dynamic_diff_label = updated_label

        keys = pygame.key.get_pressed()

        if intro_frames > 0:
            intro_frames -= 1
            banner_title = f"ROUND {arena.round_number} — FIGHT!"
            banner_sub = None
        elif not arena.round_over:
            act1 = p1_controller(arena, keys)
            act2 = p2_controller(arena, keys)
            arena.step(act1, act2)
            banner_title = None
            banner_sub = None
            if arena.round_over:
                auto_rematch_frames = 90  # 1.5s splash in watch mode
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
                    arena.reset_round()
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
        renderer.clock.tick(FPS)
        elapsed_frames += 1

        if max_duration_sec is not None and elapsed_frames >= int(max_duration_sec * FPS):
            return


def play_vs_bot(screen: pygame.Surface, max_duration_sec: Optional[float] = None) -> None:
    """Launch Human vs Scripted Bot match."""
    bot = ScriptedBot(player_id=2)
    run_match_loop(
        screen=screen,
        p1_controller=lambda _arena, keys: read_human_action(keys),
        p2_controller=lambda arena, _keys: bot.act(arena),
        p1_label="HUMAN",
        p2_label="SCRIPTED BOT",
        mode_label="VS SCRIPTED BOT",
        difficulty_label="STANDARD",
        controls_hint="A/D Move | W Jump | S Block | J Light | K Heavy | R Rematch | Esc Menu",
        auto_rematch=False,
        on_round_reset=bot.reset,
        max_duration_sec=max_duration_sec,
    )
