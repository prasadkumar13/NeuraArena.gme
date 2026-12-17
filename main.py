"""Entry point and main menu for NeuraArena.gme v2 — Shadow Fight Edition."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pygame

from arena import ARENA_HEIGHT, ARENA_WIDTH, FPS
from game import (
    BG_TOP,
    MUTED_TEXT,
    P1_GLOW,
    P2_GLOW,
    WHITE,
    play_training_dummy,
    play_vs_bot,
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "ppo_neuraarena_v2.zip"

DIFFICULTIES = [
    ("easy", "EASY", "40% random actions"),
    ("medium", "MEDIUM", "15% random actions"),
    ("hard", "HARD", "0% random (pure PPO policy)"),
]


def _draw_menu(
    screen: pygame.Surface,
    fonts: dict[str, pygame.font.Font],
    selected_idx: int,
    status_msg: str,
    model_exists: bool,
    difficulty_mode: bool = False,
    diff_idx: int = 1,
) -> list[pygame.Rect]:
    """Render Shadow Fight main menu or difficulty selector."""
    screen.fill(BG_TOP)
    pygame.draw.circle(screen, (22, 34, 48), (ARENA_WIDTH // 2, 270), 190)

    title_surf = fonts["title"].render("NEURAARENA v2", True, P1_GLOW)
    sub_surf = fonts["sub"].render(
        "SHADOW FIGHT EDITION — Stickman RL Arena (PPO + CUDA)", True, MUTED_TEXT
    )
    screen.blit(title_surf, (ARENA_WIDTH // 2 - title_surf.get_width() // 2, 34))
    screen.blit(sub_surf, (ARENA_WIDTH // 2 - sub_surf.get_width() // 2, 92))

    badge_text = (
        "MODEL READY: models/ppo_neuraarena_v2.zip"
        if model_exists
        else "NO TRAINED v2 MODEL YET (run: python train.py)"
    )
    badge_color = P1_GLOW if model_exists else P2_GLOW
    badge_surf = fonts["small"].render(badge_text, True, badge_color)
    screen.blit(badge_surf, (ARENA_WIDTH // 2 - badge_surf.get_width() // 2, 122))

    if not difficulty_mode:
        options = [
            "[1] vs Scripted Bot",
            "[2] vs Trained AI",
            "[3] Watch AI vs Bot",
            "[4] Training Dummy",
            "[5] Quit",
        ]
        active = selected_idx
        header_txt = "SELECT MODE"
    else:
        options = [
            f"[{key[0].upper()}] {label} — {desc}"
            for key, label, desc in DIFFICULTIES
        ] + ["[Esc] Back"]
        active = diff_idx
        header_txt = "SELECT AI DIFFICULTY"

    hdr = fonts["med"].render(header_txt, True, WHITE)
    screen.blit(hdr, (ARENA_WIDTH // 2 - hdr.get_width() // 2, 156))

    rects: list[pygame.Rect] = []
    btn_w, btn_h = 460, 44
    start_y = 194
    for idx, label in enumerate(options):
        rect = pygame.Rect(ARENA_WIDTH // 2 - btn_w // 2, start_y + idx * 54, btn_w, btn_h)
        rects.append(rect)
        is_sel = idx == active
        bg = (28, 46, 58) if is_sel else (16, 25, 34)
        border = P1_GLOW if is_sel else (55, 75, 90)
        pygame.draw.rect(screen, bg, rect, border_radius=8)
        pygame.draw.rect(screen, border, rect, width=2, border_radius=8)
        txt_surf = fonts["med"].render(label, True, WHITE if is_sel else MUTED_TEXT)
        screen.blit(
            txt_surf,
            (rect.centerx - txt_surf.get_width() // 2, rect.centery - txt_surf.get_height() // 2),
        )

    if status_msg:
        msg_surf = fonts["small"].render(status_msg, True, P2_GLOW)
        screen.blit(msg_surf, (ARENA_WIDTH // 2 - msg_surf.get_width() // 2, ARENA_HEIGHT - 52))

    footer = fonts["small"].render(
        "Use Up/Down + Enter, number keys (1-5), or mouse click", True, MUTED_TEXT
    )
    screen.blit(footer, (ARENA_WIDTH // 2 - footer.get_width() // 2, ARENA_HEIGHT - 26))
    pygame.display.flip()
    return rects


def _launch_trained_ai(screen: pygame.Surface, difficulty: str) -> Optional[str]:
    if not MODEL_PATH.exists():
        return "No trained v2 model yet — run: python train.py"
    from play import play_vs_trained_ai
    play_vs_trained_ai(screen=screen, model_path=MODEL_PATH, difficulty=difficulty)
    return None


def _launch_watch_mode(screen: pygame.Surface) -> Optional[str]:
    if not MODEL_PATH.exists():
        return "No trained v2 model yet — run: python train.py"
    from play import watch_ai_vs_bot
    watch_ai_vs_bot(screen=screen, model_path=MODEL_PATH)
    return None


def run_menu(auto_close_sec: Optional[float] = None) -> None:
    """Open the pygame window and run the main menu loop."""
    pygame.init()
    screen = pygame.display.set_mode((ARENA_WIDTH, ARENA_HEIGHT))
    pygame.display.set_caption("NeuraArena.gme v2 — Shadow Fight Edition")
    clock = pygame.time.Clock()

    fonts = {
        "title": pygame.font.SysFont("impact", 46),
        "sub": pygame.font.SysFont("consolas", 15),
        "med": pygame.font.SysFont("consolas", 20, bold=True),
        "small": pygame.font.SysFont("consolas", 14),
    }

    selected_idx = 0
    diff_idx = 1
    difficulty_mode = False
    status_msg = ""
    elapsed_frames = 0

    while True:
        model_exists = MODEL_PATH.exists()
        rects = _draw_menu(
            screen, fonts, selected_idx, status_msg, model_exists, difficulty_mode, diff_idx
        )

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

            if event.type == pygame.MOUSEMOTION:
                pos = event.pos
                for idx, rect in enumerate(rects):
                    if rect.collidepoint(pos):
                        if difficulty_mode:
                            diff_idx = idx
                        else:
                            selected_idx = idx

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = event.pos
                for idx, rect in enumerate(rects):
                    if rect.collidepoint(pos):
                        if difficulty_mode:
                            if idx < 3:
                                status_msg = _launch_trained_ai(screen, DIFFICULTIES[idx][0]) or ""
                            difficulty_mode = False
                        else:
                            if idx == 0:
                                status_msg = ""
                                play_vs_bot(screen)
                            elif idx == 1:
                                if not model_exists:
                                    status_msg = "No trained v2 model yet — run: python train.py"
                                else:
                                    status_msg = ""
                                    difficulty_mode = True
                            elif idx == 2:
                                status_msg = _launch_watch_mode(screen) or ""
                            elif idx == 3:
                                status_msg = ""
                                play_training_dummy(screen)
                            elif idx == 4:
                                pygame.quit()
                                return

            if event.type == pygame.KEYDOWN:
                if difficulty_mode:
                    if event.key == pygame.K_ESCAPE:
                        difficulty_mode = False
                    elif event.key in (pygame.K_UP, pygame.K_w):
                        diff_idx = (diff_idx - 1) % 4
                    elif event.key in (pygame.K_DOWN, pygame.K_s):
                        diff_idx = (diff_idx + 1) % 4
                    elif event.key == pygame.K_e:
                        status_msg = _launch_trained_ai(screen, "easy") or ""
                        difficulty_mode = False
                    elif event.key == pygame.K_m:
                        status_msg = _launch_trained_ai(screen, "medium") or ""
                        difficulty_mode = False
                    elif event.key == pygame.K_h:
                        status_msg = _launch_trained_ai(screen, "hard") or ""
                        difficulty_mode = False
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        if diff_idx < 3:
                            status_msg = _launch_trained_ai(screen, DIFFICULTIES[diff_idx][0]) or ""
                        difficulty_mode = False
                else:
                    if event.key == pygame.K_ESCAPE:
                        pygame.quit()
                        return
                    elif event.key in (pygame.K_UP, pygame.K_w):
                        selected_idx = (selected_idx - 1) % 5
                    elif event.key in (pygame.K_DOWN, pygame.K_s):
                        selected_idx = (selected_idx + 1) % 5
                    elif event.key in (pygame.K_1, pygame.K_KP1):
                        status_msg = ""
                        play_vs_bot(screen)
                    elif event.key in (pygame.K_2, pygame.K_KP2):
                        if not model_exists:
                            status_msg = "No trained v2 model yet — run: python train.py"
                        else:
                            status_msg = ""
                            difficulty_mode = True
                    elif event.key in (pygame.K_3, pygame.K_KP3):
                        status_msg = _launch_watch_mode(screen) or ""
                    elif event.key in (pygame.K_4, pygame.K_KP4):
                        status_msg = ""
                        play_training_dummy(screen)
                    elif event.key in (pygame.K_5, pygame.K_KP5):
                        pygame.quit()
                        return
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        if selected_idx == 0:
                            status_msg = ""
                            play_vs_bot(screen)
                        elif selected_idx == 1:
                            if not model_exists:
                                status_msg = "No trained v2 model yet — run: python train.py"
                            else:
                                status_msg = ""
                                difficulty_mode = True
                        elif selected_idx == 2:
                            status_msg = _launch_watch_mode(screen) or ""
                        elif selected_idx == 3:
                            status_msg = ""
                            play_training_dummy(screen)
                        elif selected_idx == 4:
                            pygame.quit()
                            return

        clock.tick(FPS)
        elapsed_frames += 1
        if auto_close_sec is not None and elapsed_frames >= int(auto_close_sec * FPS):
            pygame.quit()
            return


if __name__ == "__main__":
    run_menu()
