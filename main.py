"""Entry point and main menu for NeuraArena.gme."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pygame

from arena import ARENA_HEIGHT, ARENA_WIDTH, FPS
from game import BG_COLOR, GRID_COLOR, MUTED_TEXT, P1_ACCENT, P2_ACCENT, WHITE, play_vs_bot

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "ppo_neuraarena.zip"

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
    """Render main menu or difficulty selector and return clickable item rects."""
    screen.fill(BG_COLOR)
    for gx in range(0, ARENA_WIDTH + 1, 60):
        pygame.draw.line(screen, GRID_COLOR, (gx, 0), (gx, ARENA_HEIGHT), 1)
    for gy in range(0, ARENA_HEIGHT + 1, 60):
        pygame.draw.line(screen, GRID_COLOR, (0, gy), (ARENA_WIDTH, gy), 1)

    title_surf = fonts["title"].render("NEURAARENA", True, P1_ACCENT)
    sub_surf = fonts["sub"].render(
        "2D RL Arena Fighter — Powered by Gymnasium + PPO (CUDA)", True, MUTED_TEXT
    )
    screen.blit(title_surf, (ARENA_WIDTH // 2 - title_surf.get_width() // 2, 54))
    screen.blit(sub_surf, (ARENA_WIDTH // 2 - sub_surf.get_width() // 2, 114))

    badge_text = "MODEL READY: models/ppo_neuraarena.zip" if model_exists else "NO TRAINED MODEL YET (run: python train.py)"
    badge_color = P1_ACCENT if model_exists else P2_ACCENT
    badge_surf = fonts["small"].render(badge_text, True, badge_color)
    screen.blit(badge_surf, (ARENA_WIDTH // 2 - badge_surf.get_width() // 2, 146))

    rects: list[pygame.Rect] = []
    if not difficulty_mode:
        options = [
            "[1] vs Scripted Bot",
            "[2] vs Trained AI",
            "[3] Watch AI vs Bot",
            "[4] Quit",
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
    screen.blit(hdr, (ARENA_WIDTH // 2 - hdr.get_width() // 2, 188))

    btn_w, btn_h = 460, 48
    start_y = 228
    for idx, label in enumerate(options):
        rect = pygame.Rect(ARENA_WIDTH // 2 - btn_w // 2, start_y + idx * 60, btn_w, btn_h)
        rects.append(rect)
        is_sel = idx == active
        bg = (30, 48, 60) if is_sel else (20, 30, 38)
        border = P1_ACCENT if is_sel else (55, 75, 90)
        pygame.draw.rect(screen, bg, rect, border_radius=8)
        pygame.draw.rect(screen, border, rect, width=2, border_radius=8)
        txt_surf = fonts["med"].render(label, True, WHITE if is_sel else MUTED_TEXT)
        screen.blit(
            txt_surf,
            (rect.centerx - txt_surf.get_width() // 2, rect.centery - txt_surf.get_height() // 2),
        )

    if status_msg:
        msg_surf = fonts["small"].render(status_msg, True, P2_ACCENT)
        screen.blit(msg_surf, (ARENA_WIDTH // 2 - msg_surf.get_width() // 2, ARENA_HEIGHT - 54))

    footer = fonts["small"].render(
        "Use Up/Down + Enter, number keys (1-4), or mouse click", True, MUTED_TEXT
    )
    screen.blit(footer, (ARENA_WIDTH // 2 - footer.get_width() // 2, ARENA_HEIGHT - 28))
    pygame.display.flip()
    return rects


def _launch_trained_ai(screen: pygame.Surface, difficulty: str) -> Optional[str]:
    """Attempt to launch play.py human vs trained AI mode."""
    if not MODEL_PATH.exists():
        return "No trained model yet — run: python train.py"
    try:
        from play import play_vs_trained_ai
    except ImportError:
        return "No trained model yet — run: python train.py"
    play_vs_trained_ai(screen=screen, model_path=MODEL_PATH, difficulty=difficulty)
    return None


def _launch_watch_mode(screen: pygame.Surface) -> Optional[str]:
    """Attempt to launch play.py watch AI vs Bot mode."""
    if not MODEL_PATH.exists():
        return "No trained model yet — run: python train.py"
    try:
        from play import watch_ai_vs_bot
    except ImportError:
        return "No trained model yet — run: python train.py"
    watch_ai_vs_bot(screen=screen, model_path=MODEL_PATH)
    return None


def run_menu(auto_close_sec: Optional[float] = None) -> None:
    """Open the pygame window and run the main menu loop."""
    pygame.init()
    screen = pygame.display.set_mode((ARENA_WIDTH, ARENA_HEIGHT))
    pygame.display.set_caption("NeuraArena.gme")
    clock = pygame.time.Clock()

    fonts = {
        "title": pygame.font.SysFont("consolas", 50, bold=True),
        "sub": pygame.font.SysFont("consolas", 16),
        "med": pygame.font.SysFont("consolas", 21, bold=True),
        "small": pygame.font.SysFont("consolas", 15),
    }

    selected_idx = 0
    diff_idx = 1  # default Medium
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
                                msg = _launch_trained_ai(screen, DIFFICULTIES[idx][0])
                                status_msg = msg or ""
                            difficulty_mode = False
                        else:
                            if idx == 0:
                                status_msg = ""
                                play_vs_bot(screen)
                            elif idx == 1:
                                if not model_exists:
                                    status_msg = "No trained model yet — run: python train.py"
                                else:
                                    status_msg = ""
                                    difficulty_mode = True
                            elif idx == 2:
                                msg = _launch_watch_mode(screen)
                                status_msg = msg or ""
                            elif idx == 3:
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
                        msg = _launch_trained_ai(screen, "easy")
                        status_msg = msg or ""
                        difficulty_mode = False
                    elif event.key == pygame.K_m:
                        msg = _launch_trained_ai(screen, "medium")
                        status_msg = msg or ""
                        difficulty_mode = False
                    elif event.key == pygame.K_h:
                        msg = _launch_trained_ai(screen, "hard")
                        status_msg = msg or ""
                        difficulty_mode = False
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        if diff_idx < 3:
                            msg = _launch_trained_ai(screen, DIFFICULTIES[diff_idx][0])
                            status_msg = msg or ""
                        difficulty_mode = False
                else:
                    if event.key == pygame.K_ESCAPE:
                        pygame.quit()
                        return
                    elif event.key in (pygame.K_UP, pygame.K_w):
                        selected_idx = (selected_idx - 1) % 4
                    elif event.key in (pygame.K_DOWN, pygame.K_s):
                        selected_idx = (selected_idx + 1) % 4
                    elif event.key in (pygame.K_1, pygame.K_KP1):
                        status_msg = ""
                        play_vs_bot(screen)
                    elif event.key in (pygame.K_2, pygame.K_KP2):
                        if not model_exists:
                            status_msg = "No trained model yet — run: python train.py"
                        else:
                            status_msg = ""
                            difficulty_mode = True
                    elif event.key in (pygame.K_3, pygame.K_KP3):
                        msg = _launch_watch_mode(screen)
                        status_msg = msg or ""
                    elif event.key in (pygame.K_4, pygame.K_KP4):
                        pygame.quit()
                        return
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        if selected_idx == 0:
                            status_msg = ""
                            play_vs_bot(screen)
                        elif selected_idx == 1:
                            if not model_exists:
                                status_msg = "No trained model yet — run: python train.py"
                            else:
                                status_msg = ""
                                difficulty_mode = True
                        elif selected_idx == 2:
                            msg = _launch_watch_mode(screen)
                            status_msg = msg or ""
                        elif selected_idx == 3:
                            pygame.quit()
                            return

        clock.tick(FPS)
        elapsed_frames += 1
        if auto_close_sec is not None and elapsed_frames >= int(auto_close_sec * FPS):
            pygame.quit()
            return


if __name__ == "__main__":
    run_menu()
