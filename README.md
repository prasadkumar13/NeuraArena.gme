# NeuraArena.gme — AI That Learns to Fight

**NeuraArena.gme** is a 2D arena fighter built in Python where the enemy AI is **not** hard-coded with combat rules—it **learns to fight from scratch** through Reinforcement Learning (**Gymnasium + Stable-Baselines3 PPO + PyTorch on CUDA**).

---

## Demo & Controls

Fight in a dark 900×540 arena at 60 FPS using custom `pygame` primitives (acid-lime player vs. crimson AI, hit flashes, screen shake, attack swing arcs, block shields, smooth trailing health bars, and round win pips).

| Action | Primary Key | Alternate Key(s) |
| :--- | :---: | :---: |
| Move Left | `A` | `←` |
| Move Right | `D` | `→` |
| Jump | `W` | `↑` / `Space` |
| Block (reduces damage to 1 chip) | `S` | `↓` |
| Light Attack (70 px, 6 dmg) | `J` | `Z` / `Numpad 1` |
| Heavy Attack (76 px, 13 dmg, human only) | `K` | `X` / `Numpad 2` |
| Switch AI Difficulty (in AI mode) | `1` / `2` / `3` | Easy / Medium / Hard |
| Rematch (after round end) | `R` | — |
| Return to Menu / Quit | `Esc` | — |

---

## Modes & Difficulties

Launch via `python main.py` to access the interactive menu:

1. **`[1]` vs Scripted Bot** — Fight `ScriptedBot`, a rule-based opponent with a 6-frame human-like reaction delay.
2. **`[2]` vs Trained AI** — Fight the trained PPO neural network (`models/ppo_neuraarena.zip`) controlling the right-side fighter via mirrored observations:
   - **Easy (`1`)**: 40% random actions
   - **Medium (`2`)**: 15% random actions
   - **Hard (`3`)**: 0% random actions (pure deterministic PPO policy)
3. **`[3]` Watch AI vs Bot** — Spectate the trained PPO agent battling `ScriptedBot` with automatic rematches and a live session tally.
4. **`[4]` Quit**

---

## Tech Stack

- **Language:** Python 3.13
- **Rendering & Input:** `pygame` (`2.6.1`)
- **RL Environment:** `gymnasium` (`1.4.0`)
- **RL Algorithm:** `stable-baselines3` (`2.9.2`) PPO (`MlpPolicy`, actor/critic `[256, 256]`)
- **Deep Learning & GPU:** `torch` (`2.11.0+cu128` on NVIDIA GeForce RTX 5050 Laptop GPU)
- **Data & Plotting:** `numpy` (`2.5.5`), `matplotlib` (`3.11.2`)

---

## How the Reinforcement Learning Works

The core simulation (`arena.py`) has zero `pygame` dependencies, allowing 8 parallel environment workers (`SubprocVecEnv`) to run headless at ~1,400 steps/sec while PPO optimizes on CUDA.

### 11-Number Observation Vector (normalized to `[-1, 1]`)
1. Agent `x` position (scaled)
2. Agent `y` position (scaled)
3. Agent `HP / 100`
4. Agent facing direction (`+1` / `-1`)
5. Opponent `x` position (scaled)
6. Opponent `y` position (scaled)
7. Opponent `HP / 100`
8. Opponent facing direction (`+1` / `-1`)
9. Signed horizontal distance `(opp_x - me_x) / arena_width`
10. Opponent currently attacking flag (`0` or `1`)
11. Agent blocking or stunned flag (`0` or `1`)

*(When the trained AI plays on the right side in `play.py`, `build_observation` and `map_action_for_perspective` horizontally mirror positions, facing, and left/right actions so the policy sees the exact same spatial geometry it learned during training.)*

### 6-Action Discrete Space
`0`: Idle · `1`: Move Left · `2`: Move Right · `3`: Jump · `4`: Light Attack · `5`: Block

### Reward Design
- **`+0.1`** per point of damage dealt to the bot
- **`-0.1`** per point of damage taken
- **`+10` / `-10` / `0`** on round win / loss / draw
- **`-0.001`** per frame to encourage decisive fights
- **`+0.002`** per frame when closing distance outside attack range (capped at `+1.0` per episode to prevent farming)

---

## Training Results

Measured on **NVIDIA GeForce RTX 5050 Laptop GPU** (`PyTorch 2.11.0+cu128`) using 8 parallel `SubprocVecEnv` workers:

- **Total Timesteps:** `503,808` (target `> 60%` exceeded on first run; `0 / 2` extensions needed)
- **Training Throughput:** ~`1,391–1,533` steps/sec (`359.4s` for the 500k rollout; `868.9s` / `14.48 min` total wall-clock time including all checkpoint evaluations)
- **Selected Best Model:** `ppo_neuraarena_200000.zip` → saved as `models/ppo_neuraarena.zip`
- **Final Deterministic Evaluation (100 episodes vs `ScriptedBot`):**
  - **Wins / Draws / Losses:** `100 / 0 / 0`
  - **Win Rate:** **`100.0%`**
  - **Mean Episode Reward:** `14.23` (from `--eval-only`)

![NeuraArena PPO Training Curve](models/training_curve.png)

---

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(For CUDA GPU acceleration, install PyTorch from the CUDA 12.8 wheel index: `pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128`)*

2. **Play the game:**
   ```bash
   python main.py
   ```

## How to Retrain or Evaluate

- **Train / resume from `models/ppo_neuraarena.zip`:**
  ```bash
  python train.py
  ```
- **Train fresh from scratch:**
  ```bash
  python train.py --fresh
  ```
- **Evaluate the saved final model (100 deterministic episodes):**
  ```bash
  python train.py --eval-only
  ```

---

## Project Structure

```text
NeuraArena.gme/
├── main.py            # Entry point & interactive mode/difficulty menu
├── game.py            # Pygame renderer, HUD, and human input loop
├── arena.py           # Pure headless 2D fighter physics & combat logic
├── arena_env.py       # Gymnasium environment + shared perspective mirroring
├── bot.py             # Rule-based ScriptedBot with reaction delay
├── train.py           # CUDA PPO training, checkpointing, eval & curve plotting
├── play.py            # Human vs Trained AI & Watch AI vs Bot modes
├── models/
│   ├── ppo_neuraarena.zip   # Best trained PPO policy (100% eval win rate)
│   ├── training_log.csv     # 10k-step reward & win-rate history
│   └── training_curve.png   # Two-panel training progress plot (150 DPI)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Roadmap

- Phase 1: Pure `Arena` logic, `ScriptedBot`, `pygame` frontend, and `NeuraArenaEnv` ✅
- Phase 2: CUDA PPO training pipeline, checkpoints, evaluation, and training curve ✅
- Phase 3: Human vs Trained AI (Easy/Medium/Hard) and Watch AI vs Bot modes ✅
- Future: Self-play training curriculum, heavy attack option for the RL agent, and additional arenas

---

## Author

**Prasad Kumar Pradhan** — CSE (AI & ML), GITA Autonomous College, Bhubaneswar  
- GitHub: [@prasadkumar13](https://github.com/prasadkumar13)  
- LinkedIn: [linkedin.com/in/prasad-kumar-b47bb7378](https://www.linkedin.com/in/prasad-kumar-b47bb7378)
