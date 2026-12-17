# NeuraArena.gme — AI That Learns to Fight

**NeuraArena.gme (v2 — Shadow Fight Edition)** is a 2D silhouette stickman martial-arts arena fighter built in Python where the enemy AI is **not** hard-coded with combat rules—it **learns to fight from scratch** through Reinforcement Learning (**Gymnasium + Stable-Baselines3 PPO + PyTorch on CUDA**).

All visuals—animated joint-interpolated stickmen, moody moonlit gradient backdrop, floor reflections, dash afterimages, hit sparks, energy blasts, and HUD—are drawn procedurally using `pygame` primitives with zero external assets.

---

## Shadow Fight Edition Highlights & Controls

Fight at 60 FPS with HP (100), **Stamina (100)**, **Meter (0–100)**, parries, low sweeps, combos, dashes, projectiles, and cinematic slow-motion K.O.s.

| Action | Primary Key | Alternate Key(s) |
| :--- | :---: | :---: |
| Move Left / Right | `A` / `D` | `←` / `→` |
| Jump | `W` | `↑` / `Space` |
| Block / Crouch-Block (hold > 6 frames) | `S` | `↓` |
| Light Punch (fast combo starter) | `J` | `Z` / `Numpad 1` |
| Heavy Kick (big knockback / combo finisher) | `K` | `X` / `Numpad 2` |
| Low Sweep (beats standing block, knockdown) | `L` | `C` |
| Dash (i-frames, costs 20 stamina) | `Shift` or double-tap `A`/`D` | `V` |
| Energy Blast (projectile, costs 25 meter) | `U` | `B` |
| Ultimate Spin Kick (costs 100 meter) | `I` | `N` |
| Switch AI Difficulty (in AI mode) | `1` / `2` / `3` | Easy / Medium / Hard |
| Toggle Infinite HP (Training Dummy mode) | `T` | — |
| Rematch / Return to Menu | `R` / `Esc` | — |

---

## Skills & Combat Mechanics

- **Light Punch (`4-3-8`, 5 dmg, 8 stamina, 78 px):** Fast jab; hitting within recovery chains into a faster 2nd light (`startup 3`) and a Heavy Kick finisher (`+3` bonus damage -> `"3 HITS!"`).
- **Heavy Kick (`10-4-16`, 11 dmg, 18 stamina, 88 px):** High roundhouse with heavy knockback; causes knockdown at low defender HP (`<= 30`).
- **Low Sweep (`8-4-14`, 7 dmg, 14 stamina, 84 px):** Hits low—beats standing block for full damage and causes a 25-frame knockdown. Stopped by crouch-block (`S` held > 6 frames or `↓`).
- **Block & Parry:** Blocking reduces hits to `1` chip damage and drains `10` stamina (guard break at `0` stamina stuns `30` frames). Timing block within `4` frames before impact triggers a **Parry**—stuns the attacker `20` frames and grants `+15` meter.
- **Dash (`20` stamina):** `14 px/frame` burst for `8` frames with invulnerability during frames `2–6` (`20`-frame cooldown). Disabled when exhausted.
- **Energy Blast (`25` meter):** Fires a chest-height projectile at `11 px/frame` (`9` dmg, `2` chip on block; jump/dash/parry avoids it). Max 1 active projectile per fighter.
- **Ultimate (`100` meter):** Dramatic `18`-frame startup (interruptible—meter lost if hit), `110` px range, `24` dmg, knockdown, screen flash, and slow-motion impact.
- **Stamina & Exhaustion:** Regenerates `0.55/frame` when not attacking/dashing. Hitting `0` stamina causes **EXHAUSTED** status (halved walk speed, no dash/heavy) until stamina recovers `> 30`.

---

## Game Modes

Launch via `python main.py`:

1. **`[1]` vs Scripted Bot** — Fight `ScriptedBot` v2 (6-frame human-like reaction delay, mixups, blasts, dashes, parries).
2. **`[2]` vs Trained AI** — Fight `models/ppo_neuraarena_v2.zip` using mirrored observations:
   - **Easy (`1`)**: 40% random actions · **Medium (`2`)**: 15% random · **Hard (`3`)**: 0% random (pure PPO)
3. **`[3]` Watch AI vs Bot** — Spectate Trained AI v2 vs `ScriptedBot` v2 with auto-rematch and running win tally.
4. **`[4]` Training Dummy** — Practice combos, sweeps, blasts, and ultimates against an idle dummy (`[T]` toggles Infinite HP).
5. **`[5]` Quit**

---

## Tech Stack

- **Python 3.13** · **pygame** (`2.6.1`) · **gymnasium** (`1.4.0`)
- **stable-baselines3** (`2.9.2`) PPO (`MlpPolicy`, actor/critic `[256, 256]`)
- **torch** (`2.11.0+cu128` on NVIDIA GeForce RTX 5050 Laptop GPU) · **numpy** (`2.5.5`) · **matplotlib** (`3.11.2`)

---

## How the Reinforcement Learning Works

`arena.py` runs completely headless (zero `pygame` imports), enabling 8 `SubprocVecEnv` workers to simulate at ~`1,280–2,400` steps/sec while PPO trains on CUDA.

### 18-Number Observation Vector (normalized to `[-1, 1]`)
`agent x, y, hp/100, stamina/100, meter/100, facing`, `opponent x, y, hp/100, stamina/100, meter/100, facing`, `signed distance`, `opponent attacking flag`, `opponent projectile active flag`, `signed projectile distance`, `agent exhausted flag`, `opponent downed flag`.

*(In `play.py`, when the trained AI controls the right fighter, `build_observation()` and `map_action_for_perspective()` mirror coordinates, facing, and left/right moves so it sees the exact geometry from training.)*

### 11-Action Discrete Space & Reward Design
- **Actions (`Discrete(11)`):** `0` idle, `1` left, `2` right, `3` jump, `4` light, `5` heavy, `6` sweep, `7` block, `8` dash, `9` blast, `10` ultimate. Invalid resource actions (`ultimate` without 100 meter, `blast` without 25 meter, `dash`/`heavy` when exhausted) become idle with a `-0.01` penalty.
- **Rewards:** `+0.1` / dmg dealt, `-0.1` / dmg taken, `+10` / `-10` win / loss, `-0.001` / step, `+0.5` parry, `+0.3` combo follow-up hit, `+0.002` / step closing distance outside light range (capped at `+1.0` per episode).

---

## v1 vs v2 Training Results

All results below were measured directly on **NVIDIA GeForce RTX 5050 Laptop GPU** (`PyTorch 2.11.0+cu128`):

| Metric | v1 (Archived in `models/v1/`) | v2 (Shadow Fight Edition) |
| :--- | :---: | :---: |
| Observation / Actions | 11 floats / `Discrete(6)` | 18 floats / `Discrete(11)` |
| Total Training Timesteps | `503,808` | `802,816` |
| Extensions Used | `0 / 2` | `0 / 2` |
| Wall-Clock Time (incl. evals) | `868.9s` (`14.48 min`) | `709.2s` (`11.82 min`) |
| Final Eval (100 eps vs Bot) | `100 / 0 / 0` (**`100.0%`**) | `100 / 0 / 0` (**`100.0%`**) |
| Eval Mean Episode Reward | `14.23` | `18.16` |

### v2 Evaluation Action Distribution (`68,105` steps across 100 deterministic episodes)
- **`light`:** `55.2%` · **`blast`:** `18.7%` · **`block`:** `17.8%` · **`heavy`:** `3.2%` · **`ultimate`:** `2.9%` · **`right`:** `1.7%` · **`idle`:** `0.2%` · **`jump`:** `0.1%` · **`dash`:** `0.1%` · **`left`:** `0.0%` · **`sweep`:** `0.0%`

![NeuraArena v2 PPO Training Curve](models/training_curve.png)

---

## How to Run & Retrain

```bash
pip install -r requirements.txt
python main.py
```

- **Train / resume v2 model:** `python train.py`
- **Train fresh v2 model from scratch:** `python train.py --fresh`
- **Evaluate `models/ppo_neuraarena_v2.zip` (100 eps + action distribution):** `python train.py --eval-only`

---

## Project Structure

```text
NeuraArena.gme/
├── main.py            # Menu & mode launcher
├── game.py            # Shadow Fight pygame renderer, particles & Training Dummy
├── stickman.py        # Pure procedural skeleton & keyframe pose interpolation
├── arena.py           # Pure headless v2 combat, stamina, meter & projectile logic
├── arena_env.py       # Gymnasium environment (18-obs, 11-act) & mirroring helpers
├── bot.py             # ScriptedBot v2 with 6-frame reaction delay
├── train.py           # CUDA PPO v2 trainer, checkpoint selector & plotter
├── play.py            # Human vs Trained AI & Watch AI vs Bot modes
├── models/
│   ├── v1/                  # Archived v1 final model, log & curve
│   ├── ppo_neuraarena_v2.zip
│   ├── training_log.csv
│   └── training_curve.png
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Author

**Prasad Kumar Pradhan** — CSE (AI & ML), GITA Autonomous College, Bhubaneswar  
- GitHub: [@prasadkumar13](https://github.com/prasadkumar13)  
- LinkedIn: [linkedin.com/in/prasad-kumar-b47bb7378](https://www.linkedin.com/in/prasad-kumar-b47bb7378)
