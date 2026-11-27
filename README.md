# Dual-Memory Hierarchical RL Agent for Zero-Shot DOOM

An end-to-end Deep Reinforcement Learning agent trained from scratch to play unseen DOOM levels **zero-shot** under unmodified vanilla rules (ViZDoom `1.3.3`, Freedoom 2 IWAD, Skill 3 *"Hurt me plenty"*). The agent operates purely on ego-centric spatial telemetry to survive demon ambushes, navigate multi-room layouts, open plain doors without door-bouncing, collect keycards, backtrack to unlock locked doors, and reach the exit.

## Repository Layout

```text
env/                     ViZDoom Gymnasium wrapper (doom_env): spaces, sensors, protocol, resource limits
maps/                    Sanity-check test map (maps/two_rooms.wad)
submission/
  agent.py               DoomAgent inference entry point (pure neural control)
  model.py               DualMemoryDoomPolicy (~797K inference params) & tensor preprocessors
  weights/model.pt       Exported inference-only weights (~3.04 MB FP32, tracked via Git LFS)
  requirements.txt       Pinned runtime dependencies
training/
  env_wrapper.py         ShapedDoomWrapper: reward shaping & privileged training-only aux targets
  train_ppo.py           Vectorized TBPTT Recurrent PPO trainer, 4-stage curriculum & evaluator
train_maps/              Generated procedural training WADs + manifest.json (seed base 1,000,000)
val_maps/                Held-out zero-shot validation WADs + manifest.json (seed base 2,000,000)
checkpoints/             Resumable full training checkpoints (latest.pt)
validate.py              Local & containerized benchmark/validation harness
tests/                   Wrapper and environment test suite (uv run pytest)
docs/                    Environment contract, agent interface, and evaluation details
```

## Methodology & Neural Architecture

To achieve **texture-invariant zero-shot generalization**, high-FPS headless simulation (`render_buffers=False`), and deterministic low-latency inference on a single CPU thread, `DualMemoryDoomPolicy` consumes structured ego-centric spatial telemetry (`rays`, `visible_entities`, `vitals`, plus internal action-edge history) rather than raw `rgb`/`depth` pixels. All actions are produced directly by trained neural parameters—no scripted rule trees, classical pathfinders ($A^*$/Dijkstra), or trigonometric aimbots.

### Model Specification (`submission/model.py`)

Core configuration: `d_model=144`, `num_slots=64`, `periodic_stride=12`, `salience_cooldown=4`.

| Module | Input $\rightarrow$ Output | Exact Params | Role |
| :--- | :--- | :---: | :--- |
| **`CircularRayEncoder`** | `rays["distance"]` `(64,1)` + `Emb(hit_type, 8)` $\rightarrow$ 3-layer circular-padded `Conv1d` (`9->40->56->80`, stride 2, GroupNorm, SiLU) + `1x1 Conv (80->28)` $\rightarrow$ `Linear(224, 112)` | 50,228 | Preserves $360^\circ$ wrap-around spatial continuity across ray index $63 \leftrightarrow 0$ |
| **`MaskedSetAttention`** | `visible_entities` `(32,5)` + `Emb(entity_type, 12)` $\rightarrow$ `Linear(17, 80)` + learned `null_token` $\rightarrow$ 2-layer Pre-LN Transformer (`d=80, heads=4`) $\rightarrow$ Seed Attention Pooling (PMA) $\rightarrow (80,)$ | 132,304 | Permutation-invariant over $0\text{--}32$ visible entities; `null_token` guarantees NaN-safe empty FOV handling |
| **`vitals_encoder`** | 35-dim vector (scaled HP/armor, 8-dim weapon one-hot, scaled ammo pools, 6 key flags, 3 ego velocities, `prev_action` `(9,)`, `steps_since_use/16`, `prev_use`) $\rightarrow$ `MLP(35 -> 80 -> 64)` | 8,352 | Exposes inventory, keycard bitmask, and exact `USE` rising-edge timing |
| **`fusion`** | `Concat(112 + 80 + 64 = 256)` $\rightarrow$ `LayerNorm` $\rightarrow$ `Linear(256, 144)` + SiLU | 37,520 | Fuses geometry, entities, and vitals into $z_t \in \mathbb{R}^{144}$ |
| **`BoundedHadamardMemory`** | $(z_t, h_{t-1}) \rightarrow h_t \in [-1, 1]^{144}$ via retention gate $\alpha_t$ (bias init `1.2`), input gate $\beta_t$, and Hadamard candidate $u_t = \tanh(W_u z_t) \odot \tanh(W_v [z_t, h_{t-1}])$ | 146,016 | Fast local recurrent state with strictly bounded dynamics for dodging, occluded threats, and door-open waits |
| **`GTrXLEpisodicAttention`** | 64-slot salience-triggered ring buffer storing `(mem_keys, mem_flags, mem_steps, mem_mask)` queried by $h_t$ via 4-head Cross-Attention + 2 GRU-style GTrXL residual gates (`bias_init=2.0`) | 376,704 | Long-horizon spatial recall for backtracking (locked door $\rightarrow$ keycard $\rightarrow$ locked door) |
| **`NavCombatOptionGate`** | Gate `MLP(144 -> 64 -> 2)` + softmax blending `nav_head` `(144->80->9)` and `combat_head` `(144->80->9)` logits $\rightarrow \mathbb{R}^9$ | 34,068 | Factorized Bernoulli logits over `MultiBinary(9)` enabling simultaneous movement, strafing, turning, and firing |
| **`critic`** | `Linear(144, 80) -> SiLU -> Linear(80, 1)` $\rightarrow V(s_t)$ | 11,681 | Value baseline for PPO + GAE |
| **Inference Total** | `DualMemoryDoomPolicy(include_aux=False)` | **796,873** | **3.04 MB FP32** (loaded at inference by `submission/agent.py`) |
| **`TrainingAuxHeads`** *(stripped at export)* | **DFP Head** `(144+9 -> 128 -> 24)` + **Objective-Bearing Head** `(144 -> 96 -> 5)` | 37,661 | Training-only representation shaping; total training params = **834,534** |

### Ego-Centric Episodic Salience Trigger

The 64-slot ring buffer writes snapshots without ever accessing global coordinates. A slot is written whenever either:

* **Salient event** (gated by `salience_cooldown = 4` steps): a locked door is detected in rays (`hit_type == 3`), a key is visible (`entity_type == 9`), or a keycard is newly collected (`vitals[8:14]` count increases), **or**
* **Periodic anchor**: every `periodic_stride = 12` steps.

Each slot stores its hidden vector $h_k$, 4 binary salience flags (`[has_locked_door, has_near_door (<0.35 range), has_key, is_periodic]`), and 4 sinusoidal relative age features computed from `(step_idx - mem_steps) / 1024.0`.

### Training-Only Auxiliary Supervision

During training, `ShapedDoomWrapper` reads privileged engine state and `manifest.json` metadata to supply auxiliary targets. At export time, `model.inference_state_dict()` strips all `aux_heads.*` parameters so inference remains strictly ego-centric:

1. **Direct Future Prediction (DFP):** Predicts future deltas of 6 normalized measurements (`[health/100, armor/100, ammo_sum/200, kills/5, visited_tiles/10, keys/3]`) across 4 horizons $\Delta \in \{4, 8, 16, 32\}$ decision steps using Smooth L1 loss masked across episode boundaries.
2. **Geodesic Objective-Bearing:** Computes a 2-tile lookahead waypoint along the active leg of `maps.py`'s `manifest.json` `solution` path (uncollected key legs first, then exit) and supervises `[sin(rel_angle), cos(rel_angle), min(dist/2048, 1.0), is_key_phase, is_exit_phase]` via MSE (`sin`/`cos`) + Smooth L1 (distance) + BCE (phase).
3. **Annealed Nav/Combat Option-Gate Regularization:** Cross-entropy nudging the option gate toward `combat` whenever an enemy or projectile is visible (`entity_type in 1..4`) or hit by a ray (`hit_type == 4`), paired with a `0.01` load-balance penalty. The supervision weight anneals from `0.15` (Stage 1) down to `0.0` (Stage 4) so the policy learns hybrid fight-while-moving freely.

## Evaluation Benchmark & Reward System

### Zero-Shot Evaluation Suite

Evaluation measures zero-shot performance on unseen procedural maps spanning 4 difficulty tiers (`FRAME_SKIP = 4`, 35 ticks = 1 s):

* **Tier 1 (2,100 ticks / 525 steps):** Combat & Survival
* **Tier 2 (2,800 ticks / 700 steps):** Multi-Room Exploration with plain doors
* **Tier 3 (3,500 ticks / 875 steps):** Long-Horizon Progression (keycards, locked doors, backtracking)
* **Tier 4 (4,200 ticks / 1,050 steps):** Full Gauntlet (loops, ambushes, multi-lock progression)

Overall performance tracks **exit completion** (with health/time efficiency), **progression** (keycards collected, plain and locked doors opened), **exploration** (unique areas visited), and **combat** (enemies killed minus damage taken and early death).

### Custom Training Reward (`training/env_wrapper.py`)

Let $M_{\text{total}}$ be the map's initial monster count and $\rho_{\text{kill}} = K_T / M_{\text{total}}$ (or $1.0$ if $M_{\text{total}} = 0$). A **fighting threshold** of $\tau_{\text{kill}} = 0.65$ prevents pacifist speedrunning while preserving a smooth learning gradient.

| Component | Trigger / Exact Formula (`RewardConfig`) | Scale | Anti-Exploit Purpose |
| :--- | :--- | :---: | :--- |
| **Exit + Fighting Threshold Gate** | On `exit_reached`: if $\rho_{\text{kill}} \ge 0.65 \Rightarrow +20.0$; else $+20.0 \cdot \left(\frac{\rho_{\text{kill}}}{0.65}\right)^2$ | `0.0` to `+20.0` | Requires clearing $\ge 65\%$ of enemies for full exit credit |
| **Gated Timer Bonus** | Only if `exit_reached` **and** $\rho_{\text{kill}} \ge 0.65$: $+6.0 \cdot \max\left(0, 1 - \frac{\text{tic}}{T_{\max}}\right) \cdot \min(1, \rho_{\text{kill}})$ | `0.0` to `+6.0` | Rewards fast clears strictly after proving combat competence |
| **Gated Health Bonus** | Only if `exit_reached` **and** $\rho_{\text{kill}} \ge 0.65$: $+2.0 \cdot \min\left(1.5, \frac{\text{health}_T}{100}\right)$ | `0.0` to `+3.0` | Rewards high-HP finishes (caps at 150 HP supercharge) |
| **Keycard Pickup** | First $0 \rightarrow 1$ transition on any flag in `vitals[8:14]` | `+6.0` / key | Strictly one-time per keycard per episode |
| **Unique Door Open** | First time a door sector reaches `sector_ceiling > 8.0` (`opened_doors` set): `+0.5` (`lock == 0`) or `+5.0` (`lock > 0`) | `+0.5` or `+5.0` once | Blocks farming auto-closing `repeatspecial` doors |
| **Door-Bounce Penalty** | Rising-edge `USE` ($a_t[7]=1 \land a_{t-1}[7]=0$) within `96.0` units of a moving door (`0.5 < ceiling < 120.0`) | `-0.15` | Prevents reversing opening doors shut |
| **Combat & Survival** | `+1.5` per kill; `-0.02 * delta_damage_taken`; `-5.0` on death | Net positive for clean kills | Promotes strafing/cover over face-tanking hitscanners |
| **Need-Gated Pickups** | Health: `+0.30 * min(1, dHP/25)` if prev HP `< 85`; Armor: `+0.25 * min(1, dArm/50)` if prev armor `< 85`; Ammo: `+0.20` if prev ammo sum `< 100` | `+0.20` to `+0.30` | Stops wasteful ammo/item farming at full capacity |
| **Tile Exploration Novelty** | First visit to world grid cell $\left(\lfloor x/128 \rfloor, \lfloor y/128 \rfloor\right)$ | `+0.15` / tile | Matches `TILE_SIZE = 128` in `maps.py` and coverage scoring |
| **Living & Anti-Stuck Cost** | `-0.004` / step; extra `-0.02` if moving (`act[0:4]`) with displacement `< 16.0` units over last `8` steps | Small negative | Breaks wall-hugging and corner loops |

## Training Algorithm & 4-Stage Curriculum (`training/train_ppo.py`)

* **Parallel Rollouts:** `VecDoomEnv` spawns isolated ViZDoom worker processes (`render_buffers=False`, RGB/depth stripped prior to IPC).
* **Recurrent TBPTT PPO + GAE:** Collects `rollout_steps = 512` steps across `num_envs = 8` workers, slices trajectories into `chunk_len = 64` TBPTT windows with exact chunk-boundary `AgentState` snapshots, and resets memory cleanly on episode boundaries (`done = 1`).
* **Composite Loss:**
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{PPO}} + c_v \mathcal{L}_{\text{value}} - c_e \mathcal{H}(\pi) + 0.25\,\mathcal{L}_{\text{DFP}} + c_{\text{obj}}\,\mathcal{L}_{\text{bearing}} + c_{\text{gate}}\,\mathcal{L}_{\text{gate}} + 0.01\sum_{k=0}^{1}(\bar{p}_k - 0.5)^2$$
  optimized with AdamW (`lr = 3e-4` linearly decayed to 5%, `weight_decay = 1e-4`), `gamma = 0.99`, `gae_lambda = 0.95`, `clip_coef = 0.2`, `vf_coef = 0.5`, `ent_coef = 0.015`, and `max_grad_norm = 0.5`.

### Automatic Curriculum Schedule

Stage promotion evaluates the rolling mean `thr_exit` (episodes that both reached the exit **and** satisfied $\rho_{\text{kill}} \ge 0.65$) over the last 60 completed episodes (requiring $\ge 40$ episodes in the current stage):

| Stage | Tier Sampling Mix | `obj_coef` | `gate_coef` | Promotion Threshold (`thr_exit`) |
| :---: | :--- | :---: | :---: | :--- |
| **1** | 100% Tier 1 | `0.25` | `0.15` | $\ge 0.75 \rightarrow$ Stage 2 |
| **2** | 70% Tier 2 · 30% Tier 1 | `0.35` | `0.10` | $\ge 0.65 \rightarrow$ Stage 3 |
| **3** | 60% Tier 3 · 25% Tier 2 · 15% Tier 1 | `0.50` | `0.05` | $\ge 0.55 \rightarrow$ Stage 4 |
| **4** | 50% Tier 4 · 30% Tier 3 · 10% Tier 2 · 10% Tier 1 | `0.25` | `0.00` | Final stage |

## How to Run (Step-by-Step)

### 1. Environment Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/) (supported on Linux x86-64/ARM, Apple Silicon macOS 15+, and Windows x86-64; Intel Macs should use Docker).

```bash
# Install vizdoom==1.3.3, gymnasium, torch, and the local doom_env wrapper
uv sync

# Track exported model weights with Git LFS
git lfs install
git lfs track "submission/weights/*.pt"

# Run unit tests for the wrapper and validator
uv run pytest
```

### 2. Generate Procedural Train & Held-Out Validation Map Packs

Generate disjoint seed packs with `maps.py` so validation measures true zero-shot generalization:

```bash
# Training pack (80-120 maps per tier, seed base 1,000,000)
uv run python maps.py --out train_maps --seed-base 1000000 --per-tier 80

# Held-out validation pack (20 unseen maps per tier, seed base 2,000,000)
uv run python maps.py --out val_maps --seed-base 2000000 --per-tier 20
```

### 3. Train the Agent

**Full GPU training run (recommended):**

```bash
uv run python training/train_ppo.py \
  --maps-dir train_maps \
  --val-maps-dir val_maps \
  --num-envs 8 \
  --rollout-steps 512 \
  --chunk-len 64 \
  --total-updates 1500 \
  --kill-threshold 0.65 \
  --checkpoint-dir checkpoints \
  --export-weights submission/weights/model.pt
```

**Quick CPU smoke test (verify the pipeline end-to-end before a long run):**

```bash
uv run python training/train_ppo.py \
  --maps-dir train_maps \
  --val-maps-dir val_maps \
  --num-envs 2 \
  --rollout-steps 128 \
  --chunk-len 64 \
  --total-updates 5 \
  --save-every 5 \
  --val-every 5 \
  --val-per-tier 2 \
  --cpu
```

**Resume from an interrupted run:**

```bash
uv run python training/train_ppo.py \
  --maps-dir train_maps \
  --val-maps-dir val_maps \
  --resume checkpoints/latest.pt \
  --total-updates 2000
```

**Key CLI Arguments (`training/train_ppo.py`):**

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--maps-dir` / `--val-maps-dir` | `train_maps` / `""` | Directories containing `train_t*.wad` and `manifest.json` |
| `--num-envs` / `--rollout-steps` / `--chunk-len` | `8` / `512` / `64` | Parallel workers, rollout horizon, and TBPTT chunk length (`rollout_steps % chunk_len == 0`) |
| `--total-updates` / `--ppo-epochs` / `--num-minibatches` | `1500` / `4` / `4` | PPO update count, epochs per rollout, and minibatches per epoch |
| `--lr` / `--clip-coef` / `--vf-coef` / `--ent-coef` | `3e-4` / `0.2` / `0.5` / `0.015` | Optimizer and PPO loss hyperparameters |
| `--kill-threshold` | `0.65` | Minimum kill ratio $\tau_{\text{kill}}$ required for full exit + timer/health bonuses |
| `--start-stage` | `1` | Starting curriculum stage (`1`-`4`) |
| `--save-every` / `--val-every` / `--val-per-tier` | `25` / `50` / `8` | Checkpointing and zero-shot validation intervals |
| `--export-weights` | `submission/weights/model.pt` | Output path for stripped inference-only weights (auto-updated on best `val_score = mean_ret + 10 * mean_exit`) |

### 4. Validate & Benchmark Inference

`submission/agent.py` loads `submission/weights/model.pt` once in `__init__`, clears all recurrent and episodic memory state in `reset()`, and outputs deterministic `MultiBinary(9)` actions (`logits > 0.0`). Run the harness locally or inside Docker to verify interface compliance, memory footprint, and per-step latency:

```bash
# Fast local contract, latency, RAM, and VRAM check
uv run python validate.py

# Containerized Linux benchmark (1 CPU thread, 8 GB RAM, 2 GB VRAM cap)
docker build -t doom-rl-agent .
python validate.py --docker --image doom-rl-agent
```

## Runtime Profile & Engineering Checklist

The inference harness in `env/doom_env/limits.py` enforces tight resource budgets to keep deployment lightweight and reproducible:

| Metric | Target Budget | Agent Profile |
| :--- | :--- | :--- |
| Model Footprint | Lightweight portable checkpoint | `3.04 MB` FP32 (~797K params) |
| Compute Envelope | $\le 2\text{ GB}$ VRAM · $\le 8\text{ GB}$ RAM · $1$ CPU thread | Compact spatial model; no pixel CNN |
| Latency Caps | `60s` init · `10s` reset · `10s` 1st act · `5s` act · `40 ms`/step avg | Single deterministic forward pass per step |
| Isolation | Read-only repo · `/tmp` scratch only · Offline | Loads local `model.pt` only; zero network calls |

### Workflow Checklist

1. **Generate disjoint map packs** (`train_maps/` and `val_maps/`) and train through Stage 4 until held-out validation exit rates and kill ratios plateau.
2. **Verify exported weights:** Confirm `submission/weights/model.pt` is updated, tracked via Git LFS, and contains no `aux_heads.*` keys.
3. **Keep git history clean:** Ensure `train_maps/`, `val_maps/`, and `checkpoints/` remain in `.gitignore`.
4. **Keep inference decoupled:** Ensure `submission/agent.py` and `submission/model.py` never import from `training/` and rely strictly on trained neural parameters.
5. **Run verification:** Confirm both `uv run pytest` and `python validate.py --docker --image doom-rl-agent` pass cleanly.

## Documentation

| Doc | Contents |
| :--- | :--- |
| [docs/CONTRACT.md](docs/CONTRACT.md) | Observation/action spaces, rising-edge button mechanics, and `DoomAgent` interface |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Map tiers, scoring metrics, hardware budgets, timeouts, and replays |