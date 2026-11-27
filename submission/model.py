"""Dual-Memory Hierarchical Policy (~750K inference parameters) for Track 1 DOOM.

Architecture:
  1. CircularRayEncoder       - 360-deg wrap-around 1D-CNN over 64 rays (distance + hit_type)
  2. MaskedSetAttention       - Permutation-invariant Pre-LN Transformer + PMA over <=32 entities
  3. VitalsEncoder            - Normalized vitals + prev_action + USE rising-edge timer
  4. BoundedHadamardMemory    - Fast local recurrent memory strictly bounded in [-1, 1]
  5. GTrXLEpisodicAttention   - 64-slot salience-triggered episodic ring buffer + GRU-gated cross-attn
  6. NavCombatOptionGate      - Soft mixture of Navigation & Combat MultiBinary(9) policy heads
  7. CriticHead               - State value estimate V(s_t)
  8. TrainingAuxHeads (opt.)  - Training-only DFP + Objective-Bearing heads (stripped at inference)

Zero external dependencies beyond torch and numpy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_RAYS = 64
NUM_RAY_TYPES = 6
MAX_ENTITIES = 32
NUM_ENTITY_TYPES = 12
NUM_VITALS = 17
NUM_ACTIONS = 9
DFP_HORIZONS = (4, 8, 16, 32)
DFP_MEAS_DIM = 6
OBJ_TARGET_DIM = 5  # [sin_rel, cos_rel, norm_dist, is_key_phase, is_exit_phase]


@dataclass
class AgentState:
    """Per-environment recurrent + episodic state carried across decision steps."""

    fast_h: torch.Tensor              # (B, D) bounded in [-1, 1]
    mem_keys: torch.Tensor            # (B, M, D)
    mem_flags: torch.Tensor           # (B, M, 4) [locked_door, door, key, periodic]
    mem_steps: torch.Tensor           # (B, M) int64 step index when written
    mem_mask: torch.Tensor            # (B, M) float32 1.0=valid, 0.0=empty
    mem_ptr: torch.Tensor             # (B,) int64 next write slot
    prev_action: torch.Tensor         # (B, 9) float32
    steps_since_use: torch.Tensor     # (B,) int64
    last_salience_step: torch.Tensor  # (B,) int64
    prev_key_count: torch.Tensor      # (B,) float32
    step_idx: torch.Tensor            # (B,) int64

    def detach(self) -> "AgentState":
        return AgentState(
            fast_h=self.fast_h.detach(),
            mem_keys=self.mem_keys.detach(),
            mem_flags=self.mem_flags.detach(),
            mem_steps=self.mem_steps.detach(),
            mem_mask=self.mem_mask.detach(),
            mem_ptr=self.mem_ptr.detach(),
            prev_action=self.prev_action.detach(),
            steps_since_use=self.steps_since_use.detach(),
            last_salience_step=self.last_salience_step.detach(),
            prev_key_count=self.prev_key_count.detach(),
            step_idx=self.step_idx.detach(),
        )

    def reset_mask(self, done: torch.Tensor) -> "AgentState":
        """Zero out states where done (B,) bool/float is True."""
        done_b = done.bool()
        if not done_b.any():
            return self
        keep_1 = (~done_b).to(self.fast_h.dtype).unsqueeze(-1)
        keep_2 = keep_1.unsqueeze(-1)
        keep_i = (~done_b).to(torch.long)
        return AgentState(
            fast_h=self.fast_h * keep_1,
            mem_keys=self.mem_keys * keep_2,
            mem_flags=self.mem_flags * keep_2,
            mem_steps=self.mem_steps * keep_i.unsqueeze(-1),
            mem_mask=self.mem_mask * keep_1,
            mem_ptr=self.mem_ptr * keep_i,
            prev_action=self.prev_action * keep_1,
            steps_since_use=torch.where(done_b, torch.full_like(self.steps_since_use, 16), self.steps_since_use),
            last_salience_step=torch.where(done_b, torch.full_like(self.last_salience_step, -10), self.last_salience_step),
            prev_key_count=self.prev_key_count * (~done_b).to(self.prev_key_count.dtype),
            step_idx=self.step_idx * keep_i,
        )


def preprocess_vitals(
    vitals: torch.Tensor,
    prev_action: torch.Tensor,
    steps_since_use: torch.Tensor,
) -> torch.Tensor:
    """Convert raw contract vitals (..., 17) + prev_action (..., 9) + use timer -> (..., 35)."""
    hp = torch.clamp(vitals[..., 0:1] / 100.0, 0.0, 2.5)
    armor = torch.clamp(vitals[..., 1:2] / 100.0, 0.0, 2.5)
    weapon_idx = torch.clamp(vitals[..., 2].long(), 0, 7)
    weapon_oh = F.one_hot(weapon_idx, num_classes=8).to(vitals.dtype)
    sel_ammo = torch.clamp(vitals[..., 3:4] / 50.0, 0.0, 4.0)
    ammo_scales = vitals.new_tensor([200.0, 50.0, 50.0, 300.0])
    ammos = torch.clamp(vitals[..., 4:8] / ammo_scales, 0.0, 2.0)
    keys = torch.clamp(vitals[..., 8:14], 0.0, 1.0)
    vels = torch.clamp(vitals[..., 14:17] / 20.0, -3.0, 3.0)

    use_timer_norm = torch.clamp(steps_since_use.to(vitals.dtype).unsqueeze(-1) / 16.0, 0.0, 1.0)
    use_prev = prev_action[..., 7:8]
    return torch.cat(
        [hp, armor, weapon_oh, sel_ammo, ammos, keys, vels, prev_action, use_timer_norm, use_prev],
        dim=-1,
    )


class CircularRayEncoder(nn.Module):
    """Wrap-around 1D-CNN preserving 360-degree ray topology across index 63 <-> 0."""

    def __init__(self, out_dim: int = 112):
        super().__init__()
        self.hit_emb = nn.Embedding(NUM_RAY_TYPES, 8)
        self.conv = nn.Sequential(
            nn.Conv1d(9, 40, kernel_size=5, stride=2, padding=2, padding_mode="circular"),
            nn.GroupNorm(8, 40),
            nn.SiLU(),
            nn.Conv1d(40, 56, kernel_size=3, stride=2, padding=1, padding_mode="circular"),
            nn.GroupNorm(8, 56),
            nn.SiLU(),
            nn.Conv1d(56, 80, kernel_size=3, stride=2, padding=1, padding_mode="circular"),
            nn.GroupNorm(8, 80),
            nn.SiLU(),
            nn.Conv1d(80, 28, kernel_size=1),
            nn.SiLU(),
        )
        # 64 -> 32 -> 16 -> 8 octant bins * 28 channels = 224
        self.fc = nn.Sequential(
            nn.Linear(224, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, ray_dist: torch.Tensor, ray_hit: torch.Tensor) -> torch.Tensor:
        emb = self.hit_emb(torch.clamp(ray_hit, 0, NUM_RAY_TYPES - 1))
        x = torch.cat([ray_dist.unsqueeze(-1), emb], dim=-1).transpose(1, 2)
        h = self.conv(x).flatten(1)
        return self.fc(h)


class SetTransformerBlock(nn.Module):
    def __init__(self, d_model: int = 80, nhead: int = 4, ff_dim: int = 160):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.SiLU(),
            nn.Linear(ff_dim, d_model),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x


class MaskedSetAttention(nn.Module):
    """Permutation-invariant entity set encoder with NaN-safe null token for empty FOV."""

    def __init__(self, d_model: int = 80, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.type_emb = nn.Embedding(NUM_ENTITY_TYPES, 12)
        self.in_proj = nn.Sequential(
            nn.Linear(5 + 12, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.null_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.null_token, std=0.02)

        self.blocks = nn.ModuleList([
            SetTransformerBlock(d_model=d_model, nhead=nhead, ff_dim=d_model * 2)
            for _ in range(num_layers)
        ])
        self.seed = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.seed, std=0.02)
        self.pool_norm = nn.LayerNorm(d_model)
        self.pool_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        ent_feats: torch.Tensor,
        ent_types: torch.Tensor,
        ent_mask: torch.Tensor,
    ) -> torch.Tensor:
        B = ent_feats.shape[0]
        feats = torch.stack(
            [
                torch.clamp(ent_feats[..., 0], 0.0, 4.0),
                torch.clamp(ent_feats[..., 1], -1.0, 1.0),
                torch.clamp(ent_feats[..., 2], -1.0, 1.0),
                torch.clamp(ent_feats[..., 3] / 20.0, -4.0, 4.0),
                torch.clamp(ent_feats[..., 4] / 20.0, -4.0, 4.0),
            ],
            dim=-1,
        )
        valid = ent_mask > 0.5
        t_emb = self.type_emb(torch.clamp(ent_types, 0, NUM_ENTITY_TYPES - 1))
        tokens = self.in_proj(torch.cat([feats, t_emb], dim=-1)) * valid.unsqueeze(-1).to(feats.dtype)

        null_tok = self.null_token.expand(B, 1, -1)
        x = torch.cat([null_tok, tokens], dim=1)
        null_valid = torch.ones((B, 1), dtype=torch.bool, device=x.device)
        kpm = ~torch.cat([null_valid, valid], dim=1)

        for blk in self.blocks:
            x = blk(x, key_padding_mask=kpm)

        q = self.seed.expand(B, 1, -1)
        kv = self.pool_norm(x)
        pooled, _ = self.pool_attn(q, kv, kv, key_padding_mask=kpm, need_weights=False)
        return self.out_norm(pooled.squeeze(1))


class BoundedHadamardMemory(nn.Module):
    """Fast local recurrent memory with strictly bounded [-1, 1] state dynamics.

    Update:
        alpha_t = sigmoid(W_a [z_t, h_{t-1}] + b_a)   in (0, 1)
        beta_t  = sigmoid(W_b [z_t, h_{t-1}] + b_b)   in (0, 1)
        u_t     = tanh(W_u z_t) * tanh(W_v h_{t-1} + W_p z_t)  in (-1, 1)
        h_t     = alpha_t * h_{t-1} + (1 - alpha_t) * (beta_t * u_t)
    """

    def __init__(self, d_model: int = 144):
        super().__init__()
        self.d_model = d_model
        self.gate_proj = nn.Linear(d_model * 2, d_model * 2)
        self.z_proj = nn.Linear(d_model, d_model)
        self.mod_proj = nn.Linear(d_model * 2, d_model)
        self.out_norm = nn.LayerNorm(d_model)

        nn.init.constant_(self.gate_proj.bias[:d_model], 1.2)
        nn.init.constant_(self.gate_proj.bias[d_model:], 0.0)

    def forward(self, z_t: torch.Tensor, h_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zh = torch.cat([z_t, h_prev], dim=-1)
        alpha, beta = torch.chunk(self.gate_proj(zh), 2, dim=-1)
        alpha = torch.sigmoid(alpha)
        beta = torch.sigmoid(beta)
        u = torch.tanh(self.z_proj(z_t)) * torch.tanh(self.mod_proj(zh))
        h_next = alpha * h_prev + (1.0 - alpha) * (beta * u)
        return h_next, self.out_norm(h_next)


class GTrXLGate(nn.Module):
    """GRU-style residual gating from Stabilizing Transformers for RL (Parisotto et al., 2020)."""

    def __init__(self, d_model: int = 144, bias_init: float = 2.0):
        super().__init__()
        self.w_r = nn.Linear(d_model, d_model, bias=False)
        self.u_r = nn.Linear(d_model, d_model, bias=False)
        self.w_z = nn.Linear(d_model, d_model, bias=False)
        self.u_z = nn.Linear(d_model, d_model, bias=False)
        self.w_g = nn.Linear(d_model, d_model, bias=False)
        self.u_g = nn.Linear(d_model, d_model, bias=False)
        self.bg = nn.Parameter(torch.full((d_model,), bias_init))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        r = torch.sigmoid(self.w_r(y) + self.u_r(x))
        z = torch.sigmoid(self.w_z(y) + self.u_z(x) - self.bg)
        h_hat = torch.tanh(self.w_g(y) + self.u_g(r * x))
        return (1.0 - z) * x + z * h_hat


class GTrXLEpisodicAttention(nn.Module):
    """GTrXL-gated cross-attention over a 64-slot salience-triggered episodic ring buffer."""

    def __init__(self, d_model: int = 144, nhead: int = 4, num_slots: int = 64):
        super().__init__()
        self.d_model = d_model
        self.num_slots = num_slots
        self.meta_proj = nn.Linear(8, d_model)
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.gate1 = GTrXLGate(d_model, bias_init=2.0)

        self.ff_norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.gate2 = GTrXLGate(d_model, bias_init=2.0)

        self.empty_slot = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.empty_slot, std=0.02)

    def forward(
        self,
        q_in: torch.Tensor,
        mem_keys: torch.Tensor,
        mem_flags: torch.Tensor,
        mem_steps: torch.Tensor,
        mem_mask: torch.Tensor,
        step_idx: torch.Tensor,
    ) -> torch.Tensor:
        B = q_in.shape[0]
        age = torch.clamp((step_idx.unsqueeze(-1) - mem_steps).to(q_in.dtype) / 1024.0, 0.0, 1.0)
        age_feats = torch.stack(
            [
                age,
                torch.sin(age * math.pi),
                torch.cos(age * math.pi),
                torch.sin(age * 4.0 * math.pi),
            ],
            dim=-1,
        )
        slots = mem_keys + self.meta_proj(torch.cat([mem_flags, age_feats], dim=-1))

        fallback = self.empty_slot.expand(B, 1, -1)
        kv_raw = torch.cat([fallback, slots], dim=1)
        fallback_valid = torch.ones((B, 1), dtype=torch.bool, device=q_in.device)
        kpm = ~torch.cat([fallback_valid, mem_mask > 0.5], dim=1)

        q = self.q_norm(q_in).unsqueeze(1)
        kv = self.kv_norm(kv_raw)
        attn_out, _ = self.attn(q, kv, kv, key_padding_mask=kpm, need_weights=False)
        attn_out = F.silu(attn_out.squeeze(1))

        has_mem = (mem_mask.sum(dim=-1, keepdim=True) > 0.5).to(q_in.dtype)
        y1 = self.gate1(q_in, attn_out * has_mem)
        y2 = self.gate2(y1, F.silu(self.ff(self.ff_norm(y1))))
        return y2


class NavCombatOptionGate(nn.Module):
    """Learned soft option gate blending Navigation and Combat MultiBinary(9) heads."""

    def __init__(self, d_model: int = 144, num_actions: int = NUM_ACTIONS):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )
        self.nav_head = nn.Sequential(
            nn.Linear(d_model, 80),
            nn.SiLU(),
            nn.Linear(80, num_actions),
        )
        self.combat_head = nn.Sequential(
            nn.Linear(d_model, 80),
            nn.SiLU(),
            nn.Linear(80, num_actions),
        )

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gate_logits = self.gate_net(h)
        gate_probs = F.softmax(gate_logits, dim=-1)
        nav_logits = self.nav_head(h)
        combat_logits = self.combat_head(h)
        mixed_logits = gate_probs[:, 0:1] * nav_logits + gate_probs[:, 1:2] * combat_logits
        return mixed_logits, gate_logits, gate_probs


class TrainingAuxHeads(nn.Module):
    """Training-only auxiliary heads (Direct Future Prediction + Objective-Bearing).

    Stripped cleanly when exporting submission/weights/model.pt for inference.
    """

    def __init__(self, d_model: int = 144):
        super().__init__()
        self.dfp_head = nn.Sequential(
            nn.Linear(d_model + NUM_ACTIONS, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, len(DFP_HORIZONS) * DFP_MEAS_DIM),
        )
        self.obj_bearing_head = nn.Sequential(
            nn.Linear(d_model, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, OBJ_TARGET_DIM),
        )

    def forward(self, h: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dfp_pred = self.dfp_head(torch.cat([h, action], dim=-1))
        dfp_pred = dfp_pred.view(-1, len(DFP_HORIZONS), DFP_MEAS_DIM)
        obj_pred = self.obj_bearing_head(h)
        return dfp_pred, obj_pred


class DualMemoryDoomPolicy(nn.Module):
    """Complete ~750K-parameter Dual-Memory Hierarchical Policy."""

    def __init__(
        self,
        d_model: int = 144,
        num_slots: int = 64,
        periodic_stride: int = 12,
        salience_cooldown: int = 4,
        include_aux: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_slots = num_slots
        self.periodic_stride = periodic_stride
        self.salience_cooldown = salience_cooldown

        self.ray_encoder = CircularRayEncoder(out_dim=112)
        self.entity_encoder = MaskedSetAttention(d_model=80, nhead=4, num_layers=2)
        self.vitals_encoder = nn.Sequential(
            nn.Linear(35, 80),
            nn.LayerNorm(80),
            nn.SiLU(),
            nn.Linear(80, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(112 + 80 + 64),
            nn.Linear(112 + 80 + 64, d_model),
            nn.SiLU(),
        )
        self.fast_mem = BoundedHadamardMemory(d_model=d_model)
        self.episodic_attn = GTrXLEpisodicAttention(d_model=d_model, nhead=4, num_slots=num_slots)
        self.option_policy = NavCombatOptionGate(d_model=d_model, num_actions=NUM_ACTIONS)
        self.critic = nn.Sequential(
            nn.Linear(d_model, 80),
            nn.SiLU(),
            nn.Linear(80, 1),
        )
        self.aux_heads = TrainingAuxHeads(d_model=d_model) if include_aux else None

    def init_state(self, batch_size: int, device: torch.device) -> AgentState:
        return AgentState(
            fast_h=torch.zeros((batch_size, self.d_model), dtype=torch.float32, device=device),
            mem_keys=torch.zeros((batch_size, self.num_slots, self.d_model), dtype=torch.float32, device=device),
            mem_flags=torch.zeros((batch_size, self.num_slots, 4), dtype=torch.float32, device=device),
            mem_steps=torch.zeros((batch_size, self.num_slots), dtype=torch.long, device=device),
            mem_mask=torch.zeros((batch_size, self.num_slots), dtype=torch.float32, device=device),
            mem_ptr=torch.zeros((batch_size,), dtype=torch.long, device=device),
            prev_action=torch.zeros((batch_size, NUM_ACTIONS), dtype=torch.float32, device=device),
            steps_since_use=torch.full((batch_size,), 16, dtype=torch.long, device=device),
            last_salience_step=torch.full((batch_size,), -10, dtype=torch.long, device=device),
            prev_key_count=torch.zeros((batch_size,), dtype=torch.float32, device=device),
            step_idx=torch.zeros((batch_size,), dtype=torch.long, device=device),
        )

    def _compute_salience(
        self,
        obs: Dict[str, torch.Tensor],
        state: AgentState,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Purely ego-centric salience trigger for writing into the episodic ring buffer."""
        ray_hit = obs["ray_hit"]
        ray_dist = obs["ray_dist"]
        ent_type = obs["ent_type"]
        ent_mask = obs["ent_mask"] > 0.5
        key_count = obs["vitals"][:, 8:14].sum(dim=-1)

        has_locked = (ray_hit == 3).any(dim=-1)
        has_door = ((ray_hit == 2) & (ray_dist < 0.35)).any(dim=-1)
        has_key_vis = ((ent_type == 9) & ent_mask).any(dim=-1)
        key_picked = key_count > (state.prev_key_count + 0.5)
        has_key = has_key_vis | key_picked
        is_periodic = (state.step_idx % self.periodic_stride) == 0

        cooldown_ok = (state.step_idx - state.last_salience_step) >= self.salience_cooldown
        salient = (has_locked | has_key) & cooldown_ok
        should_write = salient | is_periodic

        flags = torch.stack(
            [
                has_locked.float(),
                has_door.float(),
                has_key.float(),
                is_periodic.float(),
            ],
            dim=-1,
        )
        return should_write, flags, key_count

    def _update_episodic_buffer(
        self,
        state: AgentState,
        h_write: torch.Tensor,
        should_write: torch.Tensor,
        flags: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mem_keys = state.mem_keys.clone()
        mem_flags = state.mem_flags.clone()
        mem_steps = state.mem_steps.clone()
        mem_mask = state.mem_mask.clone()
        mem_ptr = state.mem_ptr.clone()
        last_sal = state.last_salience_step.clone()

        if should_write.any():
            idx = torch.nonzero(should_write, as_tuple=False).squeeze(-1)
            slots = mem_ptr[idx]
            mem_keys[idx, slots] = h_write.detach()[idx]
            mem_flags[idx, slots] = flags[idx]
            mem_steps[idx, slots] = state.step_idx[idx]
            mem_mask[idx, slots] = 1.0
            mem_ptr[idx] = (slots + 1) % self.num_slots
            salient_only = should_write & ((flags[:, 0] > 0.5) | (flags[:, 2] > 0.5))
            last_sal = torch.where(salient_only, state.step_idx, last_sal)

        return mem_keys, mem_flags, mem_steps, mem_mask, mem_ptr, last_sal

    def forward_step(
        self,
        obs: Dict[str, torch.Tensor],
        state: AgentState,
        action_for_state: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], AgentState]:
        r_emb = self.ray_encoder(obs["ray_dist"], obs["ray_hit"])
        e_emb = self.entity_encoder(obs["ent_feats"], obs["ent_type"], obs["ent_mask"])
        v_in = preprocess_vitals(obs["vitals"], state.prev_action, state.steps_since_use)
        v_emb = self.vitals_encoder(v_in)

        z_t = self.fusion(torch.cat([r_emb, e_emb, v_emb], dim=-1))
        fast_h_next, fast_out = self.fast_mem(z_t, state.fast_h)

        mem_out = self.episodic_attn(
            fast_out,
            state.mem_keys,
            state.mem_flags,
            state.mem_steps,
            state.mem_mask,
            state.step_idx,
        )

        action_logits, gate_logits, gate_probs = self.option_policy(mem_out)
        value = self.critic(mem_out).squeeze(-1)

        should_write, flags, key_count = self._compute_salience(obs, state)
        mem_keys, mem_flags, mem_steps, mem_mask, mem_ptr, last_sal = self._update_episodic_buffer(
            state, fast_out, should_write, flags
        )

        if action_for_state is not None:
            next_prev_action = action_for_state.to(state.prev_action.dtype)
            use_pressed = action_for_state[:, 7] > 0.5
            next_use_steps = torch.where(
                use_pressed,
                torch.zeros_like(state.steps_since_use),
                torch.clamp(state.steps_since_use + 1, max=32),
            )
        else:
            next_prev_action = state.prev_action
            next_use_steps = state.steps_since_use

        next_state = AgentState(
            fast_h=fast_h_next,
            mem_keys=mem_keys,
            mem_flags=mem_flags,
            mem_steps=mem_steps,
            mem_mask=mem_mask,
            mem_ptr=mem_ptr,
            prev_action=next_prev_action,
            steps_since_use=next_use_steps,
            last_salience_step=last_sal,
            prev_key_count=key_count.detach(),
            step_idx=state.step_idx + 1,
        )

        out = {
            "action_logits": action_logits,
            "gate_logits": gate_logits,
            "gate_probs": gate_probs,
            "value": value,
            "hidden": mem_out,
        }
        if self.aux_heads is not None and action_for_state is not None:
            dfp_pred, obj_pred = self.aux_heads(mem_out, action_for_state.to(mem_out.dtype))
            out["dfp_pred"] = dfp_pred
            out["obj_pred"] = obj_pred
        return out, next_state

    def advance_action_state(self, state: AgentState, action: torch.Tensor) -> AgentState:
        action_f = action.to(state.prev_action.dtype)
        use_pressed = action_f[:, 7] > 0.5
        next_use_steps = torch.where(
            use_pressed,
            torch.zeros_like(state.steps_since_use),
            torch.clamp(state.steps_since_use + 1, max=32),
        )
        return AgentState(
            fast_h=state.fast_h,
            mem_keys=state.mem_keys,
            mem_flags=state.mem_flags,
            mem_steps=state.mem_steps,
            mem_mask=state.mem_mask,
            mem_ptr=state.mem_ptr,
            prev_action=action_f,
            steps_since_use=next_use_steps,
            last_salience_step=state.last_salience_step,
            prev_key_count=state.prev_key_count,
            step_idx=state.step_idx,
        )

    def inference_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return state_dict stripped of training-only auxiliary heads."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("aux_heads.")}


def obs_dict_to_tensors(obs: Dict, device: torch.device) -> Dict[str, torch.Tensor]:
    """Convert a single gym observation dict into batched (1, ...) tensors."""
    return {
        "vitals": torch.as_tensor(obs["vitals"], dtype=torch.float32, device=device).unsqueeze(0),
        "ray_dist": torch.as_tensor(obs["rays"]["distance"], dtype=torch.float32, device=device).unsqueeze(0),
        "ray_hit": torch.as_tensor(obs["rays"]["hit_type"], dtype=torch.long, device=device).unsqueeze(0),
        "ent_feats": torch.as_tensor(obs["visible_entities"]["features"], dtype=torch.float32, device=device).unsqueeze(0),
        "ent_type": torch.as_tensor(obs["visible_entities"]["entity_type"], dtype=torch.long, device=device).unsqueeze(0),
        "ent_mask": torch.as_tensor(obs["visible_entities"]["mask"], dtype=torch.float32, device=device).unsqueeze(0),
    }


def batch_obs_list_to_tensors(obs_list, device: torch.device) -> Dict[str, torch.Tensor]:
    """Convert a list of N gym observation dicts into batched (N, ...) tensors."""
    return {
        "vitals": torch.as_tensor(np.stack([o["vitals"] for o in obs_list]), dtype=torch.float32, device=device),
        "ray_dist": torch.as_tensor(np.stack([o["rays"]["distance"] for o in obs_list]), dtype=torch.float32, device=device),
        "ray_hit": torch.as_tensor(np.stack([o["rays"]["hit_type"] for o in obs_list]), dtype=torch.long, device=device),
        "ent_feats": torch.as_tensor(np.stack([o["visible_entities"]["features"] for o in obs_list]), dtype=torch.float32, device=device),
        "ent_type": torch.as_tensor(np.stack([o["visible_entities"]["entity_type"] for o in obs_list]), dtype=torch.long, device=device),
        "ent_mask": torch.as_tensor(np.stack([o["visible_entities"]["mask"] for o in obs_list]), dtype=torch.float32, device=device),
    }
