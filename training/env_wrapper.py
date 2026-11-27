"""Training-only reward shaping & privileged auxiliary-target wrapper for DoomEnv.

Implements:
  1. Fighting threshold gate (default 65% kill ratio) on exit bonus
  2. Gated timer + health scale (only awarded when exit is reached AND fighting threshold is met)
  3. Sector-ID door repetition guard (unique plain doors +0.5, unique locked doors +5.0; 0 on re-open)
  4. Door-bounce penalty (-0.15 on rising-edge USE near a moving door)
  5. Combat, survival, needed pickups, 128-unit tile exploration novelty, and anti-stuck cost
  6. Privileged training-only targets for DFP, Geodesic Objective-Bearing (from maps.py manifest),
     and early-curriculum Nav/Combat option-gate supervision.

NEVER imported by submission/agent.py.
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np

TILE_SIZE = 128.0
KEY_NAME_TO_VITAL_IDX = {
    "blue": 8,    # key_blue_card
    "yellow": 9,  # key_yellow_card
    "red": 10,    # key_red_card
}
# maps.py colour id -> vitals index (1=red, 2=blue, 3=yellow)
MAP_LOCK_TO_VITAL_IDX = {1: 10, 2: 8, 3: 9}


@dataclass
class RewardConfig:
    exit_reward: float = 20.0
    kill_threshold: float = 0.65
    timer_bonus_scale: float = 6.0
    health_bonus_scale: float = 2.0
    key_reward: float = 6.0
    locked_door_reward: float = 5.0
    plain_door_reward: float = 0.5
    door_bounce_penalty: float = -0.15
    kill_reward: float = 1.5
    damage_penalty_scale: float = -0.02
    death_penalty: float = -5.0
    tile_novelty_reward: float = 0.15
    living_cost: float = -0.004
    stuck_penalty: float = -0.02
    stuck_window: int = 8
    stuck_min_disp: float = 16.0
    health_pickup_reward: float = 0.30
    armor_pickup_reward: float = 0.25
    ammo_pickup_reward: float = 0.20


class ShapedDoomWrapper(gym.Wrapper):
    """Wraps doom_env.DoomEnv with our reward system and privileged aux targets."""

    def __init__(
        self,
        env: gym.Env,
        map_meta: Optional[Dict[str, Any]] = None,
        config: Optional[RewardConfig] = None,
    ):
        super().__init__(env)
        self.map_meta = map_meta or {}
        self.cfg = config or RewardConfig()

        # Episode trackers
        self._total_monsters: int = 0
        self._opened_doors: set[int] = set()
        self._visited_tiles: set[Tuple[int, int]] = set()
        self._door_centers: Dict[int, Tuple[float, float]] = {}
        self._pos_history: collections.deque[Tuple[float, float]] = collections.deque(
            maxlen=self.cfg.stuck_window
        )
        self._prev_kills: int = 0
        self._prev_damage: float = 0.0
        self._prev_health: float = 100.0
        self._prev_armor: float = 0.0
        self._prev_ammo_sum: float = 0.0
        self._prev_keys: np.ndarray = np.zeros(6, dtype=np.float32)
        self._prev_action: np.ndarray = np.zeros(9, dtype=np.int8)
        self._reached_waypoints: set[Tuple[int, int]] = set()

    def _init_door_centers(self) -> None:
        self._door_centers.clear()
        if "doors" in self.map_meta:
            for d in self.map_meta["doors"]:
                self._door_centers[int(d["sector"])] = (float(d["x"]), float(d["y"]))
            return
        # Fallback for non-manifest WADs: compute door sector centroids from sector_polygons()
        try:
            priv = self.env.unwrapped.privileged_state()
            door_lock = priv.get("door_lock")
            if door_lock is None:
                return
            for sid, segs in self.env.unwrapped.sector_polygons():
                if sid < len(door_lock) and door_lock[sid] >= 0 and len(segs) > 0:
                    cx = float(0.5 * (segs[:, 0] + segs[:, 2]).mean())
                    cy = float(0.5 * (segs[:, 1] + segs[:, 3]).mean())
                    self._door_centers[int(sid)] = (cx, cy)
        except Exception:
            pass

    def _infer_total_monsters(self) -> int:
        if "monsters" in self.map_meta:
            return int(self.map_meta["monsters"])
        # Fallback: inspect ViZDoom objects at episode start (training only)
        try:
            state = self.env.unwrapped._game.get_state()
            if state is not None and state.objects is not None:
                return sum(1 for o in state.objects if o.category == "Monster")
        except Exception:
            pass
        return 0

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        priv = self.env.unwrapped.privileged_state()

        self._total_monsters = self._infer_total_monsters()
        self._opened_doors.clear()
        self._visited_tiles.clear()
        self._reached_waypoints.clear()
        self._pos_history.clear()
        self._init_door_centers()

        # Mark any doors that start open as already opened
        ceil = priv.get("sector_ceiling")
        dlock = priv.get("door_lock")
        if ceil is not None and dlock is not None:
            for sid in np.flatnonzero(dlock >= 0):
                if float(ceil[sid]) > 8.0:
                    self._opened_doors.add(int(sid))

        x, y = float(priv["x"]), float(priv["y"])
        self._visited_tiles.add((int(math.floor(x / TILE_SIZE)), int(math.floor(y / TILE_SIZE))))
        self._pos_history.append((x, y))

        self._prev_kills = int(priv["kills"])
        self._prev_damage = float(priv["damage_taken"])
        self._prev_health = float(priv["health"])
        self._prev_armor = float(obs["vitals"][1])
        self._prev_ammo_sum = float(np.sum(obs["vitals"][4:8]))
        self._prev_keys = priv["keys"].copy()
        self._prev_action = np.zeros(9, dtype=np.int8)

        info = dict(info)
        info["aux"] = self._build_aux(obs, priv)
        info["total_monsters"] = self._total_monsters
        return obs, info

    def step(self, action):
        act = np.asarray(action, dtype=np.int8)
        obs, _base_reward, terminated, truncated, info = self.env.step(act)
        priv = self.env.unwrapped.privileged_state()
        cfg = self.cfg

        reward = cfg.living_cost
        x, y = float(priv["x"]), float(priv["y"])

        # 1. Tile exploration novelty (matches maps.py TILE=128)
        tile = (int(math.floor(x / TILE_SIZE)), int(math.floor(y / TILE_SIZE)))
        if tile not in self._visited_tiles:
            self._visited_tiles.add(tile)
            reward += cfg.tile_novelty_reward

        # 2. Keycard pickups (one-time via KeyTracker bitmask)
        cur_keys = priv["keys"]
        new_keys = int(np.sum((cur_keys > 0.5) & (self._prev_keys <= 0.5)))
        if new_keys > 0:
            reward += cfg.key_reward * new_keys

        # 3. Sector-ID door repetition guard + door-bounce penalty
        ceil = priv.get("sector_ceiling")
        dlock = priv.get("door_lock")
        if ceil is not None and dlock is not None:
            door_sids = np.flatnonzero(dlock >= 0)
            for sid in door_sids:
                sid_i = int(sid)
                if sid_i not in self._opened_doors and float(ceil[sid_i]) > 8.0:
                    self._opened_doors.add(sid_i)
                    reward += cfg.locked_door_reward if int(dlock[sid_i]) > 0 else cfg.plain_door_reward

            # Door-bounce check: rising-edge USE near a moving door (0.5 < ceiling < 120)
            if act[7] == 1 and self._prev_action[7] == 0:
                for sid in door_sids:
                    sid_i = int(sid)
                    h = float(ceil[sid_i])
                    if 0.5 < h < 120.0:
                        dc = self._door_centers.get(sid_i)
                        if dc is not None and math.hypot(x - dc[0], y - dc[1]) <= 96.0:
                            reward += cfg.door_bounce_penalty
                            break

        # 4. Combat & survival
        kills = int(priv["kills"])
        delta_kills = max(0, kills - self._prev_kills)
        reward += cfg.kill_reward * delta_kills

        dmg = float(priv["damage_taken"])
        delta_dmg = max(0.0, dmg - self._prev_damage)
        reward += cfg.damage_penalty_scale * delta_dmg

        # 5. Needed pickups (prevents wasteful farming)
        health = float(priv["health"])
        armor = float(obs["vitals"][1])
        ammo_sum = float(np.sum(obs["vitals"][4:8]))
        if health > self._prev_health and self._prev_health < 85.0:
            reward += cfg.health_pickup_reward * min(1.0, (health - self._prev_health) / 25.0)
        if armor > self._prev_armor and self._prev_armor < 85.0:
            reward += cfg.armor_pickup_reward * min(1.0, (armor - self._prev_armor) / 50.0)
        if ammo_sum > self._prev_ammo_sum and self._prev_ammo_sum < 100.0:
            reward += cfg.ammo_pickup_reward

        # 6. Anti-stuck displacement check
        self._pos_history.append((x, y))
        if len(self._pos_history) == self.cfg.stuck_window and np.any(act[0:4] == 1):
            ox, oy = self._pos_history[0]
            if math.hypot(x - ox, y - oy) < cfg.stuck_min_disp:
                reward += cfg.stuck_penalty

        # 7. Terminal: Fighting-threshold gated exit + timer/health scale, or death
        kill_ratio = (kills / self._total_monsters) if self._total_monsters > 0 else 1.0
        if priv["dead"]:
            reward += cfg.death_penalty
        elif priv["exit_reached"]:
            if kill_ratio >= cfg.kill_threshold:
                reward += cfg.exit_reward
                time_frac = max(0.0, 1.0 - float(priv["tic"]) / max(1.0, float(priv["episode_ticks"])))
                reward += cfg.timer_bonus_scale * time_frac * min(1.0, kill_ratio)
                reward += cfg.health_bonus_scale * min(1.5, max(0.0, health) / 100.0)
            else:
                frac = kill_ratio / max(1e-6, cfg.kill_threshold)
                reward += cfg.exit_reward * (frac * frac)

        # Update trackers
        self._prev_kills = kills
        self._prev_damage = dmg
        self._prev_health = health
        self._prev_armor = armor
        self._prev_ammo_sum = ammo_sum
        self._prev_keys = cur_keys.copy()
        self._prev_action = act.copy()

        info = dict(info)
        info["aux"] = self._build_aux(obs, priv)
        info["metrics"] = {
            "kills": kills,
            "total_monsters": self._total_monsters,
            "kill_ratio": kill_ratio,
            "threshold_met": float(kill_ratio >= cfg.kill_threshold),
            "exit_reached": float(priv["exit_reached"]),
            "dead": float(priv["dead"]),
            "tiles_explored": len(self._visited_tiles),
            "doors_opened": len(self._opened_doors),
            "keys_collected": int(np.sum(cur_keys > 0.5)),
            "health": health,
            "tic": int(priv["tic"]),
        }
        return obs, float(reward), terminated, truncated, info

    def _active_waypoint(self, priv: Dict[str, Any]) -> Tuple[Optional[Tuple[float, float]], float, float]:
        """Select next geodesic waypoint from maps.py manifest solution (key -> exit)."""
        sol = self.map_meta.get("solution")
        keys_held = priv["keys"]  # vitals[8:14]
        px, py = float(priv["x"]), float(priv["y"])

        if sol:
            # Find first uncompleted leg: key legs skipped once that key is held
            for leg in sol:
                kind = leg["kind"]
                is_key_leg = kind.startswith("key")
                if is_key_leg:
                    colour_id = int(kind[3:])
                    vital_idx = MAP_LOCK_TO_VITAL_IDX.get(colour_id, 10) - 8
                    if keys_held[vital_idx] > 0.5:
                        continue
                tiles = leg["tiles"]
                # Mark nearby tiles as reached and aim at the next ahead tile along the path
                best_idx = 0
                best_d = float("inf")
                for i, (tx, ty) in enumerate(tiles):
                    wx, wy = tx * TILE_SIZE + TILE_SIZE * 0.5, ty * TILE_SIZE + TILE_SIZE * 0.5
                    d = math.hypot(wx - px, wy - py)
                    if d < best_d:
                        best_d = d
                        best_idx = i
                lookahead = min(len(tiles) - 1, best_idx + 2)
                tx, ty = tiles[lookahead]
                target = (tx * TILE_SIZE + TILE_SIZE * 0.5, ty * TILE_SIZE + TILE_SIZE * 0.5)
                return target, (1.0 if is_key_leg else 0.0), (0.0 if is_key_leg else 1.0)

        # Fallback: direct exit coordinate if present in manifest
        if "exit" in self.map_meta:
            ex, ey = self.map_meta["exit"]
            return (float(ex), float(ey)), 0.0, 1.0
        return None, 0.0, 0.0

    def _build_aux(self, obs: Dict[str, Any], priv: Dict[str, Any]) -> Dict[str, np.ndarray]:
        # 1. DFP measurements (6D)
        ammo_norm = float(np.sum(obs["vitals"][4:8])) / 200.0
        dfp_meas = np.array(
            [
                float(priv["health"]) / 100.0,
                float(obs["vitals"][1]) / 100.0,
                ammo_norm,
                float(priv["kills"]) / 5.0,
                float(len(self._visited_tiles)) / 10.0,
                float(np.sum(priv["keys"] > 0.5)) / 3.0,
            ],
            dtype=np.float32,
        )

        # 2. Ego-centric objective bearing target (5D) + valid mask
        wp, is_key_phase, is_exit_phase = self._active_waypoint(priv)
        if wp is not None:
            dx = wp[0] - float(priv["x"])
            dy = wp[1] - float(priv["y"])
            dist = math.hypot(dx, dy)
            heading = math.radians(float(priv["angle"]))
            rel = (math.atan2(dy, dx) - heading + math.pi) % (2.0 * math.pi) - math.pi
            obj_target = np.array(
                [math.sin(rel), math.cos(rel), min(dist / 2048.0, 1.0), is_key_phase, is_exit_phase],
                dtype=np.float32,
            )
            obj_valid = np.float32(1.0)
        else:
            obj_target = np.zeros(5, dtype=np.float32)
            obj_valid = np.float32(0.0)

        # 3. Early-curriculum option-gate supervision target (1.0 if enemy visible or in rays)
        ent_mask = obs["visible_entities"]["mask"] > 0
        ent_type = obs["visible_entities"]["entity_type"]
        enemy_vis = bool(np.any(ent_mask & (ent_type >= 1) & (ent_type <= 4)))
        enemy_ray = bool(np.any(obs["rays"]["hit_type"] == 4))
        combat_target = np.float32(1.0 if (enemy_vis or enemy_ray) else 0.0)

        return {
            "dfp_meas": dfp_meas,
            "obj_target": obj_target,
            "obj_valid": obj_valid,
            "combat_target": combat_target,
        }
