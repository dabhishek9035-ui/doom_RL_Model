"""Official DoomAgent entry point for Track 1 ("Can It Play DOOM?").

Conforms strictly to docs/CONTRACT.md §6:
  - Pure neural inference (no hardcoded scripts, pathfinders, or aimbots)
  - Loads inference-only weights once in __init__ from submission/weights/model.pt
  - Clears all recurrent and episodic memory state in reset()
  - Returns MultiBinary(9) np.ndarray in {0, 1} from act()
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

# Ensure sibling model.py is importable regardless of working directory
_SUBMISSION_DIR = Path(__file__).resolve().parent
if str(_SUBMISSION_DIR) not in sys.path:
    sys.path.insert(0, str(_SUBMISSION_DIR))

from model import DualMemoryDoomPolicy, obs_dict_to_tensors  # noqa: E402


class DoomAgent:
    def __init__(self, observation_space, action_space, device: str = "cpu"):
        self.observation_space = observation_space
        self.action_space = action_space
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

        self.model = DualMemoryDoomPolicy(
            d_model=144,
            num_slots=64,
            periodic_stride=12,
            salience_cooldown=4,
            include_aux=False,
        ).to(self.device)
        self.model.eval()

        weights_path = _SUBMISSION_DIR / "weights" / "model.pt"
        if weights_path.is_file():
            ckpt = torch.load(weights_path, map_location=self.device, weights_only=True)
            state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            self.model.load_state_dict(state_dict, strict=True)
        else:
            print(
                f"[DoomAgent] WARNING: weights not found at {weights_path}; running with random weights.",
                file=sys.stderr,
            )

        self._state = None
        self.reset()

    def reset(self) -> None:
        self._state = self.model.init_state(batch_size=1, device=self.device)

    @torch.inference_mode()
    def act(self, observation: dict) -> np.ndarray:
        if self._state is None:
            self.reset()

        obs_t = obs_dict_to_tensors(observation, self.device)
        out, next_state = self.model.forward_step(obs_t, self._state, action_for_state=None)
        logits = out["action_logits"]  # (1, 9)

        # Deterministic Bernoulli decision at p > 0.5 (logit > 0.0)
        action_t = (logits > 0.0).to(torch.float32)
        self._state = self.model.advance_action_state(next_state, action_t)
        return action_t.squeeze(0).cpu().numpy().astype(np.int8)
