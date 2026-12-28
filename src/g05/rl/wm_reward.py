"""Fixed task9 v3.3 world-model progress reward for G0.5 AR GRPO.

Loads the vla-wm V-JEPA 2-AC encoder + ACValuePredictorV31 (task9 v3.3 best)
and scores candidate raw 7D OSC action chunks [G, L, 7] by predicted progress
delta: R = process(transition(z_t, a_{1:L})) - process(z_t).
The reward model is frozen and receives no gradients.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch


class Task9WorldModelReward:
    def __init__(
        self,
        *,
        vla_wm_root: str = "/root/workspace/vla-wm",
        vjepa_checkpoint: str = "/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt",
        world_model_checkpoint: str = "/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale/task9_vjepa_value_v33_scale_seed0_best.pt",
        action_stats_json: str = "/mnt/data/wm_robust_vla_data/jepa_ac/task9_v33_scale/meta_raw_action.json",
        device: str = "cuda",
        action_len: int = 10,
    ):
        root = Path(vla_wm_root)
        for p in (str(root / "src/vjepa2_code"), str(root / "tools")):
            if p not in sys.path:
                sys.path.insert(0, p)
        from src.hub.backbones import _clean_backbone_key, vjepa2_ac_vit_giant
        from src.models.ac_value_predictor_v31 import ACValuePredictorV31
        import src.models.utils.modules as _vj_mod

        _orig = _vj_mod.rotate_queries_or_keys
        _vj_mod.rotate_queries_or_keys = lambda x, pos: _orig(x, pos.to(x.dtype))
        self.device = device
        self.action_len = int(action_len)

        enc, _ = vjepa2_ac_vit_giant(pretrained=False)
        state = torch.load(vjepa_checkpoint, map_location="cpu", weights_only=False)
        enc.load_state_dict(_clean_backbone_key(state["encoder"]), strict=False)
        self.encoder = enc.to(device).eval().to(torch.bfloat16)
        _, base = vjepa2_ac_vit_giant(pretrained=False)
        self.model = ACValuePredictorV31(base).to(device)
        sd = torch.load(world_model_checkpoint, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        if missing:
            raise RuntimeError(f"WM checkpoint missing keys: {missing[:8]} ({len(missing)})")
        self.model.eval()
        for p in list(self.encoder.parameters()) + list(self.model.parameters()):
            p.requires_grad_(False)

        stats = json.loads(Path(action_stats_json).read_text())
        self.action_mean = np.asarray(stats["action_mean"], dtype=np.float32)
        self.action_std = np.maximum(np.asarray(stats["action_std"], dtype=np.float32), 1e-6)
        self.image_mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None].to(torch.bfloat16)
        self.image_std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None].to(torch.bfloat16)
        self.load_info = {"missing": len(missing), "unexpected": len(unexpected)}

    @torch.no_grad()
    def feature(self, frame_hwc_uint8: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(frame_hwc_uint8)).to(self.device).float() / 255.0
        x = x.permute(2, 0, 1).unsqueeze(0)
        x = (x - self.image_mean) / self.image_std
        x = x.unsqueeze(2).repeat(1, 1, 2, 1, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = self.encoder(x).float()
        return y[0].detach().cpu()

    @torch.no_grad()
    def score(self, feature_cpu: torch.Tensor, state7: np.ndarray, raw_actions: np.ndarray) -> Dict[str, np.ndarray]:
        raw_actions = np.asarray(raw_actions, dtype=np.float32)
        if raw_actions.ndim == 2:
            raw_actions = raw_actions[None]
        G, L, D = raw_actions.shape
        if D != 7 or L != self.action_len:
            raise ValueError(f"expected raw actions [G, {self.action_len}, 7], got {raw_actions.shape}")
        v = feature_cpu.to(self.device).float().unsqueeze(0).repeat(G, 1, 1)
        s = torch.from_numpy(np.asarray(state7, dtype=np.float32)).to(self.device)[None].repeat(G, 1)
        raw_t = torch.from_numpy(raw_actions).to(self.device)
        norm_np = (raw_actions - self.action_mean) / self.action_std
        norm_t = torch.from_numpy(norm_np.astype(np.float32)).to(self.device)
        lengths = torch.full((G,), L, dtype=torch.long, device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z0 = self.model.encode(v, s)
            p0 = self.model.process(z0).view(-1).float()
            z1 = self.model.transition(z0, raw_t, norm_t, lengths)
            p1 = self.model.process(z1).view(-1).float()
        delta = (p1 - p0).float().cpu().numpy()
        return {"reward": delta, "p0": p0.cpu().numpy(), "p1": p1.cpu().numpy()}
