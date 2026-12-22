"""Standalone single-model inference for RE_BOB Activity256 v1.1.
Requires only model.pt (or weights.npz) and motion_bank.npz — no RE_BOB_702.npz needed."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

import audit as m
import decoder as dec
import activity_prior as ap
import network as net
from kinematics import PhysicalCodec, names

EMOTIONS = ("neutral", "happy", "sad", "angry", "surprise", "disgust", "fear", "unknown")
ROLE_FROM_TAG = np.array([0, 1, 2, 3, 4, 4], dtype=np.int8)

def make_control_block(own=0, partner=0, own_text="", own_emotion="neutral",
                       own_elapsed=0.0, partner_elapsed=0.0):
    """Build one 4-frame (0.133s) 43D causal control vector."""
    assert own in (0, 1, 2) and partner in (0, 1, 2)
    role = own + 2 * partner if (own < 2 and partner < 2) else (4 if own == 0 and partner == 2 else 5)
    c = np.zeros(43, dtype=np.float32)
    c[ROLE_FROM_TAG[role]] = 1.0
    c[5 + own] = 1.0
    c[8 + partner] = 1.0
    emo_norm = "neutral" if str(own_emotion or "neutral").strip().lower() == "normal" else str(own_emotion or "unknown").strip().lower()
    e_own = 0 if own == 0 else (EMOTIONS.index(emo_norm) if own == 1 and emo_norm in EMOTIONS else 7)
    c[11 + e_own] = 1.0
    c[19 + (0 if partner == 0 else 7)] = 1.0
    if own == 1:
        if own_text:
            c[27:32] = [
                np.log1p(len(own_text)),
                np.log1p(sum("\uac00" <= ch <= "\ud7a3" for ch in own_text)),
                np.log1p(sum(own_text.count(p) for p in ",.;:!?")),
                float("?" in own_text),
                float("!" in own_text),
            ]
        c[34] = np.clip(float(own_elapsed), 0.0, 5.0)
    if partner == 1:
        c[42] = np.clip(float(partner_elapsed), 0.0, 5.0)
    return c

class Activity256Generator:
    """Standalone 256-frame 54-DoF motion generator."""
    def __init__(self, model_path, bank_path, device="cpu"):
        self.device = torch.device(device)
        with np.load(Path(bank_path), allow_pickle=False) as f:
            self.bank = {k: f[k] for k in f.files}
        m.codec = PhysicalCodec(SimpleNamespace(
            B=self.bank["B"].astype(float),
            E=self.bank["E"].astype(float),
            sk=SimpleNamespace(names=names, parents=self.bank["parents"].tolist()),
        ))
        self.model = net.torch_module().to(self.device)
        ckpt = torch.load(Path(model_path), map_location=self.device, weights_only=True)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    @torch.no_grad()
    def generate(self, prefix, a, o, c, fut_act, exclude_comp=None):
        """Generate 256 future frames of 54-DoF motion.
        Inputs:
          prefix:  (N, 64, 54) float64
          a:       (N, 66)     float64
          o:       (N, 21, 3)  float64
          c:       (N, 80, 43) float32/float64
          fut_act: (N, 4, 7)   float64  [6ch log-energy + low ratio per 64f chunk]
        Returns:
          out_q:   (N, 256, 54) final 54-DoF pose sequence
          plan:    (N, 256)     emitted bilateral foot phase codes
        """
        prefix = np.asarray(prefix, dtype=np.float64)
        a = np.asarray(a, dtype=np.float64)
        o = np.asarray(o, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64)
        fut_act = np.asarray(fut_act, dtype=np.float64)

        pts_pre = m.points(prefix, a, o)
        e_pre = m.channels(pts_pre, m.codec).mean(1)
        ph_pre = m.phases(pts_pre, m.codec.feet, m.codec.toes)[:, 1:]
        pre_low = (np.stack((ph_pre // 3, ph_pre % 3), -1) == 0).mean((1, 2))[:, None]
        pre_act = np.concatenate([np.log(e_pre + 1e-7), pre_low], axis=1)

        pk, pd, tgt_knee = ap.build_inference_prior(
            prefix, a, o, fut_act, self.bank, exclude_comp=exclude_comp
        )
        x, scale = net.features(prefix, a, o, c, pk, pd, pre_act, fut_act)
        u, v = [t.cpu().numpy() for t in self.model(torch.from_numpy(x).to(self.device))]
        keys = pk + scale * np.sinh(u)
        detail = pd + scale * np.sinh(v)

        k_proj, d_proj = ap.project_knots_and_detail(prefix, a, o, keys, detail, tgt_knee)
        raw_q, plan = dec.decode(prefix, a, o, k_proj, d_proj)
        raw_p = m.points(raw_q, a, o)
        out_q, _ = dec.project(raw_q, a, o, raw_p.copy(), plan)
        return out_q[:, 2:], plan
