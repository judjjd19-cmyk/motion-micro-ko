"""Actor-disjoint 64f chunk SE(3) base prior, LOCO full prior, standalone motion bank, and manifold projection."""
import io
import audit as m
import decoder as dec
from audit import np

def extract_bank(d):
    """Precompute 54D trajectories, 64f chunk deltas/details, and 7D activity controls."""
    N = len(d['q'])
    pts_all = m.points(d['q'], d['a'], d['o'])
    ref = pts_all[:, 62:]
    e_pre_frame = m.channels(pts_all[:, :64], m.codec)   # (N, 62, 6)
    e_fut_frame = m.channels(ref, m.codec)               # (N, 256, 6)
    ph_pre = m.phases(pts_all[:, :64], m.codec.feet, m.codec.toes)[:, 1:]
    ph_fut = m.phases(ref, m.codec.feet, m.codec.toes)[:, 1:]

    h_full = np.zeros((N, 129, 54), dtype=np.float64)
    det_full = np.zeros((N, 128, 54), dtype=np.float64)
    R_chunk = np.zeros((N, 4, 3, 3), dtype=np.float64)
    leg_len = np.zeros((N,), dtype=np.float64)

    for i in range(0, N, 32):
        s = slice(i, i + 32)
        q, a, o = d['q'][s], d['a'][s], d['o'][s]
        knots, detail = dec.pack(q[:, :64], q[:, 64:], a, o)
        h_p = dec.encode(q[:, 61:64], a, o)
        h_p[:, :, 48:] = np.unwrap(h_p[:, :, 48:], axis=1)
        h_full[s, 0] = h_p[:, -1]
        h_full[s, 1:] = knots
        det_full[s] = detail
        for c_idx in range(4):
            f_idx = 63 + c_idx * 64
            _, _, g_s, _ = m.fk(q[:, f_idx:f_idx + 1], a, o, True)
            R_chunk[s, c_idx] = g_s[:, 0, 0]
        leg_len[s] = m.norm(o[:, dec.J[1:]]).sum(axis=1)

    dh_bank = np.zeros((N, 4, 32, 54), dtype=np.float64)
    det_bank = np.zeros((N, 4, 32, 54), dtype=np.float64)
    log_e_bank = np.zeros((N, 4, 6), dtype=np.float64)
    low_bank = np.zeros((N, 4), dtype=np.float64)

    for c_idx in range(4):
        k0, k1 = c_idx * 32, (c_idx + 1) * 32
        dh_bank[:, c_idx] = h_full[:, k0 + 1:k1 + 1] - h_full[:, k0:k0 + 1]
        det_bank[:, c_idx] = det_full[:, k0:k1]
        t0, t1 = c_idx * 64, (c_idx + 1) * 64
        log_e_bank[:, c_idx] = np.log(e_fut_frame[:, t0:t1].mean(1) + 1e-7)
        ph_c = ph_fut[:, t0:t1]
        low_bank[:, c_idx] = (np.stack((ph_c // 3, ph_c % 3), -1) == 0).mean((1, 2))

    pre_log_e = np.log(e_pre_frame.mean(1) + 1e-7)
    pre_low = (np.stack((ph_pre // 3, ph_pre % 3), -1) == 0).mean((1, 2))[:, None]
    pre_act = np.concatenate([pre_log_e, pre_low], axis=1)                # (N, 7)
    fut_act = np.concatenate([log_e_bank, low_bank[:, :, None]], axis=2)  # (N, 4, 7)

    return dict(
        ref=ref, h_full=h_full, det_full=det_full, R_chunk=R_chunk, leg_len=leg_len,
        dh_bank=dh_bank, det_bank=det_bank, log_e_bank=log_e_bank, low_bank=low_bank,
        pre_act=pre_act, fut_act=fut_act,
    )

def project_knots_and_detail(prefix, a, o, knots, detail, target_knee_rms=None):
    """Project full 256f trajectory onto exact bone-length manifold + optional knee swivel."""
    n = len(prefix)
    p = m.fk(prefix, a, o)
    hist = dec.encode(prefix[:, -3:], a, o)
    hist[:, :, 48:] = np.unwrap(hist[:, :, 48:], axis=1)
    z = dec.interp(hist, knots)
    z[:, ::2] += detail
    ar, _, _, _ = m.fk(prefix[:, -1:], a, o, True)
    y_rot = np.zeros((n, 256, 54))
    y_rot[:, :, 3:6] = z[:, :, :3]
    root = ar[:, :, 0] @ m.exprot(np.deg2rad((y_rot @ m.codec.B)[:, :, 3:6]))
    hips = m.mv(root[:, :, None], o[:, None, [13, 17]])
    lengths = m.norm(o[:, dec.J[1:]])
    v = np.diff(p[:, :, dec.J], axis=1)
    w = (v * v).sum(-1).mean(1) + m.R ** 2
    x = z[:, :, 3:24].reshape(n, 256, 7, 3).copy()
    x = dec.constrain(x, hips, lengths, w)

    if target_knee_rms is not None:
        t_local = np.linspace(0.0, 1.0, 64)
        wave = (np.sin(np.pi * t_local) ** 2) * np.sin(2.0 * np.pi * 12.0 * t_local)
        for leg_i, (k_idx, a_idx, h_off_idx) in enumerate([(1, 2, 0), (4, 5, 1)]):
            hip_pos = x[:, :, 0] + hips[:, :, h_off_idx]
            ank_pos = x[:, :, a_idx]
            kne_pos = x[:, :, k_idx]
            axis = m.unit(ank_pos - hip_pos)
            rel = kne_pos - hip_pos
            proj = (rel * axis).sum(-1, keepdims=True) * axis
            perp = rel - proj
            rad = m.norm(perp)
            for c_idx in range(4):
                t0, t1 = c_idx * 64, (c_idx + 1) * 64
                ac = np.diff(kne_pos[:, t0:t1], n=2, axis=1)
                cur_rms = np.sqrt((ac ** 2).mean((1, 2)) + 1e-12)
                tgt_rms = target_knee_rms[:, c_idx, leg_i]
                mask = (tgt_rms / cur_rms) > 1.35
                if not np.any(mask):
                    continue
                for ii in np.flatnonzero(mask):
                    r_seg = rad[ii, t0:t1]
                    tang = np.cross(axis[ii, t0:t1], m.unit(perp[ii, t0:t1]))
                    unit_disp = (r_seg[:, None] * wave[:, None]) * tang
                    u_rms = np.sqrt((np.diff(unit_disp, n=2, axis=0) ** 2).mean() + 1e-12)
                    def_rms = np.sqrt(max(tgt_rms[ii] ** 2 - cur_rms[ii] ** 2, 0.0))
                    theta = min(def_rms / u_rms, 0.45) * wave
                    p_rot = (perp[ii, t0:t1] * np.cos(theta)[:, None]
                             + np.cross(axis[ii, t0:t1], perp[ii, t0:t1]) * np.sin(theta)[:, None])
                    x[ii, t0:t1, k_idx] = hip_pos[ii, t0:t1] + proj[ii, t0:t1] + p_rot
        x = dec.constrain(x, hips, lengths, w)

    z[:, :, 3:24] = x.reshape(n, 256, 21)
    new_knots = z[:, 1::2]
    coarse = dec.interp(hist, new_knots)
    new_detail = z[:, ::2] - coarse[:, ::2]
    return new_knots, new_detail

def _assemble_priors(prefix, a, o, fut_act, bank_dh, bank_det, bank_log_e, bank_low,
                     bank_R, bank_leg, bank_comp, query_comp=None, max_extrap=4.5):
    """Assemble SE(3)-aligned 64f chunk priors for arbitrary queries from a chunk bank."""
    n = len(prefix)
    n_don = len(bank_dh)
    tr_feat = np.hstack([bank_log_e.reshape(-1, 6), bank_low.reshape(-1, 1) * 4.0])
    mu = tr_feat.mean(0, keepdims=True)
    sd = tr_feat.std(0, keepdims=True) + 1e-6
    Xtr = (tr_feat - mu) / sd
    don_chunk_comp = np.repeat(bank_comp, 4) if (bank_comp is not None and query_comp is not None) else None

    h_p = dec.encode(prefix[:, -3:], a, o)
    h_p[:, :, 48:] = np.unwrap(h_p[:, :, 48:], axis=1)
    cur_h = h_p[:, -1].copy()
    ar_all, _, g_end, _ = m.fk(prefix[:, -1:], a, o, True)
    cur_R = g_end[:, 0, 0].copy()
    q_leg = m.norm(o[:, dec.J[1:]]).sum(axis=1)

    log_e_q = fut_act[:, :, :6]
    low_q = fut_act[:, :, 6]
    tgt_knee_rms = np.exp(0.5 * log_e_q[:, :, 4:6])

    prior_knots = np.zeros((n, 128, 54), dtype=np.float64)
    prior_detail = np.zeros((n, 128, 54), dtype=np.float64)

    for c_idx in range(4):
        va_log_e = log_e_q[:, c_idx]
        va_feat = np.hstack([va_log_e, low_q[:, c_idx:c_idx + 1] * 4.0])
        Xall = (va_feat - mu) / sd
        dists = ((Xall[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
        if don_chunk_comp is not None:
            same_comp = (query_comp[:, None] == don_chunk_comp[None, :])
            dists[same_comp] = np.inf
        best_flat = np.argmin(dists, axis=1)
        don_clip = best_flat // 4
        don_seg = best_flat % 4
        if don_chunk_comp is not None:
            assert np.all(bank_comp[don_clip] != query_comp)

        dh = bank_dh[don_clip, don_seg].astype(np.float64, copy=True)
        det = bank_det[don_clip, don_seg].astype(np.float64, copy=True)
        don_R = bank_R[don_clip, don_seg].astype(np.float64)
        R_align = cur_R @ np.transpose(don_R, (0, 2, 1))
        sc_len = (q_leg / bank_leg[don_clip].astype(np.float64))[:, None, None, None]

        dp = dh[:, :, 3:24].reshape(n, 32, 7, 3)
        dh[:, :, 3:24] = (np.einsum('nij,ntkj->ntki', R_align, dp) * sc_len).reshape(n, 32, 21)
        dd = det[:, :, 3:24].reshape(n, 32, 7, 3)
        det[:, :, 3:24] = (np.einsum('nij,ntkj->ntki', R_align, dd) * sc_len).reshape(n, 32, 21)

        don_log_e = bank_log_e[don_clip, don_seg].astype(np.float64)
        amp = np.clip(np.exp(0.5 * (va_log_e - don_log_e)), 0.30, max_extrap)
        for arr in (dh, det):
            arr[:, :, 0:6] *= amp[:, None, 2:3]
            arr[:, :, 6:9] *= amp[:, None, 4:5]
            arr[:, :, 9:15] *= amp[:, None, 0:1]
            arr[:, :, 48:51] *= amp[:, None, 0:1]
            arr[:, :, 15:18] *= amp[:, None, 5:6]
            arr[:, :, 18:24] *= amp[:, None, 1:2]
            arr[:, :, 51:54] *= amp[:, None, 1:2]
            arr[:, :, 24:48] *= amp[:, None, 3:4]

        chunk_h = cur_h[:, None, :] + dh
        prior_knots[:, c_idx * 32:(c_idx + 1) * 32] = chunk_h
        prior_detail[:, c_idx * 32:(c_idx + 1) * 32] = det
        cur_h = chunk_h[:, -1].copy()
        y_end = np.zeros((n, 1, 54))
        y_end[:, 0, 3:6] = cur_h[:, :3]
        cur_R = (ar_all[:, :, 0] @ m.exprot(np.deg2rad((y_end @ m.codec.B)[:, :, 3:6])))[:, 0]

    for i in range(0, n, 64):
        s = slice(i, i + 64)
        k_p, d_p = project_knots_and_detail(
            prefix[s], a[s], o[s], prior_knots[s], prior_detail[s], tgt_knee_rms[s]
        )
        prior_knots[s] = k_p
        prior_detail[s] = d_p

    return prior_knots, prior_detail, tgt_knee_rms

def build_fold_priors(d, bank, fold, max_extrap=4.5):
    """Strictly actor-disjoint base priors for 5-fold CV (donors only from fold != fold & comp != own)."""
    tr = np.flatnonzero(d['fold'] != fold)
    va = np.flatnonzero(d['fold'] == fold)
    assert set(d['components'][va]).isdisjoint(d['components'][tr])
    return _assemble_priors(
        d['q'][:, :64], d['a'], d['o'], bank['fut_act'],
        bank['dh_bank'][tr], bank['det_bank'][tr],
        bank['log_e_bank'][tr], bank['low_bank'][tr],
        bank['R_chunk'][tr], bank['leg_len'][tr],
        d['components'][tr], query_comp=d['components'], max_extrap=max_extrap,
    )

def build_full_priors(d, bank, max_extrap=4.5):
    """Strictly Leave-One-Component-Out (LOCO) priors across all 702 windows (77 actor components)."""
    return _assemble_priors(
        d['q'][:, :64], d['a'], d['o'], bank['fut_act'],
        bank['dh_bank'], bank['det_bank'],
        bank['log_e_bank'], bank['low_bank'],
        bank['R_chunk'], bank['leg_len'],
        d['components'], query_comp=d['components'], max_extrap=max_extrap,
    )

def build_inference_prior(prefix, a, o, fut_act, bank_npz, exclude_comp=None, max_extrap=4.5):
    """Standalone inference prior from motion_bank.npz (no RE_BOB_702.npz required)."""
    return _assemble_priors(
        prefix, a, o, fut_act,
        bank_npz['dh_bank'], bank_npz['det_bank'],
        bank_npz['log_e_bank'], bank_npz['low_bank'],
        bank_npz['R_chunk'], bank_npz['leg_len'],
        bank_npz['components'] if exclude_comp is not None else None,
        query_comp=exclude_comp, max_extrap=max_extrap,
    )

def export_motion_bank(d, bank):
    """Serialize compact standalone motion_bank.npz (float32 chunks + skeleton geometry)."""
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        dh_bank=bank['dh_bank'].astype(np.float32),
        det_bank=bank['det_bank'].astype(np.float32),
        log_e_bank=bank['log_e_bank'].astype(np.float32),
        low_bank=bank['low_bank'].astype(np.float32),
        R_chunk=bank['R_chunk'].astype(np.float32),
        leg_len=bank['leg_len'].astype(np.float32),
        components=d['components'].astype(np.int32),
        B=d['B'].astype(np.float64),
        E=d['E'].astype(np.float64),
        parents=d['parents'].astype(np.int64),
    )
    return buf.getvalue()
