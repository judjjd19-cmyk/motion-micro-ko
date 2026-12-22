"""Differentiable 8-term objective for RE_BOB Activity256 v1.1.
Adds upper-body velocity & acceleration regularization and balanced 6-channel 64f chunk
log-RMS energy consistency so upper-body (rms[3]), knee acceleration (rms[5]), and
low-speed foot ratio (low_gap) stay well inside quality margins during deep training."""
from audit import np
from scipy.interpolate import CubicSpline
import audit as m

S = CubicSpline(np.arange(-2, 257, 2), np.eye(130), axis=0)(np.arange(1, 257))[:, 2:]
UP_R = 0.02     # median upper-body PCA frame velocity (~0.0173)
UP_A_R = 0.012  # median upper-body PCA frame acceleration (~0.0099)

def objective(pred, target, scale, true_pose, weight, torch=None):
    if torch is None:
        mat = S
        cat = lambda xs, axis: np.concatenate(xs, axis)
        stack = lambda xs, axis: np.stack(xs, axis)
        sqrt = np.sqrt
        sinh = np.sinh
        asinh = np.arcsinh
        log = np.log
        mean = lambda x, ax: x.mean(axis=ax)
    else:
        mat = true_pose.new_tensor(S)
        cat = lambda xs, axis: torch.cat(xs, dim=axis)
        stack = lambda xs, axis: torch.stack(xs, dim=axis)
        sqrt = torch.sqrt
        sinh = torch.sinh
        asinh = torch.asinh
        log = torch.log
        mean = lambda x, ax: x.mean(dim=ax)

    def diff(x):
        return x[:, 1:] - x[:, :-1]
    def smooth(x):
        return mean(sqrt(1.0 + x * x) - 1.0, (1, 2))

    u, v = pred
    a, b = target
    delta = (sinh(u) - sinh(a)) * scale
    detail = (sinh(v) - sinh(b)) * scale
    err = mat @ delta + stack((detail, 0 * detail), 2).reshape(-1, 256, 54)

    # Full 54D reconstructed sequence (2 leading past frames + 256 future frames)
    gen_full = true_pose + cat((true_pose[:, :2] * 0, err), 1)

    def signals(z_full):
        lo = z_full[:, :, 3:24]                            # 7 lower-body world joints (21)
        up = z_full[:, :, 24:48]                           # upper-body coordinates (24)
        vel = diff(lo)[:, 1:]                              # (B, 256, 21)
        feet = cat((vel[:, :, 6:12], vel[:, :, 15:21]), 2) # (B, 256, 12)
        knees = diff(diff(lo))                             # (B, 256, 21)
        knees = cat((knees[:, :, 3:6], knees[:, :, 12:15]), 2)
        mag4 = mean(feet.reshape(-1, 64, 4, 4, 3) ** 2, (2, 4))

        up_v = diff(up)[:, 1:]                             # (B, 256, 24)
        up_a = diff(diff(up))                              # (B, 256, 24)

        # 64-frame chunk log-RMS energy across all 6 physical channels:
        # [L_foot, R_foot, pelvis, upper, L_knee, R_knee]
        pelv = vel[:, :, 0:3]
        f_l = mean(vel[:, :, 6:12].reshape(-1, 4, 64, 6) ** 2, (2, 3))
        f_r = mean(vel[:, :, 15:21].reshape(-1, 4, 64, 6) ** 2, (2, 3))
        p_e = mean(pelv.reshape(-1, 4, 64, 3) ** 2, (2, 3))
        u_e = mean(up_v.reshape(-1, 4, 64, 24) ** 2, (2, 3))
        k_l = mean(knees[:, :, 0:3].reshape(-1, 4, 64, 3) ** 2, (2, 3))
        k_r = mean(knees[:, :, 3:6].reshape(-1, 4, 64, 3) ** 2, (2, 3))

        s_lo = 0.5 * log(stack((f_l, f_r, p_e, k_l, k_r), 2) + m.R ** 2)
        s_up = 0.5 * log(u_e[:, :, None] + UP_R ** 2)
        seg_log_e = cat((s_lo[:, :, :3], s_up, s_lo[:, :, 3:]), 2)  # (B, 4, 6)
        return vel, knees, sqrt(mag4 + m.R ** 2), up_v, up_a, seg_log_e

    v1, k1, e1, uv1, ua1, s1 = signals(gen_full)
    v0, k0, e0, uv0, ua0, s0 = signals(true_pose)

    terms = [
        smooth(u - a),
        smooth(v - b),
        smooth(asinh(v1 / m.R) - asinh(v0 / m.R)),
        1.5 * smooth(asinh(k1 / m.R) - asinh(k0 / m.R)),
        2.0 * smooth(asinh(e1 / m.R) - asinh(e0 / m.R)),
        1.5 * smooth(asinh(uv1 / UP_R) - asinh(uv0 / UP_R)),
        1.0 * smooth(asinh(ua1 / UP_A_R) - asinh(ua0 / UP_A_R)),
        3.0 * smooth((s1 - s0) * 3.0),
    ]
    parts = stack(terms, 1)
    use = weight.reshape(-1, 1)
    means = (parts * use).sum(0) / use.sum()
    return means.mean(), means
