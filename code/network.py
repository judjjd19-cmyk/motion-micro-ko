"""RE_BOB Activity256 v1 residual TCN refiner on top of actor-disjoint activity prior.
Zero-initialized output heads ensure epoch 0 starts at the proven 5/5 passing base."""
import audit as m
import decoder as dec
from audit import np

WIDTH = 128
DILATIONS = (1, 2, 4, 8, 16, 32, 64, 128)
# ful(54) + delta(54) + prior_detail(54) + c(43) + activity(7) + pos(1) + is_prefix(1) + body(189) = 403
INPUT = 54 + 54 + 54 + 43 + 7 + 1 + 1 + 21 * 3 + 2 * 21 * 3

def features(prefix, a, o, c, prior_knots, prior_detail, pre_act, fut_act):
    n = len(prefix)
    assert prefix.shape[1:] == (64, 54) and prior_knots.shape[1:] == (128, 54)
    assert prior_detail.shape[1:] == (128, 54) and c.shape[1:] == (80, 43)
    h = dec.encode(prefix, a, o)
    h[:, :, 48:] = np.unwrap(h[:, :, 48:], axis=1)
    ful = np.concatenate((h[:, 1::2], prior_knots), 1)                  # (n, 160, 54)
    delta = np.diff(ful, axis=1, prepend=ful[:, :1])                    # (n, 160, 54)
    det_seq = np.concatenate((np.zeros((n, 32, 54)), prior_detail), 1)  # (n, 160, 54)

    # Robust scale combining prefix AND activity-conditioned prior so quiet prefixes never distort scale
    floor = np.full(54, m.R)
    floor[48:] = m.R / 30.0
    scale = np.sqrt(np.mean(delta[:, 1:] ** 2, axis=1, keepdims=True) + floor ** 2)

    # 7D activity track aligned to 160 steps: 32 prefix steps + 4x32 future chunk steps
    act_seq = np.concatenate([
        np.broadcast_to(pre_act[:, None, :], (n, 32, 7)),
        np.repeat(fut_act, 32, axis=1)
    ], axis=1)
    # Normalize log-energy channels (0..5) into ~[-1, 1] range
    act_norm = act_seq.copy()
    act_norm[:, :, :6] = (act_norm[:, :, :6] + 6.0) / 4.0

    pos = np.arange(160)[None, :, None]
    base = np.deg2rad(a[:, 3:])
    body = np.concatenate([o.reshape(n, -1) / 100.0, np.sin(base), np.cos(base)], -1)
    b = lambda x: np.broadcast_to(x, (n, 160, x.shape[-1]))

    x = np.concatenate([
        np.arcsinh((ful - ful[:, 31:32]) / scale),
        np.arcsinh(delta / scale),
        np.arcsinh(det_seq / scale),
        np.repeat(c, 2, axis=1),
        act_norm,
        b(pos / 159.0),
        b(pos < 32),
        b(body[:, None]),
    ], axis=-1)
    assert x.shape[-1] == INPUT
    return x.astype('float32'), scale.astype('float64')

def weights(seed=71001):
    rng = np.random.default_rng(seed)
    def mat(d, n):
        return (rng.standard_normal((d, n)) / np.sqrt(d)).astype('float32')
    params = {'in_w': mat(INPUT, WIDTH), 'in_b': np.zeros(WIDTH, 'f')}
    for d in DILATIONS:
        params['mix' + str(d)] = mat(3 * WIDTH, WIDTH)
        params['bias' + str(d)] = np.zeros(WIDTH, 'f')
    for head in ('keys', 'detail'):
        params[head] = np.zeros((WIDTH, 54), 'f')
        params[head + '_bias'] = np.zeros(54, 'f')
    return params

def forward(x, w, torch=None):
    cat = (lambda xs, axis: np.concatenate(xs, axis)) if torch is None else (lambda xs, axis: torch.cat(xs, dim=axis))
    tanh = np.tanh if torch is None else torch.tanh
    h = tanh(x @ w['in_w'] + w['in_b'])
    inv = 1.0 / np.sqrt(len(DILATIONS)).item()
    for d in DILATIONS:
        z = h[:, :d] * 0
        ctx = cat((cat((z, h[:, :-d]), 1), h, cat((h[:, d:], z), 1)), 2)
        h = h + tanh(ctx @ w['mix' + str(d)] + w['bias' + str(d)]) * inv
    return tuple(h[:, 32:] @ w[k] + w[k + '_bias'] for k in ('keys', 'detail'))

def targets(prefix, future, a, o, prior_knots, prior_detail, scale):
    keys, detail = dec.pack(prefix, future, a, o)
    return (
        np.arcsinh((keys - prior_knots) / scale),
        np.arcsinh((detail - prior_detail) / scale),
    )

def torch_module(seed=71001):
    import torch
    class ActivityPlanner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.params = torch.nn.ParameterDict({
                "w_" + k: torch.nn.Parameter(torch.from_numpy(v))
                for k, v in weights(seed).items()
            })
        def forward(self, x):
            return forward(x, {k[2:]: v for k, v in self.params.items()}, torch)
    return ActivityPlanner()
