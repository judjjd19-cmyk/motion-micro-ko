"""RE_BOB Activity256 v1.1 — 5-fold leak-free CV + Full-702 final single model & standalone bank export."""
import audit as m, decoder as dec, activity_prior as ap, network as net, objective, score, infer
import json, math, time, zipfile, hashlib, os, io, re, tempfile, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

NAME = 'RE_BOB_702.npz'
OUTPUT = 'RE_BOB/Activity256_v1_1'
FILES = ['audit.py', 'kinematics.py', 'decoder.py', 'activity_prior.py',
         'network.py', 'objective.py', 'score.py', 'infer.py', 'train.py']
BASE = Path(__file__).resolve().parent
VERSION = hashlib.sha256(b''.join((BASE / k).read_bytes() for k in FILES)).hexdigest()
BATCH = 32
LR = 0.0002
PATIENCE = 5
SEED = 71001
N_LOSS_TERMS = 8

def locate(root):
    pattern = re.compile(r'RE_BOB_702(?:\s*\(\d+\))?\.npz', re.I)
    checked = set()
    def paths():
        yield root / NAME
        yield root / 'RE_BOB' / NAME
        for folder, dirs, names in os.walk(root, followlinks=False):
            dirs.sort()
            for n in sorted(names, key=lambda x: (x != NAME, x)):
                if pattern.fullmatch(n):
                    yield Path(folder) / n
    print('내 드라이브에서 데이터 확인 중', flush=True)
    for p in paths():
        if p in checked:
            continue
        checked.add(p)
        try:
            if not p.is_file() or p.stat().st_size != 41014860:
                continue
            data = p.read_bytes()
        except OSError:
            continue
        if hashlib.sha256(data).hexdigest() == m.SHA:
            local = BASE / NAME
            local.write_bytes(data)
            print('데이터 확인 완료 ·', p.relative_to(root), flush=True)
            return local
    raise FileNotFoundError('원본 RE_BOB_702.npz를 찾지 못했습니다. 내 드라이브에 업로드 후 다시 실행하세요.')

def verify_data(d):
    assert d['q'].shape == (702, 320, 54) and d['c'].shape == (702, 80, 43)
    assert np.bincount(d['fold']).tolist() == [148, 140, 141, 135, 138]
    assert np.all(d['weight'] > 0) and all(np.isfinite(x).all() for x in d.values())
    assert len(np.unique(d['components'])) == 77
    for f in range(5):
        assert set(d['components'][d['fold'] == f]).isdisjoint(d['components'][d['fold'] != f])

def _pack_arrays(d, bank, prior_knots, prior_detail, tgt_knee_rms):
    batches = []
    for i in range(0, len(d['q']), 32):
        s = slice(i, i + 32)
        q, a, o, c = [d[k][s] for k in ('q', 'a', 'o', 'c')]
        history = q[:, :64].copy()
        pk, pd = prior_knots[s], prior_detail[s]
        feats, scale = net.features(history, a, o, c, pk, pd, bank['pre_act'][s], bank['fut_act'][s])
        u_tgt, v_tgt = net.targets(history, q[:, 64:], a, o, pk, pd, scale)
        truth = dec.encode(q[:, 62:], a, o)
        batches.append((feats, scale, u_tgt, v_tgt, truth, d['weight'][s], pk, pd, tgt_knee_rms[s]))
    arrays = tuple(np.concatenate(part) for part in zip(*batches))
    if not all(np.isfinite(t).all() for t in arrays):
        raise ValueError('전처리 결과에 유효하지 않은 값이 있습니다.')
    return arrays

def prepare_fold(d, bank, fold):
    prior_knots, prior_detail, tgt_knee_rms = ap.build_fold_priors(d, bank, fold)
    return _pack_arrays(d, bank, prior_knots, prior_detail, tgt_knee_rms)

def prepare_full(d, bank):
    prior_knots, prior_detail, tgt_knee_rms = ap.build_full_priors(d, bank)
    return _pack_arrays(d, bank, prior_knots, prior_detail, tgt_knee_rms)

def cpu_weights(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

def build(device):
    model = net.torch_module(SEED).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    return model, opt

def values(arrays, ids, device):
    return tuple(torch.from_numpy(np.ascontiguousarray(x[ids])).to(device) for x in arrays[:6])

def forward(model, b):
    x, s, u, v, p, w = b
    pred = tuple(y.double() for y in model(x))
    loss, parts = objective.objective(pred, (u, v), s, p, w, torch)
    if not torch.isfinite(loss).item():
        raise FloatingPointError('손실이 유한하지 않습니다.')
    return loss, parts, pred

def preflight(d, arr, tag, ids, device):
    model, _ = build(device)
    sub = ids[:BATCH]
    org = cpu_weights(model)
    b = values(arr, sub, device)
    loss, parts, heads = forward(model, b)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.parameters())
    assert all(model.params['w_' + k].grad.abs().sum().item() > 0 for k in ('keys', 'detail'))
    h = tuple(x.detach().cpu().numpy() for x in heads)
    check = objective.objective(h, (arr[2][sub], arr[3][sub]), arr[1][sub], arr[4][sub], arr[5][sub])[0]
    assert np.isclose(loss.item(), check, rtol=1e-5)
    assert all(torch.equal(a, org[k]) for k, a in cpu_weights(model).items())
    print(f'사전 검사 통과 · {tag} · 역전파/수치일치 확인 · 가중치 갱신 0회', flush=True)

def train_epoch(model, opt, arr, ids, seed_tag, epoch, device):
    model.train()
    order = np.random.default_rng([SEED, seed_tag, epoch]).permutation(ids)
    total = 0.0; den = 0.0; steps = 0
    for i in range(0, len(order), BATCH):
        idx = order[i:i + BATCH]
        opt.zero_grad(set_to_none=True)
        loss, _, _ = forward(model, values(arr, idx, device))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        w = float(arr[5][idx].sum())
        total += loss.item() * w
        den += w
        steps += 1
    return total / den, steps

@torch.no_grad()
def validate(model, d, arr, ids, ref, device):
    model.eval()
    outs = []; totals = np.zeros(N_LOSS_TERMS); den = 0.0
    for i in range(0, len(ids), BATCH):
        idx = ids[i:i + BATCH]
        inputs = values(arr, idx, device)
        loss, parts, pred = forward(model, inputs)
        w = float(arr[5][idx].sum())
        totals += parts.cpu().numpy() * w
        den += w
        outs.append(tuple(x.cpu().numpy() for x in pred))
    u, v = [np.concatenate(z) for z in zip(*outs)]
    a, o = d['a'][ids], d['o'][ids]
    scale = arr[1][ids]
    keys = arr[6][ids] + scale * np.sinh(u)
    detail = arr[7][ids] + scale * np.sinh(v)
    tgt_knee = arr[8][ids]

    raw = []; wanted = []
    for i in range(0, len(ids), 16):
        s = slice(i, i + 16)
        pref = d['q'][ids[s], :64]
        k_proj, d_proj = ap.project_knots_and_detail(pref, a[s], o[s], keys[s], detail[s], tgt_knee[s])
        z, plan = dec.decode(pref, a[s], o[s], k_proj, d_proj)
        raw.append(z); wanted.append(plan)
    z = np.concatenate(raw); plan = np.concatenate(wanted)
    p = m.points(z, a, o)
    y, out = dec.project(z, a, o, p.copy(), plan)
    if not np.isfinite(out).all():
        raise FloatingPointError('생성 좌표 오류')
    report = {str(n): score.score(ref, p, out, d['weight'][ids], plan, ids, n) for n in (64, 256)}
    return dict(
        loss=float((totals / den).mean()),
        parts=(totals / den).tolist(),
        passed=all(x['screen_ok'] for x in report.values()),
        metrics=report
    ), y[:, 2:], plan

def display_line(r):
    def lr(key):
        return '/'.join(f'{v * 100:.1f}%' for v in r['metrics']['256']['out'][key])
    flags = '/'.join('통과' if r['metrics'][k]['screen_ok'] else '미달' for k in ('64', '256'))
    rms = r['metrics']['256']['out']['rms']
    return (f"검증 {r['loss']:.5f} · 64/256 {flags} · 큰 {lr('large')} · 작은 {lr('small')} "
            f"· 상체 {rms[3]*100:.1f}% · 오른무릎 {rms[5]*100:.1f}% · lowgap {r['metrics']['64']['out']['low_gap']:.3f}/{r['metrics']['256']['out']['low_gap']:.3f}")

def write_file(path, blob):
    dst = path.with_name('.' + path.name + '.partial')
    with dst.open('wb') as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    if dst.stat().st_size != len(blob):
        raise IOError('드라이브 저장 크기가 다릅니다.')
    os.replace(dst, path)

def dump(z):
    return json.dumps(z, ensure_ascii=False, allow_nan=False, indent=1).encode()

def encode_state(st):
    b = io.BytesIO()
    torch.save(st, b)
    return b.getvalue()

def read_state(path, expected_fold):
    st = torch.load(io.BytesIO(path.read_bytes()), map_location='cpu', weights_only=True)
    if (st['version'], st['sha'], st['fold']) != (VERSION, m.SHA, expected_fold):
        raise RuntimeError('다른 코드 또는 데이터의 저장본입니다.')
    return st

def save_latest(folder, st, model, opt):
    payload = dict(st, model=cpu_weights(model), optimizer=opt.state_dict())
    blob = encode_state(payload)
    dst = folder / f"latest_{st['epoch'] % 2}.pt"
    write_file(dst, blob)
    if hashlib.sha256(dst.read_bytes()).digest() != hashlib.sha256(blob).digest():
        raise IOError('저장본 무결성 확인 실패')

def resume(folder, fold_id, model, opt):
    found = []
    for path in folder.glob('latest_[01].pt'):
        try:
            found.append(read_state(path, fold_id))
        except Exception as e:
            print('불완전한 저장본 제외 ·', path.name, str(e)[:120], flush=True)
    if not found:
        if list(folder.glob('latest_[01].pt')):
            raise IOError('복구 가능한 저장본이 없습니다.')
        return None
    st = max(found, key=lambda s: s['epoch'])
    model.load_state_dict(st.pop('model'), strict=True)
    opt.load_state_dict(st.pop('optimizer'))
    print(f"분할 {fold_id} 재개 · {st['epoch']}에폭 · 누적 {st['steps']:,}스텝", flush=True)
    return st

def prefer(rec, best):
    return best is None or (not rec['passed'], rec['loss']) < (not best['passed'], best['loss'])

def decide(st, rec, opt):
    best = st['best']
    take = prefer(rec, best)
    progress = (
        best is None
        or (rec['passed'] and not best['passed'])
        or (rec['passed'] == best['passed'] and rec['loss'] < st['reference'] * (1.0 - 1e-3))
    )
    if progress:
        st['reference'] = rec['loss']
        st['stale'] = 0
    else:
        st['stale'] += 1
    note = '최고 갱신' if take else '기록 유지'
    if st['stale'] >= PATIENCE:
        if st['drops'] < 2:
            for g in opt.param_groups:
                g['lr'] *= 0.5
            st['drops'] += 1
            st['stale'] = 0
            note += ' · 학습률 절반'
        else:
            st['stop'] = True
            note += ' · 두 차례 학습률 조정 후 정체 종료'
    return take, note

def complete_fold(folder, st, model, arr, d, ids, ref, device):
    model.load_state_dict(st['best_weights'])
    rec, y, plan = validate(model, d, arr, ids, ref, device)
    orig = st['best']
    if not math.isclose(rec['loss'], orig['loss'], rel_tol=1e-4, abs_tol=1e-7):
        raise ValueError('저장된 최적 모델과 재평가 결과가 다릅니다.')
    best = {k: st[k] for k in ('sha', 'version', 'fold', 'best_epoch', 'best_step')}
    best['model'] = st['best_weights']
    write_file(folder / 'best.pt', encode_state(best))
    check = read_state(folder / 'best.pt', st['fold'])
    assert all(torch.equal(v, check['model'][k]) for k, v in st['best_weights'].items())
    b = io.BytesIO()
    np.savez_compressed(b, **{k[2:]: v.detach().cpu().numpy() for k, v in model.params.items()})
    write_file(folder / 'weights.npz', b.getvalue())
    b = io.BytesIO()
    np.savez_compressed(b, row=ids, generated=y, plan=plan, anchor=d['a'][ids], offsets=d['o'][ids])
    write_file(folder / 'generated.npz', b.getvalue())
    write_file(folder / 'history.json', dump(st['history']))
    summary = dict(
        sha=m.SHA, version=VERSION, fold=st['fold'], epochs=st['epoch'], steps=st['steps'],
        best_epoch=st['best_epoch'], best_step=st['best_step'], baseline=st['baseline'], recheck=rec,
        better_loss=rec['loss'] < st['baseline']['loss'],
        passed=bool(rec['passed'] and orig['passed']),
        train_count=len(d['q']) - len(ids), validation_count=len(ids)
    )
    summary['hashes'] = {k: hashlib.sha256((folder / k).read_bytes()).hexdigest()
                         for k in ['best.pt', 'weights.npz', 'generated.npz', 'history.json']}
    write_file(folder / 'done.json', dump(summary))
    print(f"분할 {st['fold']} 완료 · 최고 {st['best_step']:,}스텝 · {display_line(rec)}", flush=True)
    return summary

def finished_fold(folder, f):
    path = folder / 'done.json'
    if not path.exists():
        return None
    try:
        info = json.loads(path.read_bytes())
        assert (info['version'], info['sha'], info['fold']) == (VERSION, m.SHA, f)
        for k in ('best.pt', 'weights.npz', 'generated.npz', 'history.json'):
            assert hashlib.sha256((folder / k).read_bytes()).hexdigest() == info['hashes'][k]
        return info
    except Exception:
        if list(folder.glob('latest_[01].pt')):
            print('결과 파일 검사 실패 · 저장된 상태에서 재내보내기', flush=True)
            return None
        raise

def fit_fold(root, d, bank, device, f, max_epochs=None):
    folder = root / f'fold_{f}'
    folder.mkdir(exist_ok=True)
    tr = np.flatnonzero(d['fold'] != f)
    ids = np.flatnonzero(d['fold'] == f)
    print(f'분할 {f} · 학습 {len(tr)}개 · 반복 검증 {len(ids)}개 · 타 인물 64f 기준선 생성 중', flush=True)
    arr = prepare_fold(d, bank, f)
    preflight(d, arr, f'분할 {f}', tr, device)
    model, opt = build(device)
    st = resume(folder, f, model, opt)
    ref = bank['ref'][ids]
    if st is None:
        base = validate(model, d, arr, ids, ref, device)[0]
        print('학습 전 기준 · ' + display_line(base), flush=True)
        st = dict(
            version=VERSION, sha=m.SHA, fold=f, epoch=0, steps=0,
            baseline=base, best=None, history=[],
            drops=0, stale=0, reference=base['loss'], stop=False
        )
    while not st['stop']:
        if max_epochs is not None and st['epoch'] >= max_epochs:
            st['stop'] = True
            break
        epoch = st['epoch'] + 1
        rate = opt.param_groups[0]['lr']
        trainloss, count = train_epoch(model, opt, arr, tr, f, epoch, device)
        rec = validate(model, d, arr, ids, ref, device)[0]
        take, note = decide(st, rec, opt)
        st['epoch'] = epoch
        st['steps'] += count
        if take:
            st.update(best=rec, best_epoch=epoch, best_step=st['steps'], best_weights=cpu_weights(model))
        st['history'].append(dict(
            epoch=epoch, step=st['steps'], learning_rate=rate,
            train_loss=trainloss, validation=rec, note=note
        ))
        save_latest(folder, st, model, opt)
        print(f"분할 {f} · {epoch}에폭 · {st['steps']:,}스텝 · 학습 {trainloss:.5f} · {display_line(rec)} · {note} · 저장됨", flush=True)
    return complete_fold(folder, st, model, arr, d, ids, ref, device)

def finished_full(folder):
    path = folder / 'done.json'
    if not path.exists():
        return None
    try:
        info = json.loads(path.read_bytes())
        assert (info['version'], info['sha'], info['fold']) == (VERSION, m.SHA, 'full_702')
        for k in ('model.pt', 'weights.npz', 'motion_bank.npz', 'history.json'):
            assert hashlib.sha256((folder / k).read_bytes()).hexdigest() == info['hashes'][k]
        return info
    except Exception:
        if list(folder.glob('latest_[01].pt')):
            return None
        raise

def fit_full_model(root, d, bank, device, cv_records, max_epochs_override=None):
    """Train one final standalone model on all 702 windows (77 actor components, strict LOCO prior)."""
    folder = root / 'final_model'
    folder.mkdir(exist_ok=True)
    done = finished_full(folder)
    if done:
        print('이미 완료된 전체 702 단일 모델 확인', flush=True)
        return done

    if max_epochs_override is not None:
        target_epochs = int(max_epochs_override)
    else:
        med_ep = int(round(float(np.median([r['best_epoch'] for r in cv_records]))))
        target_epochs = max(12, min(med_ep, 45))

    all_ids = np.arange(len(d['q']))
    print(f'\n=== 최종 단일 모델 학습 (전체 {len(all_ids)}개 · 77개 인물 LOCO · 목표 {target_epochs}에폭) ===', flush=True)
    arr = prepare_full(d, bank)
    preflight(d, arr, '전체 702', all_ids, device)
    model, opt = build(device)
    st = resume(folder, 'full_702', model, opt)
    ref = bank['ref']

    if st is None:
        base = validate(model, d, arr, all_ids, ref, device)[0]
        print('전체 702 학습 전 LOCO 기준 · ' + display_line(base), flush=True)
        st = dict(
            version=VERSION, sha=m.SHA, fold='full_702', epoch=0, steps=0,
            target_epochs=target_epochs, baseline=base, best=None, history=[],
            stop=False
        )

    eval_every = 4 if target_epochs >= 8 else 1
    drop1 = max(1, int(round(target_epochs * 0.70)))
    drop2 = max(drop1 + 1, int(round(target_epochs * 0.88)))

    while st['epoch'] < target_epochs:
        epoch = st['epoch'] + 1
        if epoch == drop1 or epoch == drop2:
            for g in opt.param_groups:
                g['lr'] *= 0.5
        rate = opt.param_groups[0]['lr']
        trainloss, count = train_epoch(model, opt, arr, all_ids, 999, epoch, device)
        st['epoch'] = epoch
        st['steps'] += count

        do_eval = (epoch % eval_every == 0) or (epoch == target_epochs)
        rec = None
        note = '학습 진행'
        if do_eval:
            rec = validate(model, d, arr, all_ids, ref, device)[0]
            take = prefer(rec, st['best'])
            if take:
                st.update(best=rec, best_epoch=epoch, best_step=st['steps'], best_weights=cpu_weights(model))
                note = '최고 갱신'
            else:
                note = '기록 유지'
            print(f"전체 702 · {epoch}/{target_epochs}에폭 · {st['steps']:,}스텝 · 학습 {trainloss:.5f} · LOCO {display_line(rec)} · {note}", flush=True)
        else:
            print(f"전체 702 · {epoch}/{target_epochs}에폭 · {st['steps']:,}스텝 · 학습 {trainloss:.5f} · lr={rate:.6f}", flush=True)

        st['history'].append(dict(
            epoch=epoch, step=st['steps'], learning_rate=rate,
            train_loss=trainloss, loco_check=rec, note=note
        ))
        save_latest(folder, st, model, opt)

    # Final verification & standalone release export
    model.load_state_dict(st['best_weights'])
    rec, _, _ = validate(model, d, arr, all_ids, ref, device)
    assert math.isclose(rec['loss'], st['best']['loss'], rel_tol=1e-4, abs_tol=1e-7)

    ckpt = dict(
        model_name='RE_BOB Activity256 v1.1',
        sha=m.SHA, version=VERSION, fold='full_702',
        best_epoch=st['best_epoch'], best_step=st['best_step'],
        train_count=len(all_ids),
        model=st['best_weights'],
    )
    write_file(folder / 'model.pt', encode_state(ckpt))
    check = read_state(folder / 'model.pt', 'full_702')
    assert all(torch.equal(v, check['model'][k]) for k, v in st['best_weights'].items())

    b = io.BytesIO()
    np.savez_compressed(b, **{k[2:]: v.detach().cpu().numpy() for k, v in model.params.items()})
    write_file(folder / 'weights.npz', b.getvalue())

    bank_blob = ap.export_motion_bank(d, bank)
    write_file(folder / 'motion_bank.npz', bank_blob)
    write_file(folder / 'history.json', dump(st['history']))

    # End-to-end standalone inference verification (without RE_BOB_702.npz!)
    gen = infer.Activity256Generator(folder / 'model.pt', folder / 'motion_bank.npz', device='cpu')
    sample_out, sample_plan = gen.generate(
        d['q'][:2, :64], d['a'][:2], d['o'][:2], d['c'][:2], bank['fut_act'][:2],
        exclude_comp=d['components'][:2]
    )
    assert sample_out.shape == (2, 256, 54) and np.isfinite(sample_out).all()
    assert sample_plan.shape == (2, 256)
    print('단독 추론기(model.pt + motion_bank.npz) 무결성 검증 통과', flush=True)

    summary = dict(
        model='RE_BOB Activity256 v1.1', sha=m.SHA, version=VERSION, fold='full_702',
        target_epochs=target_epochs, epochs=st['epoch'], steps=st['steps'],
        best_epoch=st['best_epoch'], best_step=st['best_step'],
        train_count=len(all_ids),
        loco_baseline=st['baseline'], loco_recheck=rec,
        loco_better_loss=rec['loss'] < st['baseline']['loss'],
        loco_passed=bool(rec['passed'] and st['best']['passed']),
        standalone_infer_verified=True,
        note='전체 702개(77개 인물) LOCO 학습 단일 배포 모델. 객관적 일반화 성능은 5분할 CV(folds) 기준.'
    )
    summary['hashes'] = {k: hashlib.sha256((folder / k).read_bytes()).hexdigest()
                         for k in ['model.pt', 'weights.npz', 'motion_bank.npz', 'history.json']}
    write_file(folder / 'done.json', dump(summary))
    print(f"최종 단일 모델 완료 · 최고 {st['best_epoch']}에폭({st['best_step']:,}스텝) · LOCO {display_line(rec)}", flush=True)
    return summary

def export_all(root, records, full_record, d):
    passed = [r['fold'] for r in records if r['passed']]
    improved = [r['fold'] for r in records if r['better_loss']]
    info = dict(
        model='RE_BOB Activity256 v1.1', sha=m.SHA, version=VERSION,
        quality_pass_folds=passed, improved_loss_folds=improved,
        folds=records, final_model=full_record,
        scope='5분할 타 인물 교차검증 + 전체 702개 단일 최종 모델 및 단독 추론 뱅크(motion_bank.npz)'
    )
    dest = root / 'RE_BOB_Activity256_v1_1_results.zip'
    geom = io.BytesIO()
    np.savez(geom, B=d['B'], E=d['E'], parents=d['parents'])
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / dest.name
        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=2) as fp:
            fp.writestr('summary.json', dump(info))
            fp.writestr('geometry.npz', geom.getvalue())
            for k in FILES:
                fp.write(BASE / k, 'code/' + k)
            for r in records:
                sub = f"fold_{r['fold']}"
                for k in ('best.pt', 'weights.npz', 'generated.npz', 'history.json', 'done.json'):
                    fp.write(root / sub / k, sub + '/' + k)
            for k in ('model.pt', 'weights.npz', 'motion_bank.npz', 'history.json', 'done.json'):
                fp.write(root / 'final_model' / k, 'final_model/' + k)
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
        write_file(dest, path.read_bytes())
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
    print(f'전체 완료 · 5분할 운동 기준 통과 {len(passed)}/5 · 손실 개선 {len(improved)}/5 · 최종 단일 모델 LOCO 통과={full_record["loco_passed"]}', flush=True)
    print('결과 · 내 드라이브 /', dest.relative_to(root.parents[2]), flush=True)

def main(drive):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('실행 장치 ·', torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU', flush=True)
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(SEED)
    d = m.load(locate(drive))
    verify_data(d)
    root = drive / OUTPUT / VERSION[:12]
    root.mkdir(parents=True, exist_ok=True)
    print('저장 위치 · 내 드라이브 /', root.relative_to(drive), flush=True)
    print('1단계: 5분할 타 인물 교차검증 → 2단계: 전체 702개 최종 단일 모델 + motion_bank.npz 자동 생성', flush=True)
    bank = None
    records = []
    for f in range(5):
        done = finished_fold(root / f'fold_{f}', f)
        if done:
            print('이미 완료된 분할 확인 ·', f, flush=True)
        else:
            if bank is None:
                print('전체 702개 궤적 및 7D 활동량 제어 추출 중...', flush=True)
                bank = ap.extract_bank(d)
            done = fit_fold(root, d, bank, device, f)
        records.append(done)

    if bank is None and finished_full(root / 'final_model') is None:
        print('전체 702개 궤적 및 7D 활동량 제어 추출 중...', flush=True)
        bank = ap.extract_bank(d)
    full_record = fit_full_model(root, d, bank, device, records)
    export_all(root, records, full_record, d)

if __name__ == '__main__':
    main(Path(sys.argv[1]))
