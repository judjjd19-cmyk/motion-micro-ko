"""Run the published model on a synthetic rig, and draw decoder output."""
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from infer import Activity256Generator, make_control_block
import audit

FIRST = "오늘은 조금 속상했어요."
LAST = "그래도 만나서 정말 반가워요!"

def demo_control_block(i):
    """Past 16 blocks are idle; future blocks alternate self/partner/self."""
    if i < 16:
        return make_control_block()
    if i < 36:
        return make_control_block(own=1,partner=0,own_text=FIRST,
                                  own_emotion="sad",own_elapsed=(i-16)*4/30)
    if i < 52:
        return make_control_block(own=0,partner=1,partner_elapsed=(i-36)*4/30)
    return make_control_block(own=1,partner=0,own_text=LAST,
                              own_emotion="happy",own_elapsed=(i-52)*4/30)

def memory():
    if os.name != "nt":
        return None, None
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in
            ("peak", "current", "quota1", "quota2", "quota3", "quota4", "page", "peakpage", "private")
        ]
    p=Counters()
    p.cb=ctypes.sizeof(p)
    kernel=ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    psapi=ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes=(wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(p),p.cb):
        raise ctypes.WinError()
    return p.current, p.peak

def make_input(model):
    # Hand-authored neutral 21-joint rig. Only overall scale uses bank leg lengths.
    o=np.array([
        [0,0,0],[0,.12,0],[0,.16,0],[0,.14,0],[0,.115,0],
        [.09,.08,0],[.16,-.02,0],[.21,-.145,.035],[.13,-.12,.045],
        [-.09,.08,0],[-.16,-.02,0],[-.21,-.145,.035],[-.13,-.12,.045],
        [.095,-.04,0],[0,-.41,0],[0,-.40,.01],[0,-.04,.16],
        [-.095,-.04,0],[0,-.41,0],[0,-.40,.01],[0,-.04,.16],
    ], dtype=np.float64)
    scale=float(np.median(model.bank["leg_len"])) / np.linalg.norm(o[[14,15,16,18,19,20]],axis=-1).sum()
    o=o[None]*scale
    a=np.zeros((1,66)); a[0,1]=.89*scale
    prefix=np.zeros((1,64,54))
    c=np.stack([demo_control_block(i) for i in range(80)])[None]
    assert (c[0,0,11],c[0,16,13],c[0,36,11],c[0,52,12]) == (1,1,1,1)
    assert (c[0,16,6],c[0,36,9],c[0,52,6]) == (1,1,1)
    # Explicit per-chunk activity schedule based on robust bank statistics.
    base=np.median(model.bank["log_e_bank"],axis=(0,1))
    adjust=np.array([-.15,.12,.25,-.10])[:,None]
    low=np.median(model.bank["low_bank"],axis=(0,1))
    fut=np.column_stack((base[None]+adjust,np.full(4,low)))[None]
    return prefix,a,o,c,fut

def draw(prefix,a,o,motion):
    p_out=audit.points(motion,a,o)[0]
    times=[0,63,109,155,255]
    def view(p):
        q=p-p[0]
        return np.column_stack((.94*q[:,0]+.34*q[:,2],-q[:,1]))
    projected=[view(p_out[t]) for t in times]
    size=max(np.ptp(q,axis=0).max() for q in projected)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="330" viewBox="0 0 1120 330" role="img" aria-label="Actual text and tensor inputs on the left; five 3D motion output frames on the right">',
         '<rect width="1120" height="330" rx="18" fill="#eef3fa"/>',
         '<g font-family="system-ui, Malgun Gothic, sans-serif" fill="#172b45">',
         '<text x="24" y="39" font-size="21" font-weight="bold">입력</text>',
         '<text x="365" y="39" font-size="21" font-weight="bold">출력 · 실제 생성한 3D 동작</text>',
         '<rect x="18" y="56" width="315" height="247" rx="14" fill="white"/>',
         '<text x="34" y="88" font-size="15" font-weight="bold">1 · 본인 발화 / sad</text>',
         f'<text x="34" y="110" font-size="14">{FIRST}</text>',
         '<text x="34" y="139" font-size="15" font-weight="bold">2 · 상대 발화 / 본인 비발화</text>',
         '<text x="34" y="173" font-size="15" font-weight="bold">3 · 본인 발화 / happy</text>',
         f'<text x="34" y="195" font-size="14">{LAST}</text>',
         '<g fill="#475a74" font-size="12">',
         '<text x="34" y="228">초기 자세: 중립 64프레임</text>',
         '<text x="34" y="254">활동량: 4구간 × 7채널</text>',
         '<text x="270" y="278" text-anchor="middle">초기 포즈</text></g>']
    start=view(audit.points(prefix,a,o)[0,-1])
    xy=start/max(np.ptp(start,axis=0).max(),1e-12)*59+[270,233]
    for k,parent in enumerate(audit.codec.parents):
        if parent>=0:
            u,v=xy[parent];w,z=xy[k]
            svg.append(f'<path d="M{u:.2f},{v:.2f} L{w:.2f},{z:.2f}" stroke="#536883" stroke-width="1.6" stroke-linecap="round"/>')
    for i,(t,q) in enumerate(zip(times,projected)):
        x=355+i*151
        svg.append(f'<rect x="{x}" y="56" width="142" height="247" rx="14" fill="white"/>')
        svg.append(f'<text x="{x+71}" y="265" font-size="13" text-anchor="middle">{(t+1)/30:.2f} s</text>')
        tag='본인 · sad' if t<80 else ('상대 발화' if t<144 else '본인 · happy')
        svg.append(f'<text x="{x+71}" y="285" font-size="12" text-anchor="middle">{tag}</text>')
        xy=q/size*130+[x+71,166]
        for k,parent in enumerate(audit.codec.parents):
            if parent>=0:
                u,v=xy[parent];w,z=xy[k]
                svg.append(f'<path d="M{u:.2f},{v:.2f} L{w:.2f},{z:.2f}" stroke="#126e78" stroke-width="2.5" stroke-linecap="round"/>')
        for u,v in xy:
            svg.append(f'<circle cx="{u:.2f}" cy="{v:.2f}" r="2.2" fill="#126e78"/>')
    return "\n".join(svg+["</g></svg>",""])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=15)
    p.add_argument("--out",type=Path,default=Path("motion-demo"))
    args=p.parse_args()
    if args.runs<1: p.error("--runs must be positive")
    torch.set_num_threads(1)
    before,_=memory()
    tick=time.perf_counter()
    model=Activity256Generator(ROOT/"final_model/model.pt",ROOT/"final_model/motion_bank.npz")
    load=time.perf_counter()-tick
    after_load,_=memory()
    inputs=make_input(model)
    tick=time.perf_counter()
    motion,feet=model.generate(*inputs)
    first=time.perf_counter()-tick
    times=[]
    for _ in range(args.runs):
        tick=time.perf_counter(); output,ff=model.generate(*inputs); times.append(time.perf_counter()-tick)
    rss,peak=memory()
    assert motion.shape==(1,256,54) and feet.shape==(1,256)
    assert np.isfinite(motion).all() and np.ptp(motion,axis=1).max()>1e-6
    np.testing.assert_allclose(motion, output,atol=1e-7,rtol=1e-7)
    np.testing.assert_array_equal(feet,ff)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"motion-output.svg").write_text(draw(*inputs[:3],motion),encoding="utf-8",newline="\n")
    np.savez_compressed(args.out/"motion.npz", motion=motion,foot_plan=feet)
    np.savez_compressed(args.out/"input.npz", **dict(zip(("prefix","a","o","c","fut_act"),inputs)))
    med=statistics.median(times)
    details={"text":[FIRST,LAST],"frames":int(motion.shape[1]),"shape":motion.shape,
             "foot_plan_shape":feet.shape,"load_s":load,"first_infer_s":first,
             "warm_median_s":med,"warm_min_s":min(times),"warm_max_s":max(times),
             "runs":len(times),"generated_fps":256/med,"rss_before_imported_load_bytes":before,
             "rss_after_load_bytes":after_load,"rss_after_infer_bytes":rss,
             "peak_working_set_bytes":peak,"torch":torch.__version__}
    (args.out/"result.json").write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(details,ensure_ascii=True),flush=True)

if __name__=="__main__":
    main()
