"""Hold the text, body, pose, speaker and activity fixed; change only emotion."""
import argparse
import json
from pathlib import Path

from run_demo import ROOT, Activity256Generator, make_input, make_control_block, audit, np, torch

TAGS=("neutral","happy","sad")
PHRASE="지금부터 이야기를 시작할게요."
FRAMES=(29,59,89,119,179,239)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("motion-emotions"))
    args=p.parse_args()
    torch.set_num_threads(1)
    model=Activity256Generator(ROOT/"final_model/model.pt",ROOT/"final_model/motion_bank.npz")
    prefix,a,o,_,fut=make_input(model)
    past=[make_control_block() for _ in range(16)]
    batch=np.stack([
        np.stack(past+[make_control_block(own=1,partner=0,own_text=PHRASE,
                               own_emotion=label,own_elapsed=i*4/30) for i in range(64)])
        for label in TAGS
    ])
    nonemotion=np.r_[0:11,19:43]
    np.testing.assert_array_equal(batch[:,:,nonemotion],np.repeat(batch[:1,:,nonemotion],3,axis=0))
    result,plan=model.generate(*(np.repeat(x,3,axis=0) for x in (prefix,a,o)),batch,np.repeat(fut,3,axis=0))
    assert result.shape==(3,256,54) and np.isfinite(result).all()
    xyz=audit.points(result,np.repeat(a,3,axis=0),np.repeat(o,3,axis=0))
    rel=xyz-xyz[:,:,:1]
    rest=audit.points(prefix,a,o)[0,-1]
    height=np.ptp(rest[:,1])
    shares={}
    for n,tag in enumerate(TAGS[1:],1):
        wrists=rel[n,:,[8,12],:]-rel[0,:,[8,12],:]
        shares[tag]=float(100*np.sqrt(np.mean(np.sum(wrists**2,axis=-1)))/height)
    frames=rel[:,FRAMES]
    proj=np.stack((.94*frames[...,0]+.34*frames[...,2],-frames[...,1]),-1)
    scale=84/np.max(np.ptp(proj,axis=2))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="500" viewBox="0 0 900 500" role="img" aria-label="Same input, three emotions, generated poses at six identical times">',
         '<rect width="900" height="500" rx="16" fill="#eef3fa"/>',
         '<g font-family="system-ui, Malgun Gothic, sans-serif" fill="#182b43">',
         f'<text x="20" y="35" font-size="19" font-weight="bold">같은 입력: {PHRASE} · 감정 태그만 변경</text>']
    for i,tag in enumerate(TAGS):
        col=("#596c84","#107b6e","#7753a3")[i]
        line=82+i*132
        svg.append(f'<text x="20" y="{line+45}" font-size="16" fill="{col}" font-weight="bold">{tag}</text>')
        for j,frame in enumerate(FRAMES):
            x=108+j*129
            svg.append(f'<rect x="{x}" y="{line}" width="121" height="115" rx="10" fill="white"/>')
            coords=proj[i,j]*scale+[x+61,line+56]
            for k,parent in enumerate(audit.codec.parents):
                if parent>=0:
                    u,v=coords[parent];w,z=coords[k]
                    svg.append(f'<path d="M{u:.2f},{v:.2f} L{w:.2f},{z:.2f}" stroke="{col}" stroke-width="2.2" stroke-linecap="round"/>')
            if i==2:
                svg.append(f'<text x="{x+61}" y="{line+108}" text-anchor="middle" font-size="12">{(frame+1)/30:.1f} s</text>')
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"emotion-comparison.svg").write_text("\n".join(svg+["</g></svg>",""]),encoding="utf-8",newline="\n")
    np.savez_compressed(args.out/"emotions.npz",motion=result,foot_plan=plan,c=batch)
    print(json.dumps({"wrist_rms_percent_of_rig_height":shares,"shape":result.shape},ensure_ascii=True))

if __name__=="__main__":
    main()
