"""Compare actual Activity256 output at baseline and higher activity."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from run_demo import ROOT, Activity256Generator, make_input, audit, np, torch

STRENGTHS=(1.35,1.65,2.05,2.50)

def generate(model,args,strength):
    prefix,a,o,c,fut=args
    level=fut.copy()
    if strength>1:
        level[:,:,:6]+=2*np.log(strength)
        level[:,:,6]*=.65
    q,feet=model.generate(prefix,a,o,c,level)
    xyz=audit.points(q,a,o)[0]
    assert q.shape==(1,256,54) and np.isfinite(xyz).all()
    return xyz,q,feet,level

def animate(path,ref,base,strong,strength):
    coords=np.stack((base,strong))
    project=lambda a:np.stack((.85*a[...,0]+.53*a[...,2],-a[...,1]),axis=-1)
    xy=project(coords-ref[0])
    x0,x1=xy[...,0].min(),xy[...,0].max()
    y0,y1=xy[...,1].min(),xy[...,1].max()
    d=max((x1-x0)/245,(y1-y0)/215,1e-8)
    pens=("#176f86","#b95323")
    imglist=[]
    try:
        font=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",16)
        title=ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf",21)
    except OSError:
        font=ImageFont.load_default();title=font
    for i in range(0,256,2):
        pic=Image.new("RGB",(740,348),"#eaf0f8")
        draw=ImageDraw.Draw(pic)
        draw.text((18,12),"같은 입력 · 활동량만 변경",font=title,fill="#192b44")
        draw.text((18,45),"발화·감정·시작 자세는 동일  |  실제 3D 출력, 같은 축척",font=font,fill="#43546e")
        for j,(label,color) in enumerate(zip(("기본 활동량",f"높은 활동량 · 입력 RMS ×{strength:.2f}"),pens)):
            x=13+j*366
            draw.rounded_rectangle((x,82,x+348,320),radius=15,fill="white")
            draw.text((x+14,89),label,font=font,fill=color)
            p=xy[j,i]/d+[x+174-(x0+x1)/(2*d),207-(y0+y1)/(2*d)]
            for u,parent in enumerate(audit.codec.parents):
                if parent>=0:
                    draw.line([tuple(p[parent]),tuple(p[u])],fill=color,width=5)
            for u,v in p:
                draw.ellipse((u-3,v-3,u+3,v+3),fill=color)
        draw.text((18,324),f"동작 시점 {i/30:.2f}초   /   8.53초",font=font,fill="#43546e")
        imglist.append(pic)
    imglist[0].save(path,save_all=True,append_images=imglist[1:],duration=[67 if i%3!=2 else 66 for i in range(len(imglist))],loop=0,optimize=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("motion-activity"))
    args=p.parse_args()
    torch.set_num_threads(1)
    model=Activity256Generator(ROOT/"final_model/model.pt",ROOT/"final_model/motion_bank.npz")
    demo=make_input(model)
    prefix,a,o,*_=demo
    ref=audit.points(prefix,a,o)[0,-1]
    height=np.ptp(ref[:,1])
    base,bq,bf,ba=generate(model,demo,1.)
    def peak(x,joints):
        return float(np.max(np.linalg.norm(x[:,joints]-ref[joints],axis=-1))/height)
    candidates=[]
    for k in STRENGTHS:
        try: xyz,q,feet,act=generate(model,demo,k)
        except (AssertionError,ValueError,np.linalg.LinAlgError) as ex:
            print("FAIL",k,type(ex).__name__,flush=True); continue
        wrists,feet_peak=peak(xyz,[8,12]),peak(xyz,[15,19])
        candidates.append((wrists+.4*feet_peak,k,xyz,q,feet,act))
        print("CANDIDATE",k,wrists,feet_peak,flush=True)
    if not candidates: raise RuntimeError("No valid strong-activity output")
    _,strength,strong,sq,sf,sa=max(candidates,key=lambda row:row[0])
    args.out.mkdir(parents=True,exist_ok=True)
    animate(args.out/"activity-motion.gif",ref,base,strong,strength)
    np.savez_compressed(args.out/"activity-output.npz",base=bq,strong=sq,
                        base_foot=bf,strong_foot=sf,base_activity=ba,strong_activity=sa)
    print(json.dumps(dict(strength=strength,
        wrist_peak_base=peak(base,[8,12]),wrist_peak_strong=peak(strong,[8,12]),
        foot_peak_base=peak(base,[15,19]),foot_peak_strong=peak(strong,[15,19]))),flush=True)

if __name__=="__main__":
    main()
