import audit as m
from audit import np,Path,sys,json,F
def score(ref,raw,out,w,wanted,ids,n):
    ref,raw,out=(x[:,:n+2] for x in (ref,raw,out))
    w=w/w.sum()
    avg=lambda x:np.average(x,weights=w,axis=0)
    def energy(v):return m.channels(v,m.codec).mean(1)
    def phase(v):return m.phases(v,m.codec.feet,m.codec.toes)[:,1:]
    truth=phase(ref)
    def slow(v):
        x=phase(v)
        return float(avg((np.stack((x//3,x%3),-1)==0).mean((1,2))))
    e=energy(ref)
    source=avg(e)
    plan=wanted[:,:n] if wanted.size else None
    ans={'low_source':slow(ref)}
    def stats(p):
        y=energy(p)
        ratio=np.sqrt(avg(y)/source)
        low=slow(p)
        states=phase(p)
        result=dict(rms=ratio.tolist(),low=low,low_gap=abs(low-slow(ref)),
              phase_error_source=float(avg((states!=truth).mean(1))),
              endpoint_cm=float(np.sqrt(avg(((p[:,-1]-ref[:,-1])**2).mean((1,2))))),
              foot_endpoint_cm=float(np.sqrt(avg(((p[:,-1,F]-ref[:,-1,F])**2).mean((1,2))))),
              moments_ok=bool(((ratio>=2/3)&(ratio<=1.5)).all() and abs(low-slow(ref))<=.05))
        if plan is not None:
            result.update(plan_mismatch=float(avg((states!=plan).mean(1))),plan_errors=int((states!=plan).sum()))
        for name in ['large','small']:
            vals=[]
            for j in range(2):
                order=np.argsort(e[:,j])
                k=order[-int(np.ceil(len(ids)/10)):] if name=='large' else order[:len(ids)//2]
                vals.append(float(np.sqrt(np.dot(w[k],y[k,j])/np.dot(w[k],e[k,j]))))
            result[name]=vals
        result['strata_ok']=all(2/3<=z<=1.5 for z in result['large']+result['small'])
        return result
    ans['raw']=r=stats(raw)
    ans['out']=z=stats(out)
    def pos(v):
        x=v[:,2:]
        return avg(np.stack(((x[:,:,0]**2).mean((1,2)),((x[:,:,1:]-x[:,:,:1])**2).mean((1,2,3))),1))
    if plan is not None:
        correction=np.sqrt(avg(energy(out-raw))/source)
        rel=np.sqrt(pos(out-raw)/pos(ref-ref[:,1:2]))
        # At a block boundary use the preceding emitted frame for the real transition.
        prior=out[:,1:-1:4]
        blocks=raw[:,2:].reshape(len(ids),-1,4,21,3)
        corrected=m.phases(np.concatenate([prior[:,:,None],blocks],axis=2).reshape(-1,5,21,3),m.codec.feet,m.codec.toes).reshape(plan.shape)
        ans.update(mismatch_from_emitted_prev=float(avg((corrected!=plan).mean(1))),
           correction_motion=correction.tolist(),correction_position=rel.tolist(),
           screen_ok=bool(r['moments_ok'] and z['moments_ok'] and z['strata_ok'] and
             r['plan_mismatch']<=.1 and z['plan_errors']==0 and correction.max()<=.25 and rel.max()<=.10))
    else:ans['screen_ok']=None
    return ans
