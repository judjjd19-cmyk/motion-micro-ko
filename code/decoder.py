"""Offline bilateral kinematics. Layout of each internal frame:
pelvis rotation 3, 7 joint positions 21, upper coordinates 24, axial twist 6."""
import audit as m
from audit import np
from scipy.interpolate import CubicSpline
def phase(p):
    return m.phases(p,m.codec.feet,m.codec.toes)[:,1:]
J=[0,14,15,16,18,19,20]
parent=np.array([0,1,2,0,4,5])
inc=np.eye(7)[1:]-np.eye(7)[parent]
def constrain(x,hips,lengths,weight):
    # Minimum weighted squared position correction in the linearised tangent space.
    # Both legs share the same movable root. Six length constraints per frame.
    a=weight[:,None,:]*inc[None]
    gram=a@inc.T
    offset=np.zeros_like(x[:,:,1:])
    offset[:,:,[0,3]]=hips
    for _ in range(12):
        delta=inc@x-offset
        error=m.norm(delta)-lengths[:,None]
        if np.max(abs(error))<1e-8:break
        u=m.unit(delta)
        G=(u@m.transpose(u))*gram[:,None]
        lam=np.linalg.solve(G,error[...,None])
        x=x-m.transpose(a)[:,None]@(lam*u)
    assert np.max(abs(m.norm(inc@x-offset)-lengths[:,None]))<1e-6
    return x
def encode(q,a,o):
    _,_,g,p=m.fk(q,a,o,True)
    _,_,g0,_=m.fk(np.zeros((len(q),1,54)),a,o,True)
    twist=[]
    for h,k,f,l in m.codec.legs:
        for bone,end in ((h,k),(k,f),(f,l)):
            u=p[:,:,end]-p[:,:,bone]
            ref=m.transport(np.broadcast_to(m.mv(g0[:,:,bone],o[:,None,end]),u.shape),u)@g0[:,:,bone]
            v=m.logrot(g[:,:,bone]@m.transpose(ref))
            twist.append((v*m.unit(u)).sum(-1))
    return np.concatenate([q[:,:,3:6],p[:,:,J].reshape(len(q),len(q[0]),21),q[:,:,30:],np.stack(twist,-1)],axis=-1)
def pack(prefix,q,a,o):
    full=encode(np.concatenate([prefix[:,-3:],q],1),a,o)
    full[:,:,48:]=np.unwrap(full[:,:,48:],axis=1)
    knots=full[:,4::2]
    coarse=interp(full[:,:3],knots)
    return knots,full[:,3::2]-coarse[:,::2]
def interp(hist,knots):
    k=np.arange(-2,257,2)
    return CubicSpline(k,np.concatenate([hist[:,[0,2]],knots],1),axis=1)(np.arange(1,257))
def decode(prefix,a,o,knots,detail=None):
    assert prefix.shape[1:]==(64,54) and knots.shape[1:]==(128,54)
    n=len(prefix)
    p=m.fk(prefix,a,o)
    hist=encode(prefix[:,-3:],a,o)
    hist[:,:,48:]=np.unwrap(hist[:,:,48:],axis=1)
    z=interp(hist,knots)
    if detail is not None:
        z[:,::2]+=detail
    raw=np.zeros((n,258,54))
    raw[:,:2]=prefix[:,-2:]
    raw[:,2:,30:]=z[:,:,24:48]
    y=raw[:,2:]
    y[:,:,3:6]=z[:,:,:3]
    x=z[:,:,3:24].reshape(n,-1,7,3).copy()
    # Independent foot intent before constraint corrections
    planp=np.zeros((n,len(x[0])+2,21,3))
    planp[:,:2]=p[:,-2:]
    planp[:,2:,J]=x
    plan=phase(planp)
    ar,_,_,_=m.fk(prefix[:,-1:],a,o,True)
    root=ar[:,:,0]@m.exprot(np.deg2rad((y@m.codec.B)[:,:,3:6]))
    hips=m.mv(root[:,:,None],o[:,None,[13,17]])
    lengths=m.norm(o[:,J[1:]])
    v=np.diff(p[:,:,J],axis=1)
    w=(v*v).sum(-1).mean(1)+m.R**2
    x=constrain(x,hips,lengths,w)
    y[:,:,:3]=(x[:,:,0]-a[:,None,:3])/np.diag(m.codec.B)[:3]
    # Transport the original global twist onto each new bone direction.
    _,_,g0,_=m.fk(prefix[:,-1:],a,o,True)
    for b,(h,k,f,l) in enumerate(m.codec.legs):
        par=root
        old=x[:,:,0]+hips[:,:,b]
        for r,(idx,child) in enumerate([(h,k),(k,f),(f,l)]):
            new=x[:,:,1+3*b+r]
            orient=m.transport(np.broadcast_to(m.mv(g0[:,:,idx],o[:,None,child]),new.shape),new-old)@g0[:,:,idx]
            orient=m.exprot(z[:,:,48+b*3+r,None]*m.unit(new-old))@orient
            rot=m.logrot(m.transpose(ar[:,:,idx])@m.transpose(par)@orient)
            coords=6+b*12+r*3+np.arange(3)
            y[:,:,coords]=np.rad2deg(rot)/m.codec.B[coords,m.codec.native[coords]]
            old=new
            par=orient
    verify=m.fk(y,a,o)[:,:,J]
    assert abs(verify-x).max()<1e-5
    return raw,plan
def project(q,a,o,p,plan):
    decoder=m.AbsolutePhaseDecoder(m.codec)
    y=q.copy()
    for t in range(2,len(q[0])):
        br=m.codec.branches(p[:,t],p[:,t-1])
        ix=np.flatnonzero((br[:,0]*3+br[:,1])!=plan[:,t-2])
        if not len(ix):continue
        code=plan[ix,t-2]
        low=np.column_stack((code//3,code%3))!=1
        v=p[ix,t][:,m.codec.feet]-p[ix,t-1][:,m.codec.feet]
        delta=-v*(np.maximum(0,1-(m.R-1e-8)/np.maximum(m.norm(v),1e-15))*low)[:,:,None]
        offset=delta.sum(1)/np.maximum(low.sum(1)[:,None],1)
        z=q[ix,t].copy()
        z[:,:3]+=offset/np.diag(m.codec.B)[:3]
        y[ix,t]=decoder.decode(y[ix,t-1],z,a[ix],o[ix],code)
        p[ix,t]=m.codec.geom(y[ix,t],a[ix],o[ix])[4]
    assert np.array_equal(phase(p),plan)
    return y,p
