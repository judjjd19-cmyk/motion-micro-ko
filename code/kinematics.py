import numpy as np
from math import pi
def emit(decoder,prev,raw,a,o,phase):
    result=[]
    for j in range(4):
        prev=decoder.decode(prev,raw[:,j],a,o,phase[:,j])
        result.append(prev)
    import numpy as np
    return np.stack(result,1)

from types import SimpleNamespace
from scipy.spatial.transform import Rotation
RADIUS = R = 0.004330009718736013
def norm(x):return np.linalg.norm(x,axis=-1)
def unit(x):return x/np.maximum(norm(x)[...,None],1e-30)
def mv(M,x):return np.einsum("...ij,...j->...i",M,x)
def transpose(M):return M.swapaxes(-1,-2)
def basis(v):
 u=unit(v);r=np.eye(3)[np.argmin(np.abs(u),axis=-1)]
 t=unit(r-(r*u).sum(-1,keepdims=True)*u)
 return np.stack((u,t,np.cross(u,t)),axis=-1)
def world(local,o,root,parents):
 g=[];p=[]
 for i,j in enumerate(parents):
  if j<0:g.append(local[...,i,:,:]);p.append(root)
  else:
   g.append(g[j]@local[...,i,:,:]);p.append(p[j]+mv(g[j],o[:,None,i]))
 return np.stack(g,axis=2),np.stack(p,axis=2)
def logrot(M):
    return Rotation.from_matrix(M.reshape(-1,3,3)).as_rotvec().reshape(M.shape[:-2]+(3,))
def exprot(v):
    return Rotation.from_rotvec(v.reshape(-1,3)).as_matrix().reshape(v.shape[:-1]+(3,3))
def transport(u,v):
    u=unit(u);v=unit(v);c=(u*v).sum(-1);cross=np.cross(u,v)
    # Minimal rotation, deterministic 180-degree limiting branch.
    q=np.concatenate((cross,(1+c)[...,None]),-1);n=norm(q)
    anti=n<1e-12
    q=np.where(anti[...,None],np.concatenate((basis(u)[...,1],np.zeros_like(c)[...,None]),-1),q)
    return Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(u.shape[:-1]+(3,3))
class PhysicalCodec:
    def __init__(self,model):
        self.E=model.E;self.B=model.B
        # Force the native 30-coordinate selection to have an exact left inverse.
        # Matrix values remain unchanged; only the analytic native diagonal inverse.
        self.Bnative=self.B[:30].copy()
        self.native=np.argmax(abs(self.Bnative),axis=1)
        assert len(set(self.native))==30 and np.all(np.count_nonzero(self.Bnative,axis=1)==1)
        self.parents=list(model.sk.parents);names=list(model.sk.names)
        self.legs=[[names.index(s+j) for j in ("UpLeg","Leg","Foot","ToeBase")] for s in ("Left","Right")]
        self.feet=[i[2] for i in self.legs];self.toes=[i[3] for i in self.legs];self.hips=[i[0] for i in self.legs]
        self.stats={"boundary_roundoff":0}
    def geom(self,q,a,o):
        x=q@self.B
        root=x[:,:3]+a[:,:3]
        ar=Rotation.from_euler("ZXY",a[:,3:].reshape(-1,3),degrees=True).as_matrix().reshape(-1,21,3,3)
        local=ar@exprot(np.deg2rad(x[:,3:].reshape(-1,21,3)))
        g,p=world(local[:,None],o,root[:,None],self.parents)
        return x,root,local,g[:,0],p[:,0],ar
    def bones(self,o):
        hips=o[:,self.hips]
        l1=norm(o[:,[i[1] for i in self.legs]]);l2=norm(o[:,self.feet])
        return hips,abs(l1-l2),l1+l2
    def branches(self,p,p0):
        da=norm(p[:,self.feet]-p0[:,self.feet]);dt=norm(p[:,self.toes]-p0[:,self.toes])
        return np.where(da>RADIUS,1,np.where(dt>RADIUS,2,0))

b=SimpleNamespace(norm=norm,basis=basis,mv=mv,transpose=transpose,transport=transport,logrot=logrot)
EPS=1e-9
def abs_unit(x):
    return x/np.maximum(b.norm(x),1e-30)[...,None]
def tangent(axis,guide):
    v=guide-axis*np.sum(axis*guide,axis=-1,keepdims=True)
    alt=b.basis(axis)[...,1]
    return abs_unit(np.where((b.norm(v)>1e-12)[...,None],v,alt))
def band_direction(axis,target,lo,hi):
    # k=1-cos(theta), nearest spherical direction given a polar band.
    assert np.all(hi>=lo-1e-11),("empty spherical band",float(np.min(hi-lo)))
    target=abs_unit(target);k=.5*np.sum((axis-target)**2,axis=-1)
    kc=np.minimum(np.maximum(k,lo),hi)
    w=tangent(axis,target)
    v=(1-kc)[...,None]*axis+np.sqrt(np.maximum(kc*(2-kc),0))[...,None]*w
    return np.where(((k>=lo)&(k<=hi))[...,None],target,v)
# Fixed normals of the polygon of feasible pairs of shell distances.
_NORMAL=np.array([[-1,0],[1,0],[0,-1],[0,1],[-1,-1],[1,-1],[-1,1]],float)
_PAIRS=[(i,j,np.linalg.inv(_NORMAL[[i,j]])) for i in range(7) for j in range(i+1,7) if abs(np.linalg.det(_NORMAL[[i,j]]))>.5]
def project_radii(x,lo,hi,D):
    # Orthogonal projection onto a convex polygon in distance coordinates.
    # Margin is on the triangle inequality, not arbitrary root rescaling.
    m=EPS
    rhs=np.column_stack((-lo[:,0],hi[:,0],-lo[:,1],hi[:,1],-D-m,D-m,D-m))
    def valid(y):
        return np.all(y@_NORMAL.T<=rhs+1e-11,axis=1)
    best=x.copy();bestd=np.where(valid(x),0.,np.inf)
    def take(y):
        nonlocal best,bestd
        ds=np.sum((y-x)**2,axis=1);ok=valid(y)&(ds<bestd)
        best[ok]=y[ok];bestd[ok]=ds[ok]
    for i,a in enumerate(_NORMAL):
        y=x-((x@a-rhs[:,i])/np.dot(a,a))[:,None]*a
        take(y)
    for i,j,inv in _PAIRS:take(rhs[:,[i,j]]@inv.T)
    assert np.isfinite(bestd).all(),"empty root shell polygon"
    return best
def root_construct(t,rot,feet,hips,lo,hi,branch):
    t=t.copy();rot=rot.copy();low=branch!=1
    both=low.all(1);one=low.sum(1)==1
    if both.any():
        ix=np.flatnonzero(both)
        # Feasibility of hip separation direction against both foot shells.
        f=feet[ix,1]-feet[ix,0];h=hips[ix,1]-hips[ix,0]
        df=b.norm(f);dh=b.norm(h);assert np.all(df>1e-10)&np.all(dh>1e-10)
        axis=abs_unit(f);desired=b.mv(rot[ix],abs_unit(h))
        dl=np.maximum.reduce([np.zeros(len(ix)),lo[ix,0]-hi[ix,1],lo[ix,1]-hi[ix,0]])+2*EPS
        du=hi[ix].sum(1)-2*EPS
        dmin=abs(df-dh);dmax=df+dh
        k0=np.maximum(0,(np.maximum(dl,dmin)**2-dmin*dmin)/(2*df*dh))
        k1=np.minimum(2,(np.minimum(du,dmax)**2-dmin*dmin)/(2*df*dh))
        v=band_direction(axis,desired,k0,k1)
        changed=b.norm(v-desired)>1e-14
        rot[ix[changed]]=b.transport(desired[changed],v[changed])@rot[ix[changed]]
    centers=feet-b.mv(rot[:,None],hips)
    if one.any():
        ix=np.flatnonzero(one);j=low[ix].argmax(1);c=centers[ix,j]
        v=t[ix]-c;d=b.norm(v)
        r=np.minimum(np.maximum(d,lo[ix,j]),hi[ix,j])
        u=np.where((d>1e-12)[:,None],abs_unit(v),rot[ix,:,0])
        t[ix]=c+r[:,None]*u
    if both.any():
        ix=np.flatnonzero(both);c=centers[ix];v=c[:,1]-c[:,0];D=b.norm(v)
        assert np.all(D>1e-10)
        axis=abs_unit(v);r=b.norm(t[ix,None]-c)
        rp=project_radii(r,lo[ix],hi[ix],D)
        changed=np.max(abs(rp-r),axis=1)>1e-13
        jj=ix[changed]
        if len(jj):
            c=c[changed];e=axis[changed];d=D[changed];r1,r2=rp[changed].T
            ax=(r1*r1+d*d-r2*r2)/(2*d)
            rho=np.sqrt(np.maximum((r1-ax)*(r1+ax),0))
            w=tangent(e,t[jj]-c[:,0])
            t[jj]=c[:,0]+ax[:,None]*e+rho[:,None]*w
    return t,rot
def sphere_point(center,target,old,L,lower,upper):
    # Sphere centered at current proximal joint, bounded distance to the
    # previous distal point. Exact bone length and nearest target direction.
    delta=old-center;d=b.norm(delta)
    assert np.all(d>1e-12),"coincident spherical centers"
    axis=abs_unit(delta);dd=d-L;den=2*d*L
    k0=np.maximum(0,(lower-dd)*(lower+dd)/den)
    k1=np.minimum(2,(upper-dd)*(upper+dd)/den)
    v=target-center
    if np.any(b.norm(v)<1e-12):raise AssertionError("undefined target direction")
    return center+L[:,None]*band_direction(axis,v,k0,k1)

class AbsolutePhaseDecoder:
    def __init__(self,codec):
        self.codec=codec
    def decode(self,q0,target,a,o,phase,diagnostic=False):
        codec=self.codec
        _,_,_,_,P0,_=codec.geom(q0,a,o)
        x,t,L,G,P,A=codec.geom(target,a,o)
        br=np.stack((phase//3,phase%3),axis=1)
        hips,lo,hi=codec.bones(o)
        limit=R-8*EPS
        lo=np.maximum(0,lo-limit);hi=hi+limit
        t,root=root_construct(t,L[:,0],P0[:,codec.feet],hips,lo,hi,br)
        out=L.copy();out[:,0]=root
        for f,(h,j,k,l) in enumerate(codec.legs):
            H=t+b.mv(root,o[:,h]);old=P0[:,[j,k,l]]
            L1=b.norm(o[:,j]);L2=b.norm(o[:,k]);Lt=b.norm(o[:,l])
            low=br[:,f]!=1
            assert np.all(L2>R)&np.all(Lt>R),"small bone unsupported"
            # For constrained ankles, the knee sphere band leaves positive
            # radius slack for both ankle and subsequent toe construction.
            knlo=np.where(low,np.maximum(0,L2-(R-5*EPS)),0.)
            knhi=np.where(low,L2+R-5*EPS,np.inf)
            K=sphere_point(H,P[:,j],old[:,1],L1,knlo,knhi)
            flo=np.where(low,0.,R+EPS);fhi=np.where(low,R-3*EPS,np.inf)
            F=sphere_point(K,P[:,k],old[:,1],L2,flo,fhi)
            tlo=np.where(br[:,f]==2,R+EPS,0.);thi=np.where(br[:,f]==0,R-EPS,np.inf)
            T=sphere_point(F,P[:,l],old[:,2],Lt,tlo,thi)
            # Preserve the target's twist, transporting its global joint
            # orientation onto each constructed bone direction.
            Gt=b.transport(b.mv(G[:,h],o[:,j]),K-H)@G[:,h]
            Gs=b.transport(b.mv(G[:,j],o[:,k]),F-K)@G[:,j]
            Gf=b.transport(b.mv(G[:,k],o[:,l]),T-F)@G[:,k]
            out[:,h]=b.transpose(root)@Gt
            out[:,j]=b.transpose(Gt)@Gs
            out[:,k]=b.transpose(Gs)@Gf
            # Toe local rotation remains the absolute target.
        rel=b.logrot(b.transpose(A)@out)
        ref=np.deg2rad(x[:,3:].reshape(-1,21,3));theta=b.norm(rel)
        axis=abs_unit(rel);axis=np.where((theta<1e-12)[...,None],abs_unit(ref),axis)
        turn=np.rint(((ref*axis).sum(-1)-theta)/(2*np.pi))
        rel=rel+2*np.pi*turn[...,None]*axis
        xx=np.column_stack((t-a[:,:3],np.rad2deg(rel).reshape(len(t),63)))
        y=np.column_stack((xx[:,codec.native]/codec.Bnative[np.arange(30),codec.native],target[:,30:]))
        _,_,_,_,Y,_=codec.geom(y,a,o)
        actual=codec.branches(Y,P0)
        if not np.array_equal(actual,br):
            bad=np.argwhere(actual!=br);i,f=map(int,bad[0]);ank=codec.feet[f];toe=codec.toes[f]
            raise AssertionError(dict(kind="phase mismatch",count=len(bad),row=i,foot=f,requested=int(br[i,f]),actual=int(actual[i,f]),radius=float(R),ankle_displacement=float(b.norm((Y[i,ank]-P0[i,ank])[None])[0]),toe_displacement=float(b.norm((Y[i,toe]-P0[i,toe])[None])[0]),previous_pose_max=float(abs(q0[i]).max()),target_pose_max=float(abs(target[i]).max()),emitted_pose_max=float(abs(y[i]).max()),world_position_max=float(abs(Y[i]).max())))
        assert np.isfinite(y).all()
        if diagnostic:return y,float(np.max(abs(Y-P)))
        return y
def phases(p,feet,toes):
    v=np.diff(p,axis=1)
    a=np.linalg.norm(v[:,:,feet],axis=-1);t=np.linalg.norm(v[:,:,toes],axis=-1)
    br=np.where(a>RADIUS,1,np.where(t>RADIUS,2,0))
    return br[:,:,0]*3+br[:,:,1]
def physical(codec,q,a,o):
    N,T,_=q.shape
    return codec.geom(q.reshape(-1,54),np.repeat(a,T,0),np.repeat(o,T,0))[4].reshape(N,T,21,3)
def channels(p,codec):
    # 6 physical channels. 2 preceding actual source frames included.
    v=np.diff(p,axis=1)[:,1:];ac=np.diff(p,n=2,axis=1)
    upper=[j for j in range(21) if j not in {0,*sum(codec.legs,[])}]
    f=np.maximum((v[:,:,codec.feet]**2).sum(-1),(v[:,:,codec.toes]**2).sum(-1))
    root=(v[:,:,0]**2).mean(-1)[...,None]
    up=((v[:,:,upper]-v[:,:,:1])**2).mean((2,3))[...,None]
    k=(ac[:,:,[leg[1] for leg in codec.legs]]**2).mean(-1)
    return np.concatenate((f,root,up,k),-1)

names="Hips Spine Spine1 Neck Head LeftShoulder LeftArm LeftForeArm LeftHand RightShoulder RightArm RightForeArm RightHand LeftUpLeg LeftLeg LeftFoot LeftToeBase RightUpLeg RightLeg RightFoot RightToeBase".split()
