"""Shared geometry and dataset contract."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,hashlib,sys,time
from pathlib import Path
import numpy as np
import scipy
from scipy.spatial import cKDTree
from kinematics import (Rotation, SimpleNamespace, PhysicalCodec, AbsolutePhaseDecoder,
    RADIUS as R, names, world, exprot, norm, unit, mv, transpose, transport, logrot,
    phases, channels, emit)
SHA='7dd148db8c968aa0c076aa29752b26b8eca1d2fc09742b956e812ccdfff2e73f'
F=[15,16,19,20]
DECAY=2.**(-np.arange(1,5)[None,:,None]/4)
def load(filename):
    path=Path(filename)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    with np.load(path,allow_pickle=False) as f:
        d={k:f[k] for k in f.files}
    for k in ['q','a','o','c']: d[k]=d[k].astype(float)
    global codec
    codec=PhysicalCodec(SimpleNamespace(B=d['B'],E=d['E'],sk=SimpleNamespace(names=names,parents=d['parents'].tolist())))
    return d
def fk(q,a,o,detail=False):
    n,t=q.shape[:2]
    x=q@codec.B
    ar=Rotation.from_euler('ZXY',a[:,3:].reshape(-1,3),degrees=True).as_matrix().reshape(n,1,21,3,3)
    loc=ar@exprot(np.deg2rad(x[:,:,3:].reshape(n,t,21,3)))
    g,p=world(loc,o,x[:,:,:3]+a[:,None,:3],codec.parents)
    return (ar,loc,g,p) if detail else p
def points(q,a,o):
    return np.concatenate([fk(q[i:i+12],a[i:i+12],o[i:i+12]) for i in range(0,len(q),12)])
