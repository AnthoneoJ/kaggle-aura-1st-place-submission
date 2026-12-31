"""K6 covariance features. Copyright 2026. Apache-2.0."""

import numpy as np
from scipy.linalg import eigh
from scipy.stats import norm, rankdata


def ranknorm(X, groups):
    X=np.nan_to_num(X).astype('float32');out=np.zeros_like(X)
    for g in np.unique(groups):
        m=groups==g;out[m]=norm.ppf(rankdata(X[m],axis=0)/(m.sum()+1))
    return out

def fit_csp_cov(C,y):

    C=C/(np.trace(C,axis1=-2,axis2=-1)[...,None,None]+1e-12)
    W=[]
    for b in range(C.shape[1]):
        cc=[C[y==c,b].mean(0) for c in range(6)]
        reg=1e-3*np.trace(C[:,b].mean(0))/8
        ws=[]
        for c in range(6):
            _,vec=eigh(cc[c]+reg*np.eye(8),np.mean([cc[k] for k in range(6) if k!=c],0)+reg*np.eye(8))
            vec=vec[:,[-1,-2,0]];vec/=np.linalg.norm(vec,axis=0)
            ws.append(vec)
        W.append(np.concatenate(ws,1))
    return W

def csp_transform(C,W,G):
    F=np.concatenate([np.log(np.einsum('ik,nij,jk->nk',w,C[:,b],w)+1e-12) for b,w in enumerate(W)],1)
    return ranknorm(F,G)

def matrix(d,W,ms=True,csp=True):
    blocks=[d['H'],d['R']]
    if csp:blocks.append(csp_transform(d['C'],W,d.get('batch',d['g'])))
    if ms:blocks.append(d['M'])
    return np.concatenate(blocks,1)
