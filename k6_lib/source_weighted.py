"""Portable source-distribution weighted K6. Original Apache-2.0.

No target labels, expected label counts, action order or ID features.
Batch statistics and graph operations are noncausal and require the unlabeled file.
"""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import softmax
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
import batch_solution as b

def distance(X,T):
    X=np.asarray(X,dtype='float64');T=np.asarray(T,dtype='float64')
    return np.maximum((X*X).sum(1)[:,None]+(T*T).sum(1)[None,:]-2*(X@T.T),0)/X.shape[1]

def prepare(train,test):
    W=b.fit_csp_cov(train['C'],train['y']);sc=StandardScaler()
    X=sc.fit_transform(b.matrix(train,W));T=sc.transform(b.matrix(test,W))
    groups,inv=np.unique(train['g'],return_inverse=True)
    H=np.eye(len(groups))[inv];H/=H.sum(0)
    return distance(X,X),distance(T,X),np.eye(6)[train['y']],H,inv

def source_weights(K,Kt,H,inv,beta):
    mmd=np.diag(H.T@K@H)-2*(Kt.mean(0)@H)
    z=(mmd-mmd.mean())/(mmd.std(ddof=1)+1e-12)
    w=np.exp(np.clip(-beta*z,-3,3));w/=w.mean();w=np.clip(w,.1,4)
    w=w[inv];return w/w.mean()

def predict(train,test,beta=1.):
    D,Dt,Y,H,inv=prepare(train,test)
    out=np.zeros((len(test['g']),6))
    for gamma in [.5,1.]:
        K=np.exp(-gamma*D);Kt=np.exp(-gamma*Dt)
        for group in np.unique(test['g']):
            ix=np.flatnonzero(test['g']==group)
            w=source_weights(K,Kt[ix],H,inv,beta)
            for alpha in [.01,.03]:
                A=K.copy();A.flat[::len(A)+1]+=alpha/w
                coef=cho_solve(cho_factor(A,overwrite_a=True,check_finite=False),Y,check_finite=False)
                out[ix]+=softmax(4*(Kt[ix]@coef),axis=1)/4
    return out

def smooth(P,F,G):
    out=P.copy()
    for group in np.unique(G):
        mask=G==group;x=F[mask];p=P[mask]
        D=cdist(x,x,'sqeuclidean')/x.shape[1];np.fill_diagonal(D,np.inf)
        D+=2*cdist(np.sqrt(p),np.sqrt(p),'sqeuclidean')
        ps=np.sort(p,axis=1);confidence=ps[:,-1]-ps[:,-2]
        idx=np.argsort(D,axis=1)[:,:2]
        w=np.exp(-np.take_along_axis(D,idx,axis=1)/.5)*(confidence[idx]+.05);w/=w.sum(1,keepdims=True)
        out[mask]=.5*p+.5*(p[idx]*w[:,:,None]).sum(1)
    return out
