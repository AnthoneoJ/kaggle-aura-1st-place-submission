"""Portable sensor-only cache and window I/O. Original code, Apache-2.0."""
import numpy as np
EMG=[f'ch{i}' for i in range(1,9)]
IMU=['ax','ay','az','gx','gy','gz']
CLASSES=['rest','fist','open','point','pinch','thumb-up']

def resample_rows(x,n):
    T=x.shape[0]
    if T==n:return x.astype(np.float32)
    idx=np.linspace(0,T-1,n);lo=np.floor(idx).astype(int);hi=np.minimum(lo+1,T-1);w=(idx-lo)[:,None]
    return ((1-w)*x[lo]+w*x[hi]).astype(np.float32)

def emg_from_block(b):return resample_rows(b[EMG].to_numpy(np.float32),256)

def imu_from_block(b):
    sub=b[b.imu_new==1]
    if len(sub)<6:sub=b
    x=sub[IMU].to_numpy(np.float32);t=sub.t.to_numpy(np.float64)
    if t[-1]<=t[0]:t=t[0]+np.arange(len(t))*1e-3
    grid=np.linspace(t[0],t[-1],64)
    return np.stack([np.interp(grid,t,x[:,c]) for c in range(x.shape[1])],1).astype(np.float32)

def centre(x):return x-x.mean(0,keepdims=True)
