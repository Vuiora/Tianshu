"""Systematic Cauchy erasure packets over GF(256). Erasure indices are known.
An original or coded payload occupies one equally sized packet. No error correction
for unflagged corruption, authentication, or application framing is assumed.
"""
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=1)
def field():
    exp=[1]
    for _ in range(254):
        x=exp[-1]<<1
        exp.append(x^0x11d if x>=256 else x)
    if len(set(exp))!=255:
        raise RuntimeError("field table incomplete")
    mul=np.zeros((256,256),dtype=np.uint8)
    inv=np.zeros(256,dtype=np.uint8)
    for i,x in enumerate(exp):
        inv[x]=exp[-i%255]
        for j,y in enumerate(exp):
            mul[x,y]=exp[(i+j)%255]
    return mul,inv


@lru_cache(maxsize=256)
def parity_matrix(k,r):
    if not (1<=k<=128 and 0<=r<=127):
        raise ValueError('unsupported block')
    _,inv=field()
    return inv[np.bitwise_xor(np.arange(r)[:,None],np.arange(128,128+k)[None,:])]


def encode(payload,r):
    payload=np.asarray(payload)
    if payload.ndim!=2 or payload.dtype!=np.uint8:
        raise TypeError('uint8 data array with one row per packet required')
    k,width=payload.shape
    mul,_=field()
    coeff=parity_matrix(k,r)
    out=np.empty((k+r,width),dtype=np.uint8)
    out[:k]=payload
    for j,row in enumerate(coeff):
        out[k+j]=np.bitwise_xor.reduce(mul[row[:,None],payload],axis=0)
    return out


def recover(received,k,r):
    """received maps original interleave indices to non-erased packet bytes."""
    if any(type(idx) is not int or idx<0 or idx>=k+r for idx in received):
        raise ValueError('bad index')
    if len(received)<k:
        return None
    mul,inv=field()
    rows=parity_matrix(k,r)
    missing=[i for i in range(k) if i not in received]
    known=[i for i in range(k) if i in received]
    width=len(next(iter(received.values())))
    src=np.zeros((k,width),np.uint8)
    for i in known:
        src[i]=received[i]
    if not missing:
        return src
    keep=sorted(i-k for i in received if i>=k)[:len(missing)]
    eq=rows[keep,:].copy()
    rhs=np.stack([received[k+i] for i in keep]).copy()
    for i in range(len(keep)):
        rhs[i]^=np.bitwise_xor.reduce(mul[eq[i,:,None],src],axis=0)
    aug=np.column_stack((eq[:,missing],rhs))
    for i in range(len(missing)):
        nz=i+int(np.flatnonzero(aug[i:,i])[0])
        if nz!=i:
            aug[[i,nz]]=aug[[nz,i]]
        aug[i]=mul[inv[aug[i,i]],aug[i]]
        pivot=aug[i].copy()
        factors=aug[:,i].copy()
        factors[i]=0
        aug^=mul[factors[:,None],pivot]
    src[missing]=aug[:,len(missing):]
    return src
