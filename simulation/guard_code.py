"""A single fixed encoder for the accepted burst-aware patrols.
The encoder does not observe any evaluation masks. Maxima across stream-wise
bounds are conservative; no independence across the blocks is required.
"""
import math
from functools import lru_cache
from collections import Counter
from statistics import mean
from common import OUT,rows,verify,require,write_csv,json_out
from adaptive_link import tail_table
from service import COUNT
from uplink import run_field,MIN_SERVICE
from communication_coded import CAP,selftest
from joint_sim import parts
from erasure import encode,recover
import numpy as np

# Do not add the held-out mixed channel to this list.
LAWS=((.05,.05),(.05,.8),(.10,.10),(.05,.90))
@lru_cache(None)
def errors(q,stay,depth):
    # A binary stationary Markov chain sampled every m transmissions is Markov.
    eigen=(stay-q)/(1-q)
    return tail_table(q,q+(1-q)*eigen**depth)

@lru_cache(None)
def one(d,g):
    budget=g*CAP*10//11
    choices=[]
    for depth in range(1,min(12,d)+1):
        k=(d+depth-1)//depth
        if k>128:continue
        lim=min(127,budget//depth-k)
        if lim<0:continue
        laws=[errors(q,s,depth) for q,s in LAWS]
        def loss(r):return tuple(depth*float(t[k+r,r]) for t in laws)
        if max(loss(lim)[:2])>1/300:continue
        # At most a one percent combined union budget under either nominal law.
        # Use spare capacity up to a 0.1 percent combined stress target when feasible.
        if max(loss(lim))<=1/3000:
            lo,hi=-1,lim
            while hi-lo>1:
                mid=(lo+hi)//2
                if max(loss(mid))<=1/3000:hi=mid
                else:lo=mid
            r=hi
        else:r=lim
        f=loss(r)
        n=depth*(k+r)
        rank=(max(max(f),1/3000),n,max(f),depth)
        choices.append((rank,(depth,k,r),f,n))
    if not choices:return None
    return min(choices)[1:]

@lru_cache(None)
def protect(d):
    variants=[]
    for active in COUNT:
        selected=tuple(one(n,g) for n,g in zip(d,active))
        if not all(selected):continue
        codec,loss,stream=zip(*selected)
        f=tuple(math.fsum(t) for t in zip(*loss))
        require(max(f[:2])<=.01+1e-12)
        variants.append(((max(.001,max(f)),sum(stream),max(f),active),codec,stream,f))
    if not variants:return None
    (risk,total,worst,active),codec,stream,f=min(variants)
    plan=tuple(tuple(a for a in 'ABC' if a!=skip) for skip,g in zip('ABC',active) for _ in range(4-g))
    require(not run_field(stream,CAP).audit(plan,MIN_SERVICE))
    require(all(g*CAP*10>=n*11 for g,n in zip(active,stream)))
    return dict(codec=codec,stream=stream,total=total,active=active,
       lower=[max(0,1-x) for x in f],schedule='/'.join(''.join(a) for a in plan))

def bytecheck(d,z,rng):
    for n,(g,k,r),count in zip(d,z['codec'],z['stream']):
        require(g*k>=n and g*(k+r)==count)
        data=rng.integers(256,size=(n,32),dtype=np.uint8)
        padded=np.pad(data,((0,g*k-n),(0,0))).reshape(g,k,-1)
        enc=np.stack([encode(b,r) for b in padded])
        wire=enc.transpose(1,0,2).reshape(count,-1)
        reconstructed=[]
        for i in range(g):
            sent=wire[i::g]
            kept=rng.permutation(k+r)[:k]
            decoded=recover({int(j):sent[j] for j in kept},k,r)
            require(decoded is not None)
            reconstructed.append(decoded)
        received=np.vstack(reconstructed)[:n]
        require(np.array_equal(data,received),'padding or interleave failure')

def run():
    verify()
    cases=rows(OUT/'slot_cases.csv')
    groups=Counter(t['burst_demand'] for t in cases if int(t['burst_s3plus']))
    schemes={};checks=set();rng=np.random.default_rng(1287281)
    for text,m in sorted(groups.items()):
        d=parts(text)
        v=protect(d)
        require(v is not None,'existing burst profile missing '+text)
        schemes[text]=v
        checks.update((k,r) for g,k,r in v['codec'])
        bytecheck(d,v,rng)
    json_out(OUT/'guard_plans.json',schemes)
    meta=selftest(checks)
    meta.update(full_interleaved_triplets=len(groups),laws=LAWS)
    json_out(OUT/'guard_code_checks.json',meta)
    print(meta,flush=True)
    stats=[]
    for group in ('all','dev','test',*sorted(set(x['layout'] for x in cases))):
        for stage in ('s3','s3plus'):
            valid=[r for r in cases if group in ('all',r['layout'],r['split']) and int(r['burst_'+stage])]
            n=len(valid)
            original=sum(int(r['burst_packets']) for r in valid)
            current=[schemes[r['burst_demand']] for r in valid]
            improved=sum(x['total'] for x in current)
            row=dict(group=group,scope=stage,n=n,before=original,after=improved,delta=(improved/original-1) if n else '')
            for i,tag in enumerate(('iid05','burst5','iid10','burst10')):
                row[tag+'_min']=min((v['lower'][i] for v in current),default='')
                row[tag+'_at99']=sum(v['lower'][i]>=.99 for v in current)
            stats.append(row)
    write_csv(OUT/'guard_budget.csv',stats)
    print(*stats[:2],sep='\n')
if __name__=='__main__':run()
