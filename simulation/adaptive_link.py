"""A bounded-burst design and a joint route / transmission check. No live radio."""
from functools import lru_cache
from itertools import product
from statistics import mean, median
import math
import numpy as np
from common import OUT,REF,rows,verify,write_csv,json_out,require,stable_seed,split
from communication_coded import CAP,Q,NMC,choose,partition,validate_slots,channel,survive,parity,selftest
from uplink import probability
from service import least_rate

@lru_cache(None)
def tail_table(q,badstay):
    # Probability of l lost packets in n, with the last state good/bad.
    prob=np.zeros((256,256))
    stay=badstay
    fail=q*(1-stay)/(1-q)
    prev_good=np.zeros(256);prev_bad=prev_good.copy()
    prev_good[0]=1-q;prev_bad[1]=q
    for n in range(1,256):
        tail=np.cumsum((prev_good+prev_bad)[::-1])[::-1]
        prob[n,:-1]=tail[1:]
        good=prev_good*(1-fail)+prev_bad*(1-stay)
        bad=np.zeros(256)
        bad[1:]=prev_good[:-1]*fail+prev_bad[:-1]*stay
        prev_good,prev_bad=good,bad
    return prob

@lru_cache(None)
def robust(d,q,stay,blocks):
    table=tail_table(q,stay)
    return next(i for i in range(128) if table[d+i,i]<=.01/blocks)

@lru_cache(None)
def designs(d,q=.05,stay=.8):
    """Choose a scheme meeting 99% by a union bound for the stated stationary Markov law."""
    law=tail_table(q,stay)
    res=[]
    decay=stay-q*(1-stay)/(1-q)
    for rep in range(1,30):
        f=math.fsum(x*q*(q+(1-q)*decay**x)**(rep-1) for x in d)
        if f<=.01:
            stream=tuple(rep*x for x in d)
            rate,plan=least_rate(stream)
            res.append(dict(method='repeat',rep=rep,parts=None,rate=rate,plan=plan,packets=sum(stream),
                            stream=stream,bound=1-f))
            break
    for K in (32,64,96,128):
        bins=[partition(x,K) for x in d]
        blocks=sum(map(len,bins))
        parts=tuple(tuple((k,robust(k,q,stay,blocks)) for k in a) for a in bins)
        stream=tuple(sum(k+r for k,r in c) for c in parts)
        rate,plan=least_rate(stream)
        f=math.fsum(law[k+r,r] for z in parts for k,r in z)
        require(f<=.0100000001)
        res.append(dict(method='markov',rep=0,parts=parts,rate=rate,plan=plan,packets=sum(stream),
                        stream=stream,bound=1-f))
    return min(res,key=lambda a:(a['rate'],a['packets'],-a['bound']))

def decode_count(mask,code,interleave):
    # Only the number erased in each MDS block matters.
    good=np.ones(len(mask),dtype=bool)
    if interleave:
        by=[b for p in range(max(k+r for k,r in code)) for b,(k,r) in enumerate(code) if k+r>p]
        ids=np.array(by)
    start=0
    for i,(k,r) in enumerate(code):
        erased=mask[:,np.flatnonzero(ids==i)] if interleave else mask[:,start:start+k+r]
        good &= erased.sum(axis=1)<=r
        start+=k+r
    return good

def run():
    verify()
    designs_out={};results=[];checks=set()
    N=8000
    table=tail_table(Q,Q)
    for k in [1,16,40,128]:
        for r in [0,1,5,12,36]:
            require(abs(1-table[k+r,r]-survive(k,r,Q))<1e-12,'iid consistency')
    for base in rows(REF/'communication.csv'):
        name=base['layout']
        d=tuple(map(int,base['packets_abc'].split(':')))
        old_rate=int(base['rate_repeated'])
        reps=int(base['attempts'])
        fixed=choose(d)
        alt=designs(d)
        validate_slots(alt['stream'],alt['rate'],alt['plan'])
        if alt['parts']:
            checks.update(t for p in alt['parts'] for t in p)
        designs_out[name]=alt
        # Paired fresh runs. The robust scheduler only knows the predeclared channel law.
        a=np.ones(N,bool); b=a.copy(); c=a.copy()
        for j,D in enumerate(d):
            rng=np.random.default_rng(stable_seed('paired-fresh-v3',name,j))
            width=max(fixed[4][j],D*reps,alt['stream'][j])
            mask=channel(rng,width,N,'burst',Q)
            a&=~np.all(mask[:,:D*reps].reshape(N,reps,D),axis=1).any(axis=1)
            b&=decode_count(mask,fixed[3][j],True)
            if alt['method']=='repeat':
                r=alt['rep']
                c&=~np.all(mask[:,:D*r].reshape(N,r,D),axis=1).any(axis=1)
            else:
                c&=decode_count(mask,alt['parts'][j],False)
        require(c.mean()>=alt['bound']-6*math.sqrt(.01/N)-.001)
        results.append(dict(layout=name,split=split(name),n=N,old_rate=old_rate,light_rate=fixed[0],
            robust_rate=alt['rate'],old_packets=sum(d)*reps,light_packets=fixed[1],robust_packets=alt['packets'],
            method=alt['method'],bound=alt['bound'],old_success=int(a.sum()),light_success=int(b.sum()),
            robust_success=int(c.sum()),old_fit=int(old_rate<=CAP),light_fit=int(fixed[0]<=CAP),
            robust_fit=int(alt['rate']<=CAP),blackout_upper=.98))
    write_csv(OUT/'burst_comparison.csv',results)
    json_out(OUT/'burst_certificate.json',designs_out)
    json_out(OUT/'burst_code_checks.json',selftest(checks))
    summary=[]
    for s in ['all','test','common','coded_common']:
        sel=[r for r in results if s=='all' or (s=='test' and r['split']=='test') or
             (s=='common' and r['old_fit'] and r['light_fit'] and r['robust_fit']) or
             (s=='coded_common' and r['light_fit'] and r['robust_fit'])]
        x=dict(group=s,maps=len(sel),n=N*len(sel))
        for k in ['old','light','robust']:
            x[k+'_eligible']=sum(r[k+'_fit'] for r in sel)
            x[k+'_on_time']=sum(r[k+'_fit']*r[k+'_success'] for r in sel)/x['n']
            x[k+'_conditional']=sum(r[k+'_fit']*r[k+'_success'] for r in sel)/max(1,N*x[k+'_eligible'])
            x[k+'_rate_median']=median(r[k+'_rate'] for r in sel)
        summary.append(x)
        print(x)
    write_csv(OUT/'burst_summary.csv',summary)
if __name__=='__main__':run()
