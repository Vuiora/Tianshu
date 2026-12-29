
"""Four-slot replay on the real three-zone workloads. Packets have equal wire sizes."""
import math
from functools import lru_cache
from itertools import product, combinations
from statistics import median
import numpy as np
from common import OUT, REF, verify, rows, write_csv, json_out, require, split, stable_seed
from uplink import run_field, MIN_SERVICE, probability
from service import least_rate
from erasure import encode, recover

CAP = 128
Q = .05
CHOICES=(16,32,64,128)
NMC=4000

@lru_cache(None)
def survive(k,r,q):
    n=k+r
    return min(1.,math.fsum(math.comb(n,lost)*q**lost*(1.-q)**(n-lost) for lost in range(r+1)))

def partition(d,K):
    num=math.ceil(d/K)
    a,b=divmod(d,num)
    return [a+1]*b+[a]*(num-b)

@lru_cache(None)
def parity(k,blocks,q):
    # Simultaneous lower bound via union bound. Never duplicate the service reserve.
    return next(r for r in range(128) if 1-survive(k,r,q)<=.01/blocks)

@lru_cache(None)
def choose(demands,q=Q):
    candidates=[]
    for K in CHOICES:
        sizes=[partition(d,K) for d in demands]
        blocks=sum(map(len,sizes))
        code=tuple(tuple((k,parity(k,blocks,q)) for k in group) for group in sizes)
        stream=tuple(sum(k+r for k,r in g) for g in code)
        rate,plan=least_rate(stream)
        independent=math.prod(survive(k,r,q) for group in code for k,r in group)
        require(independent>=.99-1e-10)
        candidates.append((rate,sum(stream),K,code,stream,plan,independent))
    return min(candidates,key=lambda c:c[:3])


def validate_slots(stream,rate,plan):
    schedule=tuple(tuple(slot) if slot!='-' else () for slot in plan.split('/'))
    require(not run_field(stream,rate).audit(schedule,MIN_SERVICE),'unverified schedule')
    exact=min(max((11*d+10*n-1)//(10*n) for d,n in zip(stream,counts))
              for counts in product(range(1,5),repeat=3) if sum(counts)<=8)
    require(exact==rate,'rate not minimal for the specified demands')

def channel(rng,n,count,model,q):
    # Identical masks across policies for a given layout and stream. A record index
    # is the transmit position on one active stream, not an absolute clock tick.
    u=rng.random((count,n),dtype=np.float32)
    if model=='iid':
        return u<q
    if model!='burst':
        raise ValueError(model)
    # Stationary bad-state fraction q; mean erasure burst length 5 transmissions.
    lost=np.empty((count,n),dtype=np.bool_)
    lost[:,0]=u[:,0]<q
    for j in range(1,n):
        lost[:,j]=u[:,j]<np.where(lost[:,j-1],.8,q*.2/(1.-q))
    return lost


def interleave(code):
    lengths=[k+r for k,r in code]
    return [[i for i in range(len(lengths)) if j<lengths[i]] for j in range(max(lengths))]

def simulate(data,old_r,design,model,q,sampling=NMC):
    good=[np.ones(sampling,dtype=bool) for _ in range(4)]
    for j,(d,codec) in enumerate(zip(data['d'],design[3])):
        rng=np.random.default_rng(stable_seed('comm',data['name'],j,model,q))
        g=sum(k+r for k,r in codec)
        mask=channel(rng,max(old_r*d,g),sampling,model,q)
        good[0] &= ~np.all(mask[:,:old_r*d].reshape(sampling,old_r,d),axis=1).any(axis=1)
        repeat,extra=divmod(g,d)
        missing=np.all(mask[:,:repeat*d].reshape(sampling,repeat,d),axis=1)
        if extra:
            missing[:,:extra]&=mask[:,repeat*d:g]
        good[1]&=~missing.any(axis=1)
        ids=np.asarray([i for passage in interleave(codec) for i in passage])
        start=0
        for i,(k,r) in enumerate(codec):
            good[2]&=mask[:,start:start+k+r].sum(axis=1)<=r
            good[3]&=mask[:,:g][:,ids==i].sum(axis=1)<=r
            start+=k+r
    return [int(np.count_nonzero(y)) for y in good]

def paired_repeat_prob(ds,stream,q):
    out=1.
    for d,n in zip(ds,stream):
        a,b=divmod(n,d)
        out*=(1-q**a)**(d-b)*(1-q**(a+1))**b
    return out

def selftest(designs):
    rng=np.random.default_rng(20261229)
    tested=0;short=0
    for k,r in sorted(designs|{(1,1),(128,0),(128,32),(5,3)}):
        x=rng.integers(0,256,size=(k,96),dtype=np.uint8)
        y=encode(x,r)
        lengths=[0,r//2,r]
        for length in sorted(set(lengths)):
            patterns=[list(range(length)),list(range(k+r-length,k+r))]
            patterns+=[list(map(int,rng.choice(k+r,length,replace=False))) for _ in range(4)]
            if (k,r)==(5,3):
                patterns+=list(combinations(range(k+r),length))
            for drop in patterns:
                mask=set(drop)
                got=recover({i:y[i] for i in range(k+r) if i not in mask},k,r)
                require(np.array_equal(got,x),'byte recovery mismatch')
                tested+=1
        require(recover({i:y[i] for i in range(k-1)},k,r) is None,'cannot decode')
        short+=1
    return {'tested_sizes':short,'successful_decodes':tested,'insufficient_rejected':short}

def summarize(results,stress):
    report=[]
    for tag in ('all','dev','test'):
        part=[v for v in results if tag=='all' or v['split']==tag]
        summary=dict(group=tag,n=len(part),old_fit=sum(v['old_fit'] for v in part),
                code_fit=sum(v['code_fit'] for v in part),
                old_rate=median(v['old_rate'] for v in part),code_rate=median(v['code_rate'] for v in part),
                median_saving=median(v['saving'] for v in part),
                old_total=sum(v['old_packets'] for v in part),code_total=sum(v['code_packets'] for v in part),
                with_blackout=sum(v['code_prob']*.98>=.99 for v in part if v['code_fit']))
        report.append(summary)
        print(summary)
    write_csv(OUT/'link_summary.csv',report)
    agg=[]
    for model,q in [('iid',.01),('iid',.05),('iid',.1),('iid',.2),('burst',.05)]:
        block=[v for v in stress if v['channel']==model and v['q']==q]
        for label in ('all','matched','coded_feasible'):
            sample=[v for v in block if label=='all' or (v['old_fit'] and v['code_fit']) or (label=='coded_feasible' and v['code_fit'])]
            line=dict(channel=model,q=q,scope=label,layouts=len(sample),trials=sum(v['n'] for v in sample))
            for cond in ('old','even','serial','striped'):
                count=sum(v['n_'+cond] for v in sample if v['old_fit' if cond=='old' else 'code_fit'])
                line[cond]=count/line['trials']
            agg.append(line)
    write_csv(OUT/'link_stress_summary.csv',agg)

def run():
    verify()
    records=[];simulations=[];sizes=set();plans={};adapt=[]
    for base in rows(REF/'communication.csv'):
        name=base['layout']
        d=tuple(map(int,base['packets_abc'].split(':')))
        old_r=int(base['attempts'])
        old_rate=int(base['rate_repeated'])
        validate_slots(tuple(x*old_r for x in d),old_rate,base['plan_repeated'])
        z=choose(d)
        rate,g,K,code,stream,plan,prob=z
        validate_slots(stream,rate,plan)
        require(sum(k for f in code for k,r in f)==sum(d))
        sizes.update(t for block in code for t in block)
        plans[name]=dict(symbols=code,schedule=plan,packets=stream,demand=d)
        row=dict(layout=name,split=split(name),n=sum(d),old_r=old_r,old_packets=sum(d)*old_r,
             old_rate=old_rate,old_prob=float(base['independent_probability']),old_fit=int(old_rate<=CAP),
             K=K,blocks=sum(len(f) for f in code),code_packets=g,code_rate=rate,code_prob=prob,
             code_fit=int(rate<=CAP),same_budget_prob=paired_repeat_prob(d,stream,Q),
             code_outage02=.98*prob,saving=1-g/(sum(d)*old_r),slots=plan)
        records.append(row)
        for model,q in [('iid',.01),('iid',.05),('iid',.1),('iid',.2),('burst',.05)]:
            counts=simulate(dict(name=name,d=d),old_r,z,model,q)
            probs=[probability(sum(d),q,old_r),paired_repeat_prob(d,stream,q),
                   math.prod(survive(k,r,q) for block in code for k,r in block)]
            if model=='iid':
                for count,p in zip(counts,probs+[probs[-1]]):
                    require(abs(count/NMC-p)<6*math.sqrt(p*(1-p)/NMC)+.003,'unexpected MC discrepancy')
                aq=choose(d,q)
                validate_slots(aq[4],aq[0],aq[5])
                adapt.append(dict(layout=name,q=q,old_design_prob=probs[-1],new_design_rate=aq[0],
                              new_design_packets=aq[1],new_design_prob=aq[-1],fits=int(aq[0]<=CAP)))
            simulations.append(dict(layout=name,split=split(name),channel=model,q=q,n=NMC,
                   old_fit=int(old_rate<=CAP),code_fit=int(rate<=CAP),
                   n_old=counts[0],n_even=counts[1],n_serial=counts[2],n_striped=counts[3],
                   old_iid=probs[0],even_iid=probs[1],code_iid=probs[-1]))
        print(name,old_rate,'->',rate,flush=True)
    checks=selftest(sizes)
    print(checks)
    write_csv(OUT/'link_plans.csv',records)
    write_csv(OUT/'link_stress.csv',simulations)
    write_csv(OUT/'link_adapt.csv',adapt)
    json_out(OUT/'link_certificate.json',plans)
    json_out(OUT/'code_verification.json',checks)
    summarize(records,simulations)
if __name__=='__main__':
    run()
