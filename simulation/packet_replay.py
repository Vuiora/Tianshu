"""Paired Monte Carlo of full delivery after route selection. One fresh mask per case/trial.
Transmission count per active stream, not wall time, indexes the Markov sequence.
Cases that fail the geometry, deadline or four-slot test count as failures.
"""
from collections import defaultdict
from functools import lru_cache
import math
import numpy as np
from common import OUT,REF,rows,write_csv,require,json_in,json_out,verify,stable_seed
from adaptive_link import designs,decode_count
from communication_coded import choose,CAP,Q
from joint_sim import parts
from slot_balancing import codes
from uplink import probability
T=256
BATCH=16
MAX=4*CAP*10//11
SCENARIOS=(('independent','iid',.05,.05),('burst5','burst',.05,.80),
           ('burst10_mismatch','burst',.05,.90),('iid10_mismatch','iid',.10,.10))
POLICIES=('paper','s2','s3','s2plus','s3plus')
def key(x):return x['layout'],x['u'],x['v']
def fresh(name,number,batch,q,stay,tag):
    rng=np.random.default_rng(stable_seed('final-paired-channel',name,number,tag))
    n=batch*T
    if stay==q:
        return rng.random((n,3,MAX),dtype=np.float32)<q
    bad=rng.random((n,3))<q
    a=np.empty((MAX,n,3),dtype=bool)
    a[0]=bad
    # Each stream has an independent stationary initial state. P(B|G) follows stationarity.
    pg=q*(1-stay)/(1-q)
    for j in range(1,MAX):
        u=rng.random((n,3),dtype=np.float32)
        bad=(u<pg) | (bad & (u<stay))
        a[j]=bad
    return np.ascontiguousarray(a.transpose(1,2,0))

@lru_cache(None)
def make_scheme(mode,reason,d):
    if reason=='repartition' or reason=='striped':
        z=codes(mode,d)
        return ('striped',z['parts'])
    if mode=='iid':return ('serial',choose(d)[3])
    a=designs(d)
    return ('repeat',a['rep']) if a['method']=='repeat' else ('serial',a['parts'])

def deliver(mask,d,scheme):
    n=len(mask)
    ok=np.ones(n,dtype=bool)
    for j,k in enumerate(d):
        track=mask[:,j]
        kind,record=scheme
        if kind=='repeat':
            ok &= ~track[:,:record*k].reshape(n,record,k).all(axis=1).any(axis=1)
        elif kind=='serial':
            ok &= decode_count(track,record[j],False)
        else:
            g,h,r,_=record[j]
            require(0<=g*h-k<g and g*(h+r)<=MAX)
            counts=track[:,:g*(h+r)].reshape(n,h+r,g).sum(axis=1)
            ok &= (counts<=r).all(axis=1)
    return ok

def play(tag,mode,q,stay,batches,radio,route):
    scores=[]
    for name,sample in sorted(batches.items()):
        attempts=int(radio[name]['attempts'])
        for start in range(0,len(sample),BATCH):
            part=sample[start:start+BATCH]
            losses=fresh(name,start,len(part),q,stay,tag)
            for i,case in enumerate(part):
                cut=key(case)
                mask=losses[i*T:(i+1)*T]
                old=route[cut]['old_counts']
                result=dict(scenario=tag,layout=name,split=case['split'],u=cut[1],v=cut[2],n=T)
                a=np.zeros(T,dtype=bool)
                b=a.copy()
                if int(case['paper_ok']):
                    a=deliver(mask,parts(old),('repeat',attempts))
                reason=case[mode+'_reason']
                if int(case[mode+'_s3plus']):
                    d=parts(case[mode+'_demand'])
                    b=deliver(mask,d,make_scheme(mode,reason,d))
                result['paper_fit']=int(case['paper_ok'])
                result['paper']=int(a.sum())
                for policy in POLICIES[1:]:
                    gate=int(case[mode+'_'+policy])
                    result[policy+'_fit']=gate
                    result[policy]=int(b.sum())*gate
                result['new']=int((~a & b).sum())*result['s3_fit']
                result['lost']=int((a & ~(b & bool(result['s3_fit']))).sum())
                require(result['new']-result['lost']==result['s3']-result['paper'])
                scores.append(result)
    return scores

def run():
    verify()
    radio={r['layout']:r for r in rows(REF/'communication.csv')}
    route={key(r):r for r in rows(OUT/'route_cases.csv')}
    joint={key(r):r for r in rows(OUT/'joint_cases.csv')}
    batches=defaultdict(list)
    for case in rows(OUT/'slot_cases.csv'):
        case['paper_ok']=joint[key(case)]['old_repeat_ok']
        batches[case['layout']].append(case)
    require(sum(map(len,batches.values()))==7882)
    raw=[];tables=[]
    for tag,mode,q,stay in SCENARIOS:
        z=play(tag,mode,q,stay,batches,radio,route)
        raw.extend(z)
        for name in ('all','dev','test',*sorted(batches)):
            sample=[r for r in z if name in ('all',r['split'],r['layout'])]
            report=dict(group=name,scenario=tag,mode=mode,q=q,stay=stay,cases=len(sample),runs=T*len(sample))
            for f in POLICIES:
                fit=sum(r[f+'_fit'] for r in sample)
                done=sum(r[f] for r in sample)
                report[f+'_eligible']=fit
                report[f+'_done']=done
                report[f+'_rate']=done/report['runs']
                report[f+'_conditional']=done/(fit*T) if fit else ''
            report['gains']=sum(r['new'] for r in sample)
            report['losses']=sum(r['lost'] for r in sample)
            report['blackout02_projected']=report['s3_rate']*.98
            require(report['s3_done']-report['paper_done']==report['gains']-report['losses'])
            if name=='all':
                print(report,flush=True)
                if tag in ('independent','burst5'):require(report['s3_conditional']>.989)
            tables.append(report)
    write_csv(OUT/'packet_cases.csv',raw)
    write_csv(OUT/'packet_summary.csv',tables)
    json_out(OUT/'packet_design.json',{'trials_per_cut':T,'scenarios':SCENARIOS,
                        'streams':3,'paired':True,'total_trials':sum(x['n'] for x in raw)})
if __name__=='__main__':run()
