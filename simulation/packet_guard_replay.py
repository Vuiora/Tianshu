
"""Paired, independent-seed confirmation of fixed protection under five link laws.
The sampler sees channel parameters. The final policy receives only the route demand.
"""
from collections import defaultdict
from statistics import mean
import numpy as np
from common import OUT,REF,rows,write_csv,json_out,json_in,verify,require
from packet_replay import fresh,parts,T,BATCH,SCENARIOS,make_scheme,deliver,key
from guard_code import LAWS
from uplink import run_field,MIN_SERVICE

STRESS=SCENARIOS+(('mixed08','burst',.08,.70),)
LABELS=('paper','stage2','stage3','adaptive','fixed','with_bridge','strict')

def guard_deliver(mask,d,codec):
    good=np.ones(len(mask),dtype=bool)
    for j,(g,k,r) in enumerate(codec):
        require(0<=g*k-d[j]<g)
        wire=mask[:,j,:g*(k+r)]
        # Symbols are sent round-robin: the second axis indexes encoded
        # symbol position, the last axis indexes the block (see bytecheck).
        counts=wire.reshape(len(mask),k+r,g).sum(axis=1)
        good &= (counts<=r).all(axis=1)
    return good

def run():
    verify()
    cases=rows(OUT/'slot_cases.csv')
    schemes=json_in(OUT/'guard_plans.json')
    batches=defaultdict(list)
    old={key(x):x for x in rows(OUT/'route_cases.csv')}
    summary1={key(x):x for x in rows(OUT/'joint_cases.csv')}
    radio={x['layout']:int(x['attempts']) for x in rows(REF/'communication.csv')}
    require(len(cases)==len(old)==len(summary1)==7882)
    for x in cases:batches[x['layout']].append(x)
    results=[];summary=[]
    for tag,mode,q,stay in STRESS:
        raw=[]
        for layout,part in sorted(batches.items()):
            for start in range(0,len(part),BATCH):
                sample=part[start:start+BATCH]
                masks=fresh(layout,start,len(sample),q,stay,tag+'-confirm-02')
                for i,x in enumerate(sample):
                    mask=masks[i*T:(i+1)*T]
                    code=key(x)
                    fit=int(x['burst_s3plus'])
                    demand=x['burst_demand']
                    eligible=dict(paper=int(summary1[code]['old_repeat_ok']),
                          stage2=int(x[mode+'_s2']),stage3=int(x[mode+'_s3']),
                          adaptive=int(x['burst_s3']),fixed=int(x['burst_s3']),
                          with_bridge=fit,strict=0)
                    success={t:np.zeros(T,dtype=bool) for t in LABELS}
                    if eligible['paper']:
                        success['paper']=deliver(mask,parts(old[code]['old_counts']),('repeat',radio[layout]))
                    if eligible['stage3']:
                        slots=parts(x[mode+'_demand'])
                        sy=make_scheme(mode,x[mode+'_reason'],slots)
                        success['stage3']=deliver(mask,slots,sy)
                        if eligible['stage2']:
                            require(x[mode+'_reason']=='existing')
                            success['stage2']=success['stage3']
                    if fit:
                        z=schemes[demand]
                        d=parts(demand)
                        success['with_bridge']=guard_deliver(mask,d,z['codec'])
                        if eligible['fixed']:
                            success['fixed']=success['with_bridge']
                            success['adaptive']=success['stage3'] if mode=='burst' else deliver(mask,d,make_scheme('burst',x['burst_reason'],d))
                            if min(z['lower'])>=.99:
                                eligible['strict']=1
                                success['strict']=success['fixed']
                    row=dict(scenario=tag,layout=layout,split=x['split'],u=x['u'],v=x['v'],n=T)
                    for f in LABELS:
                        row[f+'_fit']=eligible[f]
                        row[f]=int(success[f].sum())
                        require(row[f]<=T*eligible[f])
                    for f in ('paper','adaptive','stage3'):
                        row['gain_'+f]=int((~success[f] & success['fixed']).sum())
                        row['loss_'+f]=int((success[f] & ~success['fixed']).sum())
                        require(row['gain_'+f]-row['loss_'+f]==row['fixed']-row[f])
                    raw.append(row)
        results.extend(raw)
        for group in ('all','dev','test',*sorted(batches)):
            s=[x for x in raw if group in ('all',x['split'],x['layout'])]
            row=dict(group=group,scenario=tag,mode=mode,q=q,stay=stay,cases=len(s),runs=T*len(s))
            for f in LABELS:
                eligible=sum(x[f+'_fit'] for x in s)
                done=sum(x[f] for x in s)
                row.update({f+'_fit':eligible,f+'_done':done,f+'_rate':done/row['runs'],
                           f+'_conditional':done/(T*eligible) if eligible else ''})
            for name in ('paper','adaptive','stage3'):
                for field in ('gain_','loss_'):
                    row[field+name]=sum(x[field+name] for x in s)
            summary.append(row)
            if group=='all':
                print(tag,[(f,round(100*row[f+'_rate'],4),round(100*row[f+'_conditional'],4)) for f in LABELS],flush=True)
    require(len(results)==7882*len(STRESS))
    write_csv(OUT/'guard_cases.csv',results)
    write_csv(OUT/'guard_summary.csv',summary)
    json_out(OUT/'guard_design.json',{'trials_per_case':T,'paired':True,'schemes':len(schemes),
       'protocols':list(LABELS),'training_laws':LAWS,'replay':STRESS,'total_trials':T*len(results)})
if __name__=='__main__':run()
