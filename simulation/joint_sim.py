
"""Joint route and capacity feasibility. Do not transplant nominal Monte Carlo
successes onto workloads that changed during reallocation. All 7,882 rows retained.
"""
from __future__ import annotations
from functools import lru_cache
from statistics import mean
import math
from common import OUT,REF,rows,verify,write_csv,json_out,require
from communication_coded import choose,validate_slots,CAP,Q
from service import least_rate
from adaptive_link import designs
from uplink import probability

PROFILES=('repeat','iid','burst')
PRIMARY=8
RATES=(64,96,128,160,192,256,384,512)
def parts(s): return tuple(map(int,s.split(':')))

def need_slots(stream,cap):
    needs=[(11*x+10*cap-1)//(10*cap) for x in stream]
    # At most two of three streams per slot; perfect inter-slot symmetry.
    return max(max(needs),(sum(needs)+1)//2)

@lru_cache(None)
def quota(d):
    rep=next(r for r in range(1,12) if probability(sum(d),Q,r)>=.99)
    old=tuple(rep*x for x in d)
    v,plan=least_rate(old)
    light=choose(d)
    burst=designs(d)
    cert=dict(repeat=(v,old,probability(sum(d),Q,rep),plan),iid=(light[0],light[4],light[-1],light[5]),
              burst=(burst['rate'],burst['stream'],burst['bound'],burst['plan']))
    for rate,stream,p,plan in cert.values():
        validate_slots(stream,rate,plan)
        require(p>=.99-1e-12 and (need_slots(stream,CAP)<=4)==(rate<=CAP))
    return cert

def schedule(candidates,profile,cap=CAP,slots=4):
    # Hard feasibility in both domains first. A fallback preserves alternatives;
    # ties resolve on makespan, packet count, then the preferred route order.
    eligible=[(name,d,t,quota(d)[profile]) for name,d,t in candidates
                               if need_slots(quota(d)[profile][1],cap)<=slots]
    if not eligible:return None
    return min(eligible,key=lambda x:(x[2],sum(x[3][1])))

def run():
    verify()
    cases=rows(OUT/'route_cases.csv')
    normal={r['layout']:r for r in rows(OUT/'route_normal.csv')}
    initial={r['layout']:r for r in rows(OUT/'burst_comparison.csv')}
    for k,r in normal.items():
        d=parts(r['old_counts'])
        require(d==parts(r['revised_counts']))
        require([a[0] for a in quota(d).values()]==[int(initial[k][f+'_rate']) for f in ('old','light','robust')])
    detours={(r['layout'],r['u'],r['v']):r for r in rows(OUT/'detour_cases.csv') if int(r['span'])==PRIMARY}
    require(len(cases)==7882 and len(detours)==935)
    data=[];sets=[];workloads=set()
    for r in cases:
        key=(r['layout'],r['u'],r['v'])
        q=dict(layout=key[0],split=r['split'],u=key[1],v=key[2],status=r['status'],nominal=int(r['nominal']))
        extension=key in detours and int(detours[key]['by150'])==1
        q['fine_method']=detours[key]['method'] if key in detours else ''
        q['fine_add']=int(extension)
        options=[]
        for label in ('revised','short','old'):
            q[label+'_on_time']=0
            for mode in PROFILES:
                q[label+'_'+mode+'_v']=''
                q[label+'_'+mode+'_ok']=0
            if not r[label]:continue
            d=parts(r[label+'_counts'])
            require(sum(d)==int(r['targets']))
            workloads.add(d)
            timely=2*int(r[label])<=3*q['nominal']
            q[label+'_on_time']=int(timely)
            if timely:options.append((label,d,int(r[label])))
            for mode,(v,stream,p,plan) in quota(d).items():
                q[label+'_'+mode+'_v']=v
                q[label+'_'+mode+'_ok']=int(timely and v<=CAP)
        if extension:
            require(not r['revised'] and not options)
            d=parts(normal[key[0]]['old_counts'])
            workloads.add(d)
            options=[('bridge',d,float(detours[key]['t']))]
        for mode in PROFILES:
            choice=schedule(options,mode)
            prefix=mode+'_'
            q[prefix+'best']=int(bool(choice and not extension))
            q[prefix+'plus']=int(bool(choice))
            q[prefix+'pick']=choice[0] if choice else ''
            q[prefix+'demand']=':'.join(map(str,choice[1])) if choice else ''
            q[prefix+'v']=choice[3][0] if choice else ''
            q[prefix+'p']=choice[3][2] if choice else ''
            q[prefix+'min_h']=min((need_slots(quota(t)[mode][1],CAP) for _,t,z in options),default='')
            require(q[prefix+'best']>=q['revised_'+mode+'_ok'])
        data.append(q)
        sets.append((q,options))
    summary=[]
    for group in ('all','dev','test',*sorted(normal)):
        sel=[r for r in data if group in ('all',r['split'],r['layout'])]
        col=lambda k:sum(x[k] for x in sel)
        rec=dict(group=group,n=len(sel),old_deadline=col('old_on_time'),new_deadline=col('revised_on_time'),
                 plus_deadline=col('revised_on_time')+col('fine_add'))
        for mode in PROFILES:
            for path in ('old','revised'):
                rec[mode+'_'+path]=col(path+'_'+mode+'_ok')
            rec[mode+'_gate']=col(mode+'_best')
            rec[mode+'_plus']=col(mode+'_plus')
            rec[mode+'_rescued']=rec[mode+'_gate']-rec[mode+'_revised']
            rec[mode+'_blocked']=rec['plus_deadline']-rec[mode+'_plus']
            # Conditional lower bound (burst) or analytic expectation (iid/old).
            rec[mode+'_plus_bound_or_expectation']=math.fsum(x[mode+'_p'] or 0 for x in sel)/len(sel)
            rec[mode+'_gate_bound_or_expectation']=math.fsum(x[mode+'_p'] for x in sel if x[mode+'_best'])/len(sel)
        summary.append(rec)
    require((summary[0]['old_deadline'],summary[0]['new_deadline'],summary[0]['plus_deadline'])==(6767,6921,7627))
    sensitivity=[]
    for profile in PROFILES:
        for cap,h in [(n,4) for n in RATES]+[(CAP,n) for n in (5,6,8,10,12,14,16)]:
            success=[q for q,candidates in sets if schedule(candidates,profile,cap,h)]
            coarse=sum(not q['fine_add'] for q in success)
            sensitivity.append(dict(mode=profile,cap=cap,slots=h,n=len(data),coarse=coarse,extended=len(success),
                            extended_test=sum(x['split']=='test' for x in success)))
    tables=[]
    for d in sorted(workloads):
        for mode,(v,stream,p,plan) in quota(d).items():
            tables.append(dict(demand=':'.join(map(str,d)),mode=mode,packets=':'.join(map(str,stream)),
                               min_rate=v,plan=plan,p_or_bound=p,min_h=need_slots(stream,CAP)))
    write_csv(OUT/'joint_cases.csv',data)
    write_csv(OUT/'joint_summary.csv',summary)
    write_csv(OUT/'joint_sensitivity.csv',sensitivity)
    write_csv(OUT/'joint_schedules.csv',tables)
    print('Unique workload triples',len(workloads))
    print(*summary[:3],sep='\n')
    print('loss counts',[(s['group'],s['burst_blocked']) for s in summary[3:] if s['burst_blocked']])
if __name__=='__main__':run()
