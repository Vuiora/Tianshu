"""Simulate all policies from frozen path facts. The scorer, not the planner, sees the old reports."""
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean,median
import argparse, json, gzip, time, math
import numpy as np
from common import OUT, REF, TEST, verify, rows, split, write_csv, json_out, json_in, percentile, require
from planner import Planner, edge

NAMES=('original','short','revised')
TURN_WEIGHTS=(0,.25,.5,1)
BUDGETS=(100,110,125,150,200)
OUTPUT_KEYS=('old','short','revised')
def score(parts):
    return max(parts.times)

def layout_run(path,case_rows,ref):
    g=json_in(path)
    p=Planner(g)
    nom=p.baseplan
    frozen=score(nom)
    z0=tuple(len(set(r)) for r in nom.routes)
    target=len(p.target)
    edges=sorted({edge(a,b) for r in nom.routes for a,b in zip(r,r[1:])})
    require(len(edges)==len(p.target)-3 and set(edges)==set(case_rows))
    store={}
    cache={}
    def savepaths(routes):
        return [cache.setdefault(tuple(rr),len(cache)) for rr in routes]
    data=[];costs=[]
    for link in [None]+edges:
        a,b=link if link is not None else (-1,-1)
        tick=time.perf_counter_ns()
        category,options,missing=p.reference(link)
        if options:
            old=min(options,key=lambda o:o.rank())
            p.validate(old,link)
        else:
            old=None
        t1=time.perf_counter_ns()
        mid,new,nshift=p.improve(link,category,options)
        t2=time.perf_counter_ns()
        ident=dict(layout=path.stem,split=split(path.stem),u=a,v=b,status=category)
        costs.append(dict(**ident,old_ms=round((t1-tick)/1e6,5),extra_ms=round((t2-t1)/1e6,5),
                          total_ms=round((t2-tick)/1e6,5)))
        result=dict(**ident,nominal=frozen,targets=target,missing=len(missing))
        if link is not None:
            official=case_rows[link]
            require(category=={'local':'local','unreachable':'unreachable','reassign_bound':'cross'}[official['status']])
            require(len(missing)==int(official['lost_even_with_reassignment']))
            if old is not None:
                expected=int(official['fixed_order_makespan'] if category=='local' else ref[link]['hybrid'])
                require(expected==score(old),'baseline mismatch')
        result.update(method=old.name if old else '',new_method=new.name if new else '',rounds=nshift)
        packet=dict(missing=sorted(missing))
        if new:
            require(score(new)<=score(mid)<=score(old))
            p.validate(mid,link)
        for field,c in zip(OUTPUT_KEYS,(old,mid,new)):
            if c:
                packet[field]=savepaths(c.routes)
            result[field]=score(c) if c else ""
            result[field+'_ratio']=score(c)/frozen if c else ""
            result[field+'_move']=sum(len(t)-1 for t in c.routes) if c else ""
            result[field+'_inspected']=sum(len(set(r)) for r in c.routes) if c else ""
            result[field+'_turns']=sum(c.turns) if c else ""
            result[field+'_counts']=':'.join(str(len(set(r))) for r in c.routes) if c else ""
            result[field+'_per_aircraft']=':'.join(map(str,c.times)) if c else ""
            result[field+'_turn_list']=':'.join(map(str,c.turns)) if c else ""
            for w in TURN_WEIGHTS[1:]:
                result[field+'_turn'+str(round(w*100))]=max(t+w*q for t,q in zip(c.times,c.turns)) if c else ""
        result["saving"]=1-score(new)/score(old) if new else ""
        data.append(result)
        store[f"{a}:{b}"]=packet
    out=OUT/'routes'
    out.mkdir(exist_ok=True,parents=True)
    with (out/(path.stem+'.json.gz')).open('wb') as fp:
        with gzip.GzipFile(fileobj=fp,mode='wb',mtime=0,compresslevel=5,filename='') as f:
            f.write(json.dumps(dict(paths=list(cache),cases=store),separators=(',',':')).encode())
    print(path.stem,'checks',len(data)-1,'routes',len(cache),flush=True)
    return data,costs

def stats(d,name):
    ok=[x for x in d if x['old']!='']
    s=dict(group=name,n=len(d),feasible=len(ok),unreachable=len(d)-len(ok))
    if not ok:
        return s
    for k in OUTPUT_KEYS:
        r=[x[k+'_ratio'] for x in ok]
        s[k+'_avg']=mean(r)
        s[k+'_median']=median(r)
        s[k+'_p99']=percentile(r,.99)
        s[k+'_total']=sum(x[k] for x in ok)
        for f in BUDGETS:
            s[k+'_pass'+str(f)]=sum(x[k]*100<=f*x['nominal'] for x in ok)
    s['mean_saving']=mean(x['saving'] for x in ok)
    s['median_saving']=median(x['saving'] for x in ok)
    s['strict']=sum(x['revised']<x['old'] for x in ok)
    s['tie']=sum(x['revised']==x['old'] for x in ok)
    s['worse']=sum(x['revised']>x['old'] for x in ok)
    s['work_regressions']=sum(x['revised_move']>x['old_move'] for x in ok)
    return s

def main():
    verify()
    samples=defaultdict(dict)
    refs=defaultdict(dict)
    for f,group in [('obstruction_cases.csv',samples),('transfer.csv',refs)]:
        for c in rows(REF/f):
            group[c['layout']][int(c['u']),int(c['v'])]=c
    data=[];times=[]
    for t in sorted((REF/'tracks').glob('*.json')):
        d,v=layout_run(t,samples[t.stem],refs[t.stem])
        data.extend(d);times.extend(v)
    ordinary=[r for r in data if r['status']=='nominal']
    cases=[r for r in data if r['status']!='nominal']
    bymap=[stats([r for r in cases if r['layout']==n],n) for n in sorted(samples)]
    groups=[stats(cases,'all'),stats(ordinary,'nominal')]
    for sub in ('dev','test'):
        groups.append(stats([x for x in cases if x['split']==sub],sub))
    for sub in ('local','cross'):
        groups.append(stats([x for x in cases if x['status']==sub],sub))
    print('MAIN',groups[0])
    turn=[]
    for w in TURN_WEIGHTS:
        ext=('_turn'+str(round(100*w))) if w else ''
        for splitname in ('dev','test','all'):
            batch=[r for r in cases if r['old']!='' and (r['split']==splitname or splitname=='all')]
            pairs=[(r['old'+ext],r['revised'+ext]) for r in batch]
            turn.append(dict(split=splitname,penalty=w,n=len(batch),
                       mean_saving=mean(1-y/x for x,y in pairs),worse=sum(x<y for x,y in pairs),
                       best=100*max(1-y/x for x,y in pairs),worst=100*min(1-y/x for x,y in pairs)))
    require(groups[0]['old_pass150']==6767 and groups[0]['feasible']==6947)
    write_csv(OUT/'route_cases.csv',cases)
    write_csv(OUT/'route_normal.csv',ordinary)
    write_csv(OUT/'route_maps.csv',bymap)
    write_csv(OUT/'route_summary.csv',groups)
    write_csv(OUT/'route_turns.csv',turn)
    write_csv(OUT/'timing.csv',times)
    tstats=[]
    for category in ['local','cross','unreachable','feasible','all']:
        runs=[t for t in times if t['status']!='nominal' and
              (category=='all' or t['status']==category or (category=='feasible' and t['status']!='unreachable'))]
        rec=dict(category=category,n=len(runs))
        for key in ['old_ms','extra_ms','total_ms']:
            v=[t[key] for t in runs]
            rec[key+'_median']=median(v)
            rec[key+'_p95']=percentile(v,.95)
            rec[key+'_p99']=percentile(v,.99)
            rec[key+'_max']=max(v)
        tstats.append(rec)
    write_csv(OUT/'timing_summary.csv',tstats)
    print('TIMING',tstats[-1])
if __name__=='__main__':
    main()
