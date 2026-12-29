"""Run the standalone entry point on every closure from the patrol trees.
Reference outputs are loaded by this scorer, never by the dispatcher.
"""
from collections import Counter
from statistics import median
from time import perf_counter_ns
from common import OUT,REF,rows,require,verify,write_csv,json_in,json_out,percentile
from dispatch import Dispatcher

def run():
    verify()
    expectations={(x['layout'],x['u'],x['v']):x for x in rows(OUT/'slot_cases.csv')}
    manifest=json_in(OUT/'guard_plans.json')
    buckets=Counter()
    timings=[]
    samples=[]
    for f in sorted((REF/'tracks').glob('*.json')):
        dispatcher=Dispatcher(json_in(f))
        n=0
        for a,b in sorted(dispatcher.valid):
            t=perf_counter_ns()
            got=dispatcher.decide((a,b))
            durations=(perf_counter_ns()-t)*1e-6
            x=expectations.pop((f.stem,str(a),str(b)))
            state=got['status']
            buckets[state]+=1
            require(got['accepted']==bool(int(x['burst_s3'])))
            if got['accepted']:
                n+=1
                d=':'.join(map(str,got['demand']))
                require(d==x['burst_demand'] and max(got['work'])==int(x['burst_time']))
                rv=manifest[d]
                require(rv['total']==got['radio']['total'] and rv['lower']==got['radio']['lower'])
                require(rv['schedule']==got['radio']['schedule'])
            timings.append((state,durations))
            if (f.stem,a,b) in [('office_i',332,333),('office_h',11,29)] or not any(s['status']==state for s in samples):
                samples.append(got)
        print(f.stem,len(dispatcher.valid),n,flush=True)
    require(not expectations and len(timings)==7882)
    require(buckets['simulation_ready']==5277)
    stats=[]
    for group in ['all',*sorted(buckets)]:
        v=[t for k,t in timings if group in ('all',k)]
        stats.append(dict(group=group,n=len(v),median_ms=median(v),p95_ms=percentile(v,.95),
                       p99_ms=percentile(v,.99),max_ms=max(v)))
    json_out(OUT/'dispatch_check.json',dict(matched=len(timings),statuses=dict(sorted(buckets.items()))))
    json_out(OUT/'dispatch_examples.json',samples)
    write_csv(OUT/'dispatch_timing.csv',stats)
    print(buckets,stats[0])
if __name__=='__main__':run()
