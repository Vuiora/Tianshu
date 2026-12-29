"""Replay NIST alarm activations as a finite queue. No synthetic classification labels.
Service epochs are scarce uplink grants, not sampling or wireless propagation times.
"""
from collections import defaultdict
from statistics import mean,median
from math import ceil
import numpy as np
from common import OUT,EVIDENCE,REF,rows,write_csv,verify,split,stable_seed,require,json_out,percentile
from communication_coded import channel

GRANTS=(1,2,5,10)
SCENARIOS=(('clean',0),('iid',.05),('burst',.05),('iid',.20))
TRIALS=2000
WINDOWS=(30,60)
HORIZON=480


def sources():
    trials=defaultdict(list)
    for r in rows(EVIDENCE/'activation_long.csv'):
        trials[r['trial']].append(r)
    expected={r['trial']:r for r in rows(EVIDENCE/'trial_evidence_wait.csv')}
    for trial,records in sorted(trials.items()):
        records.sort(key=lambda r:(int(r['time']),r['label']))
        first=records[0]
        baseline=int(first['time'])
        events=[]
        for r in records:
            mark=int(r['loc']!=first['loc'])+2*int(r['type']!=first['type'])
            events.append((int(r['time'])-baseline,mark,r['label']))
        site=min(t for t,mask,_ in events if mask&1)
        mode=min(t for t,mask,_ in events if mask&2)
        require((site,mode)==tuple(int(expected[trial][k]) for k in ('wait_second_location_s','wait_other_type_s')))
        yield trial,events,(site,mode)


def dispatch(pending,state,priority):
    # Each record is a (creation time, flags relative to first message, record id) tuple.
    if not priority or not pending:
        return 0
    if state<0:   # The first alarm must have reached the receiver.
        return 0
    best=(0,0)
    for i,(_,flags,_) in enumerate(pending):
        rank=((flags & (~state)).bit_count(),-i)
        if rank>best:
            best=rank
    return -best[1]


def play(events,spacing,lost,priority,with_trace=False):
    pos=0
    attempts=0
    pending=[]
    delivered={}
    flags=-1
    when=[None,None]
    now=0
    log=[]
    while pos<len(events) or pending:
        if now>HORIZON:
            break
        if not pending:
            now=max(now,spacing*ceil(events[pos][0]/spacing))
            if now>HORIZON:
                break
        while pos<len(events) and events[pos][0]<=now:
            pending.append(events[pos])
            pos+=1
        j=dispatch(pending,flags,priority)
        created,tag,ident=pending[j]
        failed=bool(lost[now//spacing])
        attempts+=1
        require(created<=now)
        if not failed:
            if flags<0:
                require(ident==events[0][2])
                flags=0
            flags|=tag
            for b in range(2):
                if when[b] is None and tag&(1<<b):
                    when[b]=now
            delivered[ident]=now
            pending.pop(j)
        if with_trace:
            log.append(dict(tick=now,record=ident,created=created,erased=int(failed),verified=flags,queued=len(pending)))
        now+=spacing
    return when,delivered,attempts,log


def run_pair(events,interval,loss):
    a=play(events,interval,loss,False)
    b=play(events,interval,loss,True)
    require(a[1].get(events[0][2])==b[1].get(events[0][2]))
    # Both are work-conserving. They must see the same successful service epochs.
    require(sorted(a[1].values())==sorted(b[1].values()) and a[2]==b[2])
    for result in (a,b):
        when,seen,_,_=result
        for bit in (0,1):
            expected=min((seen[label] for _,mask,label in events if label in seen and mask&(1<<bit)),default=None)
            require(when[bit]==expected,'unsupported claim')
    return a,b


def run():
    verify()
    score=[];detail=[];traces={}
    for trial,events,truth in sources():
        for step in GRANTS:
            for model,q in SCENARIOS:
                n=1 if model=='clean' else TRIALS
                rng=np.random.default_rng(stable_seed('fire',trial,step,model,q))
                width=HORIZON//step+1
                losses=np.zeros((1,width),bool) if not q else channel(rng,width,n,model,q)
                pairs=[run_pair(events,step,m) for m in losses]
                if (model,q)==('iid',.05) and step==5:
                    traces[trial]=[play(events,step,losses[0],a,True)[-1] for a in (False,True)]
                common=dict(trial=trial,split=split(trial),step=step,loss=model,q=q,n=n)
                for window in WINDOWS:
                    for bit,field in enumerate(('other_place','other_mechanism')):
                        valid=truth[bit]<=window
                        def ready(t):
                            return int(t is not None and t<=window)
                        outcomes=[tuple(ready(z[0][bit]) for z in pair) for pair in pairs]
                        x=sum(s for s,t in outcomes)
                        y=sum(t for s,t in outcomes)
                        require(valid or x+y==0)
                        score.append(dict(**common,window=window,query=field,available_at=truth[bit],
                           possible=int(valid)*n,fifo=x,priority=y,new=sum(t>s for s,t in outcomes),
                           lost=sum(t<s for s,t in outcomes),unsupported=0))
                for p,policy in enumerate(['fifo','priority']):
                    use=[a[p] for a in pairs]
                    full=[max(z[1].values()) for z in use if len(z[1])==len(events)]
                    first=[z[1][events[0][2]] for z in use if events[0][2] in z[1]]
                    waits=[z[0][b]-truth[b] for z in use for b in [0,1] if z[0][b] is not None]
                    ages=[z[1][key]-t for z in use for t,flags,key in events if key in z[1]]
                    detail.append(dict(**common,policy=policy,records=len(events),attempts=sum(z[2] for z in use),
                                complete=len(full),first_count=len(first),first_delay_sum=sum(first),
                                finished_sum=sum(full),paired_wait_sum=sum(waits),paired_wait_n=len(waits),
                                record_age_p99=percentile(ages,.99),record_age_max=max(ages)))
        print(trial,truth,flush=True)
    summary=[]
    for dt in GRANTS:
        for model,q in SCENARIOS:
            for w in WINDOWS:
                for group in ('all','dev','test','drop_SDC10'):
                    s=[x for x in score if x['step']==dt and x['loss']==model and x['q']==q and x['window']==w
                        and (group=='all' or x['split']==group or (group=='drop_SDC10' and x['trial']!='SDC10'))]
                    stats={k:sum(x[k] for x in s) for k in ['possible','fifo','priority','new','lost','unsupported']}
                    require(stats['priority']-stats['fifo']==stats['new']-stats['lost'])
                    rec=dict(group=group,step=dt,channel=model,q=q,window=w,**stats,
                        fifo_rate=stats['fifo']/stats['possible'],priority_rate=stats['priority']/stats['possible'])
                    summary.append(rec)
                    if group=='all' and q==.05 and model=='iid':
                        print(rec)
    write_csv(OUT/'fire_by_trial.csv',score)
    write_csv(OUT/'fire_cost.csv',detail)
    write_csv(OUT/'fire_summary.csv',summary)
    json_out(OUT/'fire_examples.json',traces)
if __name__=='__main__':
    run()
