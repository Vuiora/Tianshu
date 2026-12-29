"""Check stored quota paths using actual raster geometry and independent turns.
Also verify the four channel-law certificates with a probability generating
function (matrix recurrence on coefficients) and audit each 4-slot manifest.
Does not import the scheduling or coding policy.
"""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
from statistics import mean,median
import math,gzip,json
import numpy as np
from common import OUT,REF,EVIDENCE,verify,require,json_in,rows,json_out,write_csv,percentile
from audit_routes import raster_audit,timeline,spacing

def key(r):return r['layout'],r['u'],r['v']
def verify_paths(layout,table):
    g=json_in(REF/'tracks'/(layout+'.json'))
    xy,v,e=raster_audit(g)
    dwell={int(k):1 if min(f['nesw'])>=0 else 3 for k,f in g['facts'].items()}
    start=[x[0] for x in g['repeat']['weighted']['routes']]
    with gzip.open(OUT/'quota_paths'/(layout+'.json.gz'),'rt') as fd:
        db=json.load(fd)
    history={}
    distances={}
    applied=[]
    require(set(table)==set(db['updates']))
    for label,ids in db['updates'].items():
        s=table[label]
        u,w,mode=label.split(':')
        u,w=int(u),int(w)
        require(mode in ('iid','burst') and len(ids)==3)
        points=set()
        counts=[];clock=[];clear=math.inf
        for i,h in enumerate(ids):
            path=db['paths'][h]
            if h not in history:
                tr,seen,rot,wall=timeline(path,xy,v,e,dwell)
                history[h]=(tr,seen,wall,set(zip(path,path[1:])))
            tr,seen,wall,pairs=history[h]
            require(path[0]==path[-1]==start[i] and not (seen&points))
            require((u,w) not in pairs and (w,u) not in pairs)
            points.update(seen)
            counts.append(len(seen))
            clock.append(len(tr)-1)
            clear=min(clear,wall)
        minimum=math.inf
        for a,b in combinations(ids,2):
            if (a,b) not in distances:distances[a,b]=spacing(history[a][0],history[b][0])
            minimum=min(minimum,distances[a,b])
        require(points==xy.keys() and clear>=.38 and minimum>=.76)
        require(':'.join(map(str,counts))==s[mode+'_demand'])
        require(max(clock)==int(s[mode+'_time']) and max(clock)*2<=3*int(s['nominal']))
        applied.append(dict(layout=layout,u=u,v=w,mode=mode,points=len(points),min_wall=clear,
                      min_pair=minimum,work=':'.join(map(str,clock))))
    return applied

@lru_cache(None)
def tail(m,k,r,q,p):
    # P^m via matrix multiplication, independent of the closed form used by the encoder.
    a=q*(1-p)/(1-q)
    M=np.array([[1-a,a],[1-p,p]],dtype=np.float64)
    B=np.linalg.matrix_power(M,m)
    n=k+r
    f=np.zeros((n+1,2))
    f[0,0],f[1,1]=1-q,q
    for _ in range(1,n):
        g=f@B
        f[:,0]=g[:,0]
        f[1:,1]=g[:-1,1]
        f[0,1]=0
    require(abs(f.sum()-1.)<1e-11)
    return float(f[r+1:].sum())

def audit_plans():
    codes=json_in(OUT/'guard_plans.json')
    laws=((.05,.05),(.05,.80),(.10,.10),(.05,.90))
    minimum=[1.]*4
    for demand,z in codes.items():
        s=list(map(int,demand.split(':')))
        schedule=z['schedule'].split('/')
        require(len(schedule)==4 and all(len(t)==2 and len(set(t))==2 and set(t)<set('ABC') for t in schedule))
        active=[sum(tag in t for t in schedule) for tag in 'ABC']
        require(active==z['active'] and len(z['codec'])==len(z['stream'])==3)
        for j,(m,k,r) in enumerate(z['codec']):
            require(1<=k<=128 and 0<=r<=127 and 1<=m<=12)
            require(0<=m*k-s[j]<m and z['stream'][j]==m*(k+r))
            require(11*m*(k+r)<=1280*active[j])
        require(sum(z['stream'])==z['total'])
        for j,(q,p) in enumerate(laws):
            bound=max(0,1-sum(m*tail(m,k,r,q,p) for m,k,r in z['codec']))
            require(abs(bound-z['lower'][j])<1e-10)
            minimum[j]=min(minimum[j],bound)
    require(min(minimum[:2])>=.99)
    return codes,minimum

def audit_data(codes):
    route={key(x):x for x in rows(OUT/'route_cases.csv')}
    normal={x['layout']:x for x in rows(OUT/'route_normal.csv')}
    fine={key(x):x for x in rows(OUT/'detour_cases.csv') if x['span']=='8'}
    quota=defaultdict(dict)
    cases=rows(OUT/'slot_cases.csv')
    ref={key(x):x for x in cases}
    require(len(cases)==len(ref)==len(route)==7882 and ref.keys()==route.keys())
    for x in cases:
        u=route[key(x)]
        for mode in ('iid','burst'):
            if x[mode+'_s3plus']!='1':continue
            require(2*float(x[mode+'_time'])<=3*int(u['nominal']))
            if mode=='burst':require(x[mode+'_demand'] in codes)
            label=x[mode+'_route']
            if label=='quota':
                quota[x['layout']][x['u']+':'+x['v']+':'+mode]=x
            elif label=='bridge':
                require(x['fine']=='1' and x[mode+'_s3']=='0')
                require(normal[x['layout']]['old_counts']==x[mode+'_demand'])
                require(float(fine[key(x)]['t'])==float(x[mode+'_time']))
            else:
                require(label in ('old','short','revised'))
                require(x[mode+'_demand']==u[label+'_counts'] and x[mode+'_time']==u[label])
    checks=[]
    for name,tab in sorted(quota.items()):checks.extend(verify_paths(name,tab))
    write_csv(OUT/'quota_audit.csv',checks)
    accepted=sum(x['burst_s3']=='1' for x in cases)
    require(accepted==5277 and sum(x['burst_s3plus']=='1' for x in cases)==5745)
    return dict(joint_cases=len(cases),new_paths=len(checks),
                new_burst_paths=sum(r['mode']=='burst' for r in checks),
                min_clearance_m=min(t['min_wall'] for t in checks),
                min_separation_m=min(t['min_pair'] for t in checks),
                fixed_coarse=accepted,others_rejected=len(cases)-accepted)

def sensitivities():
    # Do not turn map sections, sensor channels or Monte Carlo trials into independent sites.
    data=rows(OUT/'guard_cases.csv')
    totals=[]
    final={key(x):x for x in rows(OUT/'slot_cases.csv')}
    group=defaultdict(list)
    seen=set()
    for r in data:
        sig=(r['scenario'],*key(r))
        require(sig not in seen)
        seen.add(sig)
        s=final[key(r)]
        for label,field in [('fixed','burst_s3'),('with_bridge','burst_s3plus')]:
            require(r[label+'_fit']==s[field] and 0<=int(r[label])<=int(r['n'])*int(s[field]))
        group[r['scenario']].append(r)
    require(len(group)==5 and all(len(v)==7882 for v in group.values()))
    for tag,events in sorted(group.items()):
        maps=sorted({x['layout'] for x in events})
        require(len(maps)==20)
        n=sum(int(v['n']) for v in events)
        for policy in ('paper','stage2','stage3','fixed','with_bridge','strict'):
            by=[(m,sum(int(y[policy]) for y in events if y['layout']==m),
                  sum(int(y['n']) for y in events if y['layout']==m)) for m in maps]
            count=sum(v for m,v,b in by)
            rates=[v/b for m,v,b in by]
            jack=[(count-v)/(n-b) for m,v,b in by]
            totals.append(dict(scenario=tag,method=policy,n=n,done=count,rate=count/n,mean_map=mean(rates),
                median_map=median(rates),omit_map_min=min(jack),omit_map_max=max(jack),
                most_influential=maps[max(range(len(maps)),key=lambda i:abs(count/n-jack[i]))],
                n_ge99=sum(v>=.99 for v in rates)))
    write_csv(OUT/'map_sensitivity.csv',totals)
    alarms=rows(OUT/'fire_by_trial.csv')
    ids=sorted({r['trial'] for r in alarms})
    impacts=[]
    for trial in ('none',*ids):
        for window in ('30','60'):
            sub=[r for r in alarms if r['trial']!=trial and (r['step'],r['loss'],r['q'],r['window'])==('10','iid','0.05',window)]
            t={k:sum(int(r[k]) for r in sub) for k in ('possible','fifo','priority','new','lost')}
            require(t['new']-t['lost']==t['priority']-t['fifo'])
            impacts.append(dict(omit=trial,window=window,**t,base=t['fifo']/t['possible'],
                   revised=t['priority']/t['possible'],delta=(t['priority']-t['fifo'])/t['possible']))
    write_csv(OUT/'fire_sensitivity.csv',impacts)
    return len(data)

def run():
    verify()
    codes,bounds=audit_plans()
    x=audit_data(codes)
    x.update(radio_profiles=len(codes),profile_min_bounds=bounds,paired_records=sensitivities())
    print(x)
    json_out(OUT/'joint_audit.json',x)
if __name__=='__main__':run()
