"""Offline rescheduling for pre-departure closures, with the three original origins.
We rebuild a disjoint multi-source BFS forest under all six tie orders, then keep
the shortest makespan within these candidates. Never launch, control or command hardware.
"""
from collections import deque,Counter
from pathlib import Path
from statistics import median
from itertools import permutations,combinations
import csv,json,math
from obstruction import edge,path_search,R,record

def forest(starts,adj,closure,priority):
    q=deque(starts[i] for i in priority)
    owner={s:i for i,s in enumerate(starts)}
    kids={v:[] for v in adj}
    while q:
        v=q.popleft()
        for w in adj[v]:
            if w in owner or edge(v,w)==closure:continue
            owner[w]=owner[v];kids[v].append(w);q.append(w)
    return owner,kids

def closed(kids,start):
    r=[start];q=[(start,0)]
    while q:
        v,k=q.pop()
        if k==len(kids[v]):
            if q:r.append(q[-1][0])
        else:
            w=kids[v][k];r.append(w);q.extend([(v,k+1),(w,0)])
    assert r[0]==r[-1]
    return r

def cost(sub,dwell):return sum(dwell[v]+2 for v in sub)-2
def solve(data,cases):
    sub=data['repeat']['weighted']; starts=[r[0] for r in sub['routes']]
    n0=len(data['facts'])
    dwell={int(k):f['inspection_units'] for k,f in data['facts'].items()}
    raw={int(k):f['nesw'] for k,f in data['facts'].items()}
    adj={v:[u for u in ne if u>=0] for v,ne in raw.items()}
    old={v:i for i,rr in enumerate(sub['routes']) for v in rr}
    base=max(sub['seconds']);rows=[];plans={}
    for ci in cases:
        if ci['status']!='reassign_bound':continue
        a,b=(int(ci[x]) for x in ('u','v'))
        link=edge(a,b)
        category='connected' if path_search(adj,[a],link,set(adj),b) else 'split'
        choices=[]
        for priority in permutations(range(3)):
            owner,kids=forest(starts,adj,link,priority)
            assert len(owner)==n0
            work=[-2,-2,-2]
            moved=0
            for v,count in dwell.items():
                i=owner[v]; work[i]+=count+2
                moved+=int(i!=old[v])
            choices.append((max(work),moved,priority,work,kids,owner))
        T,moved,perm,work,kids,o=min(choices,key=lambda x:x[:3])
        routes=[closed(kids,r) for r in starts]
        for i,r in enumerate(routes):
            assert len(r)==2*len(set(r))-1 and cost(set(r),dwell)==work[i]
            assert all(o[v]==i for v in r)
            assert all(y in adj[x] and edge(x,y)!=link for x,y in zip(r,r[1:]))
        assert len(set().union(*routes))==n0
        assert sum(work)==sum(sub['seconds'])
        assert all(set(x).isdisjoint(y) for x,y in combinations(routes,2))
        swap=''.join('ABC'[i] for i in perm)
        rows.append(dict(layout=data['layout'],u=a,v=b,status=category,priority=swap,
                    reassigned=moved,nodes=n0,original=base,replanned=T,ratio=T/base,
                    work=':'.join(map(str,work))))
        plans[f'{a}-{b}']=routes
    return rows,plans

def main():
    with (R/'obstruction_cases.csv').open(encoding='utf-8') as f:allcases=list(csv.DictReader(f))
    out=R/'fallback';out.mkdir(exist_ok=True)
    results=[]
    for file in sorted((R/'tracks').glob('*.json')):
        g=json.loads(file.read_text(encoding='utf8'))
        r,p=solve(g,[x for x in allcases if x['layout']==g['layout']])
        results.extend(r)
        (out/file.name).write_text(json.dumps(p,separators=(',',':')),encoding='utf8')
    record('recovery.csv',results)
    print(len(results),Counter(r['status'] for r in results))
    for field in ['ratio','reassigned']:
        v=sorted(x[field] for x in results)
        print(field,min(v),median(v),v[math.ceil(.99*len(v))-1],max(v))
    for k in [1,1.1,1.25,1.5,2,3]:
        count=sum(r['ratio']<=k for r in results)
        s=sum(r['status']=='local' and int(r['fixed_order_makespan'])<=int(r['old_makespan'])*k for r in allcases)
        print(k,count,s,count+s,len(allcases))
    assert len(results)==709
if __name__=='__main__':main()
