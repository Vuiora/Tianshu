"""Single link closure before first use. All layouts, all used edges, no probabilities."""
from collections import deque,Counter
from pathlib import Path
from statistics import median
import json,csv,math
R=Path(__file__).resolve().parent/'report'
def edge(a,b):
    return (a,b) if a<b else (b,a)
def path_search(adj,starts,forbid,allowed,target=None):
    pred={x:None for x in starts}
    queue=deque(starts)
    while queue:
        v=queue.popleft()
        if v==target:
            path=[]
            while v is not None:
                path.append(v);v=pred[v]
            return path[::-1]
        for u in adj[v]:
            if u in allowed and u not in pred and edge(v,u)!=forbid:
                pred[u]=v;queue.append(u)
    return set(pred) if target is None else []
def record(name,rows):
    with (R/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    all_rows=[];summary=[]
    for file in sorted((R/'tracks').glob('*.json')):
        g=json.loads(file.read_text(encoding='utf8'))
        sub=g['repeat']['weighted']; routes=sub['routes']
        times=sub['seconds']; baseline=max(times)
        starts=[r[0] for r in routes]; nodes=set(map(int,g['facts']))
        adj={int(k):[u for u in v['nesw'] if u!=-1] for k,v in g['facts'].items()}
        cases=[]
        for i,r in enumerate(routes):
            zone=set(r)
            freq=Counter(edge(a,b) for a,b in zip(r,r[1:]));assert set(freq.values())=={2}
            assert len(freq)==len(zone)-1
            for (a,b) in freq:
                link=(a,b)
                detour=path_search(adj,[a],link,zone,b)
                extra='';new='';loss=0
                if detour:
                    assert detour[0]==a and detour[-1]==b and len(detour)>=4
                    assert all(edge(v,u)!=link and u in adj[v] for v,u in zip(detour,detour[1:]))
                    # Substitute forward and reverse traversals. Intermediate vertices are transit only.
                    extra=2*(len(detour)-2)
                    new=max(baseline,times[i]+extra)
                    kind='local'
                else:
                    # An unreachable endpoint proves a cut inside this zone.
                    reachable=path_search(adj,starts,link,nodes)
                    loss=len(nodes-reachable)
                    kind='reassign_bound' if not loss else 'unreachable'
                cases.append(dict(layout=g['layout'],zone='ABC'[i],u=a,v=b,status=kind,
                     lost_even_with_reassignment=loss,local_added_steps=extra,old_makespan=baseline,
                     fixed_order_makespan=new,detour=':'.join(map(str,detour))))
        assert len(cases)==len(nodes)-3
        count=Counter(r['status'] for r in cases)
        inc=[x['fixed_order_makespan']-baseline for x in cases if x['status']=='local']
        summary.append(dict(layout=g['layout'],edges=len(cases),local=count['local'],
            reassign_bound=count['reassign_bound'],unreachable=count['unreachable'],
            local_fraction=count['local']/len(cases),no_slowdown=inc.count(0),
            worst_unreachable=max(x['lost_even_with_reassignment'] for x in cases)))
        all_rows.extend(cases)
    assert len(summary)==20
    record('obstruction.csv',summary);record('obstruction_cases.csv',all_rows)
    print(len(all_rows),Counter(x['status'] for x in all_rows))
    d=sorted(r['local_added_steps'] for r in all_rows if r['status']=='local')
    m=sorted(r['fixed_order_makespan']-r['old_makespan'] for r in all_rows if r['status']=='local')
    for seq in [d,m]:print('median, P99, max, zero count',median(seq),seq[math.ceil(len(seq)*.99)-1],max(seq),seq.count(0))
    print('median local by layout',median(r['local_fraction'] for r in summary))
if __name__=='__main__':main()
