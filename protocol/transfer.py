"""Repair only the detached branch of a fixed tree; no online flight commands."""
from recovery import cost,closed,edge,Counter,record,R,Path,csv,median,json,math
from collections import defaultdict
from itertools import product
def repair(g,case):
    sub=g['repeat']['weighted']; routes=sub['routes']
    starts=[v[0] for v in routes]; old=sub['seconds']
    cut=edge(int(case['u']),int(case['v'])); broken='ABC'.index(case['zone'])
    previous={v:i for i,r in enumerate(routes) for v in r}
    adj={int(k):[u for u in x['nesw'] if u>=0] for k,x in g['facts'].items()}
    dwell={int(k):x['inspection_units'] for k,x in g['facts'].items()}
    tree={u:set() for u in adj}
    for r in routes:
        for x,y in zip(r,r[1:]):tree[x].add(y)
    a,b=cut;assert b in tree[a] and a in tree[b]
    tree[a].remove(b);tree[b].remove(a)
    active=set(starts);q=starts[:]
    for x in q:
        for y in tree[x]:
            if y not in active:q.append(y);active.add(y)
    lost=adj.keys()-active
    assert (a in lost)^(b in lost)
    root=a if a in lost else b
    order=[root];parent={root:-1}
    for x in order:
        for y in sorted(tree[x]):
            if y not in parent:order.append(y);parent[y]=x
    assert set(order)==lost
    out=defaultdict(dict)
    # Track any one certified attachment per receiving zone. All give the same closed walk length.
    for x in order:
        for y in adj[x]:
            if y not in lost and edge(x,y)!=cut:
                z=previous[y]; assert z!=broken
                out[x].setdefault(z,(x,y))
    other={};inside={};mass={}
    for x in reversed(order):
        inside[x]=out[x].copy();mass[x]=2+dwell[x]
        for y in sorted(tree[x]):
            if y==parent[x]:continue
            inside[x].update(inside[y]);mass[x]+=mass[y]
    if not inside[root]:
        assert case['status']=='unreachable' and len(lost)==int(case['lost_even_with_reassignment'])
        return None
    other[root]={}
    for x in order[1:]:
        v=parent[x];other[x]={**other[v],**out[v]}
        for w in sorted(tree[v]):
            if w not in (x,parent[v]):other[x].update(inside[w])
    initial=old.copy();initial[broken]-=mass[root]
    options=[]
    for i,link in inside[root].items():
        work=initial[:];work[i]+=mass[root]
        options.append((max(work),1,(-1,-1),(link,),work))
    for x in order[1:]:
        for i,j in product(inside[x],other[x]):
            if i==j:continue
            work=initial[:];work[i]+=mass[x];work[j]+=mass[root]-mass[x]
            options.append((max(work),2,edge(x,parent[x]),(inside[x][i],other[x][j]),work))
    T,segments,c,joins,work=min(options)
    if segments==2:
        u,v=c;tree[u].remove(v);tree[v].remove(u)
    for u,v in joins:
        assert v in adj[u] and edge(u,v)!=cut
        tree[u].add(v);tree[v].add(u)
    seen=set(starts);kids={u:[] for u in adj};q=starts[:]
    for x in q:
        for y in sorted(tree[x]):
            if y not in seen:seen.add(y);kids[x].append(y);q.append(y)
    updates=[closed(kids,r) for r in starts]
    assert len(seen)==len(adj) and sum(len(set(r)) for r in updates)==len(adj)
    assert sum(work)==sum(old)
    for i,r in enumerate(updates):
        assert r[0]==r[-1]==starts[i] and cost(set(r),dwell)==work[i]
        assert all(v in adj[u] and edge(u,v)!=cut for u,v in zip(r,r[1:]))
    assert sum(int(previous[v]!=i) for i,r in enumerate(updates) for v in set(r))==len(lost)
    return dict(u=a,v=b,detached=len(lost),pieces=segments,extra_cut=list(c),attachments=joins,routes=updates,work=work)
def main():
    with (R/'obstruction_cases.csv').open(encoding='utf8') as f:allcases=list(csv.DictReader(f))
    with (R/'recovery.csv').open(encoding='utf8') as f:base={(r['layout'],r['u'],r['v']):r for r in csv.DictReader(f)}
    out=R/'transfer';out.mkdir(exist_ok=True);stats=[]
    for file in sorted((R/'tracks').glob('*.json')):
        g=json.loads(file.read_text(encoding='utf8'));plans=[]
        for c in allcases:
            if c['layout']!=g['layout'] or c['status']=='local': continue
            plan=repair(g,c)
            if not plan:continue
            ref=base[g['layout'],c['u'],c['v']]
            t0=int(ref['original']);t1=int(ref['replanned']);tr=max(plan['work'])
            plans.append(plan)
            stats.append(dict(layout=g['layout'],u=c['u'],v=c['v'],status=ref['status'],original=t0,
                    new_bfs=t1,transfer=tr,hybrid=min(t1,tr),bfs_moved=ref['reassigned'],detached=plan['detached'],
                    pieces=plan['pieces'],ratio=tr/t0,repaired_ratio=min(tr,t1)/t0))
        (out/file.name).write_text(json.dumps(plans,separators=(',',':')),encoding='utf8')
    record('transfer.csv',stats)
    print(len(stats),Counter(r['pieces'] for r in stats))
    for field in ['ratio','repaired_ratio','detached']:
        v=sorted(x[field] for x in stats)
        print(field,min(v),median(v),v[math.ceil(.99*len(v))-1],max(v))
    print('win/tie/loss',Counter((x['new_bfs']>x['transfer'])-(x['new_bfs']<x['transfer']) for x in stats))
    for k in [1,1.1,1.25,1.5,2,3]:
        agg=[sum(100*r[f]<=round(100*k)*r['original'] for r in stats) for f in ['new_bfs','transfer','hybrid']]
        s=sum(r['status']=='local' and 100*int(r['fixed_order_makespan'])<=int(r['old_makespan'])*round(100*k) for r in allcases)
        print(k,agg,s,s+agg[-1],len(allcases))
if __name__=='__main__':main()
