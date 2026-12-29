"""Auditable 2D patrol. Source images are raster occupancy test fixtures, not flight logs."""
import csv, json, hashlib, math, sys, urllib.request, itertools, argparse
from pathlib import Path
from collections import deque
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
OUT = ROOT / "report"
cv2.setNumThreads(1)
DYDX=((-1,0),(0,1),(1,0),(0,-1))
PX=.05
def write_csv(fn,rows):
    with (OUT/fn).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
def source(download=False):
    DATA.mkdir(exist_ok=True)
    with (ROOT.parent/'maps.tsv').open(encoding='utf8') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            path=DATA/r['file']
            if not path.exists() and download:
                if not r['url'].startswith('https://raw.githubusercontent.com/ipa320/ipa_coverage_planning/'): raise ValueError("unexpected source")
                b=urllib.request.urlopen(r['url'],timeout=30).read()
            else:
                b=path.read_bytes()
            if hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=r['git_blob']:
                raise ValueError(f"Source mismatch {path.name}")
            if not path.exists(): path.write_bytes(b)
            im=cv2.imdecode(np.frombuffer(b,np.uint8),0)
            yield path.name.split('_furnitures')[0],im,hashlib.sha256(b).hexdigest()
def clearance(im,threshold=250):
    f=(im>=threshold).astype(np.uint8)
    return cv2.distanceTransform(np.pad(f,1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
def space(D,step=16,offset=8,margin=9):
    """Environment oracle only. Test every pixel centre on every candidate linear move."""
    Y,X=np.nonzero(D[offset::step,offset::step]>=margin)
    coords=list(zip(map(int,Y*step+offset),map(int,X*step+offset)))
    pos={v:i for i,v in enumerate(coords)}
    nbr=[[-1]*4 for _ in coords]; bound=np.zeros((len(coords),4))
    for i,(y,x) in enumerate(coords):
        for k,(dy,dx) in enumerate(DYDX):
            yy,xx=y+dy*step,x+dx*step
            if not(0<=yy<D.shape[0] and 0<=xx<D.shape[1]):continue
            if k in (0,3) and (yy,xx) in pos:
                mid=bound[pos[yy,xx],(k+2)%4]
            else:
                mid=float(D[min(y,yy):max(y,yy)+1,min(x,xx):max(x,xx)+1].min())
            bound[i,k]=mid
            if mid>=margin: nbr[i][k]=pos[yy,xx]
    cc=[]; seen=set()
    for i in range(len(coords)):
        if i in seen:continue
        q=[i]; seen.add(i)
        for v in q:
            for u in nbr[v]:
                if u>=0 and u not in seen: seen.add(u);q.append(u)
        cc.append(q)
    cc.sort(key=lambda c:-len(c))
    return coords,nbr,bound,cc
def explore(start,scan):
    """One local four-way query on arrival. An unseen side is never used for a move."""
    plan=[start]; idx={}; todo=[(start,0)]; obs={}
    while todo:
        v,j=todo[-1]
        if j==0:
            idx[v]=len(plan)-1; obs[v]=tuple(scan(v))
        if j==4:
            todo.pop()
            if todo:plan.append(todo[-1][0])
        else:
            todo[-1]=(v,j+1)
            u=obs[v][j]
            if u>=0 and u not in obs:
                plan.append(u);todo.append((u,0))
    return plan,idx,obs
def bf_tree(obs,start):
    seen={start}; q=[start]; kids={i:[] for i in obs}
    for v in q:
        for u in obs[v]:
            if u>=0 and u not in seen:
                kids[v].append(u);seen.add(u);q.append(u)
    assert seen==set(obs)
    return kids
def preorder(tree,start):
    seq=[]; stk=[start]
    while stk:
        v=stk.pop();seq.append(v);stk.extend(reversed(tree[v]))
    return seq
def cut2(tree,start,work):
    """Exact connected 3-piece minimax over a fixed tree. O(n^2) time, O(n) memory."""
    p=preorder(tree,start);n=len(p);assert n>=3
    sub={};size={}
    for v in reversed(p):
        sub[v]=int(work[v])+sum(sub[u] for u in tree[v])
        size[v]=1+sum(size[u] for u in tree[v])
    a=np.array([sub[v] for v in p],dtype=np.int64)
    best=(int(a[0])+1,0,0)
    for i in range(1,n-1):
        j=i+1; z=a[j:]; mid=size[p[i]]-1
        # If the later cut lies inside this subtree, mass z was counted in a[i].
        costs=np.maximum(z,np.maximum(a[i],a[0]-a[i]-z))
        if mid:
            costs[:mid]=np.maximum(z[:mid],np.maximum(a[i]-z[:mid],a[0]-a[i]))
        b=int(costs.argmin()); cand=(int(costs[b]),i,j+b)
        if cand<best: best=cand
    return (p[best[1]],p[best[2]]),best[0]
def walks(tree,start,cuts):
    routes=[]
    for root in (start,)+cuts:
        path=[root];st=[(root,0)]
        while st:
            v,k=st[-1]
            if k==len(tree[v]):
                st.pop()
                if st:path.append(st[-1][0])
            else:
                st[-1]=(v,k+1); u=tree[v][k]
                if u not in cuts:
                    st.append((u,0));path.append(u)
        routes.append(path)
    return routes
def timewalk(path,dwell):
    r=[];seen=set(); stamps={}
    for i,v in enumerate(path):
        if i:r.append(v)
        else:r.append(v)
        if v not in seen:
            seen.add(v);r.extend([v]*int(dwell[v]));stamps[v]=len(r)-1
    return r,stamps
def verify_walks(routes,obs,bound,coords,dwell,step=16):
    """No teleportation. Check every segment, and every simultaneous linear interpolation."""
    used=set(); tracks=[]; wall=math.inf; pair=math.inf; batches=[]
    for path in routes:
        assert path[0]==path[-1] and used.isdisjoint(path)
        used.update(path)
        for a,b in zip(path,path[1:]):
            k=obs[a].index(b);assert bound[a,k]>=9 and obs[b][(k+2)%4]==a
            wall=min(wall,bound[a,k])
        track,stamp=timewalk(path,dwell);tracks.append(track);batches.append(stamp)
    assert used==set(obs)
    tt=[len(x)-1 for x in tracks]
    pos=np.array(coords,dtype=float)
    for x,y in itertools.combinations(tracks,2):
        m=max(len(x),len(y))
        d=pos[x+[x[-1]]*(m-len(x))]-pos[y+[y[-1]]*(m-len(y))]
        dv=np.diff(d,axis=0)
        u=np.clip(-(d[:-1]*dv).sum(1)/np.maximum(1,(dv*dv).sum(1)),0,1)
        pair=min(pair,float(np.linalg.norm(d[:-1]+u[:,None]*dv,axis=1).min())*PX)
    lower=(wall-.5-math.sqrt(.5))*PX
    assert lower>=.38 and pair>=.76
    return tt,lower,pair,batches
def solve(name,im,sha,extra=2,offset=8,threshold=250,record=False):
    D=clearance(im,threshold);coords,nbr,bound,cc=space(D,offset=offset)
    comp=cc[0]
    # Test fixture supplies one feasible origin in the largest component, not an estimated entry.
    root=comp[0]
    path,seen,obs=explore(root,lambda v:nbr[v]);assert set(obs)==set(comp)
    tree=bf_tree(obs,root)
    assert len(path)==2*len(obs)-1
    for a,b in zip(path,path[1:]):assert b in obs[a]
    difficult={v:sum(u>=0 for u in a)<4 for v,a in obs.items()}
    dwell={v:1+extra*int(difficult[v]) for v in obs}
    work={v:vv+2 for v,vv in dwell.items()}
    c0,opt0=cut2(tree,root,{v:1 for v in obs})
    c1,opt1=cut2(tree,root,work)
    assert max(map(lambda r:len(set(r)),walks(tree,root,c0)))==opt0
    versions={'solo':(),'equal':c0,'weighted':c1}
    row=dict(layout=name,offset=offset,threshold=threshold,extra=extra,all_nodes=len(coords),components=len(cc),nodes=len(obs),fraction=len(obs)/len(coords),
             boundary=sum(difficult.values()),edges=sum(t>=0 for a in obs.values() for t in a)//2,
             cold_steps=len(path)-1,cold_scan_units=len(obs)+len(path)-1)
    trace={}
    for policy,cuts in versions.items():
        routes=walks(tree,root,cuts)
        tt,lower,pair,stamps=verify_walks(routes,obs,bound,coords,dwell)
        row[policy]=max(tt)
        row[policy+'_sum']=sum(tt)
        if policy!='solo':
            row[policy+'_minwall']=round(lower,6)
            row[policy+'_minpair']=round(pair,6)
        if policy=='weighted':
            row['work_abc']=':'.join(map(str,tt));row['points_abc']=':'.join(str(len(x)) for x in stamps)
            assert max(tt)==opt1-2
        if record:
            trace[policy]=dict(routes=routes,checked=stamps,seconds=tt)
    assert row['equal']>=row['weighted']
    row['saving']=1-row['weighted']/row['equal'];row['speedup']=row['solo']/row['weighted']
    if record:
        # All vertex ids refer to one raster. Each fact ties a local scan to geometry and a route.
        facts={v:{'rc':coords[v],'first_arrival':seen[v],'nesw':obs[v],
                  'min_distance_px':np.round(bound[v],5).tolist(),'inspection_units':dwell[v]} for v in obs}
        obj=dict(layout=name,source_sha256=sha,origin=root,component_sizes=list(map(len,cc)),cold=path,facts=facts,repeat=trace)
        (OUT/'tracks'/f'{name}.json').write_text(json.dumps(obj,separators=(',',':')),encoding='utf-8')
    return row
def main():
    p=argparse.ArgumentParser();p.add_argument('--download',action='store_true');p.add_argument('--all',action='store_true');args=p.parse_args()
    (OUT/'tracks').mkdir(parents=True,exist_ok=True)
    rows=[];sens=[]
    for name,im,sha in source(args.download):
        r=solve(name,im,sha,record=True);rows.append(r)
        print(name,r['nodes'],r['all_nodes'],r['solo'],r['equal'],r['weighted'],flush=True)
        if args.all:
            for e,o,h in [(0,8,250),(1,8,250),(4,8,250),(2,0,250),(2,4,250),(2,12,250),(2,8,255)]:
                sens.append(solve(name,im,sha,e,o,h))
    write_csv('geometry.csv',rows)
    if sens:write_csv('sensitivity.csv',sens)
if __name__=='__main__':main()
