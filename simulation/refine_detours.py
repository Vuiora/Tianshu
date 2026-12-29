"""Optional, separately scored local refinement on known free maps. No real flight I/O.
No-go rectangles are in configuration space (for the centre, post-inflation).
The same rectangles cut exactly one original 80 cm lattice edge.
"""
import cv2
import math,json,gzip,heapq
from collections import defaultdict,Counter
from statistics import mean,median
import numpy as np
from common import OUT,REF,STUDY,verify,rows,split,write_csv,json_out,require,json_in,percentile
from planner import Planner,edge
cv2.setNumThreads(1)
HALF_SPANS=(8,4,12)
RADIUS=64

def fence(a,b,span):
    y,x=a
    v,w=b
    cy,cx=(y+v)//2,(x+w)//2
    require(sorted((abs(y-v),abs(x-w)))==[0,16])
    dy,dx=(span,2) if y==v else (2,span)
    return cy-dy,cx-dx,cy+dy,cx+dx

def valid_window(free,a,b,span,pad):
    h,w=free.shape
    t,l,m,n=fence(a,b,span)
    y=max(min(a[0],b[0])-pad,0)
    x=max(min(a[1],b[1])-pad,0)
    v=min(max(a[0],b[0])+pad+1,h)
    u=min(max(a[1],b[1])+pad+1,w)
    patch=free[y:v,x:u].copy()
    patch[max(0,t-y):m+1-y,max(0,l-x):n+1-x]=0
    return patch,y,x

def bridge_path(mask,a,b,y,x):
    """A* search with unit axis steps. Break ties by smaller heuristic."""
    sy,sx=a[0]-y,a[1]-x
    gy,gx=b[0]-y,b[1]-x
    if not mask[sy,sx] or not mask[gy,gx]:
        return []
    field=np.pad(mask,1)
    width=field.shape[1]
    val=field.tobytes()
    source=(sy+1)*width+sx+1
    target=(gy+1)*width+gx+1
    known={source:0}
    parent={}
    q=[(abs(gy-sy)+abs(gx-sx),0,source)]
    while q:
        _,rev,u=heapq.heappop(q)
        if known[u]!=-rev:
            continue
        if u==target:
            path=[]
            while True:
                row,col=divmod(u,width)
                path.append((row+y-1,col+x-1))
                if u==source:
                    return path[::-1]
                u=parent[u]
        cost=1-rev
        for z in (u+1,u-1,u-width,u+width):
            if val[z] and known.get(z,1<<50)>cost:
                known[z]=cost
                parent[z]=u
                row,col=divmod(z,width)
                heapq.heappush(q,(cost+abs(gy+1-row)+abs(gx+1-col),-cost,z))
    return []

def could_link(mask,a,b,span):
    img=mask.copy()
    t,l,m,n=fence(a,b,span)
    img[max(t,0):m+1,max(l,0):n+1]=0
    if not img[a] or not img[b]:
        return False
    cv2.floodFill(img,None,(a[1],a[0]),2,flags=4)
    return bool(img[b]==2)

def peers(shape,p,plan,i):
    # One-pixel-centre samples of a rectilinear path with integer vertices form an
    # exact separator for rectilinear unit moves on the same pixel lattice.
    mask=np.ones(shape,np.uint8)
    for j,walk in enumerate(plan.routes):
        if i==j:
            continue
        mask[p.xy[walk[0]]]=0
        for a,b in zip(walk,walk[1:]):
            y,x=p.xy[a]
            v,w=p.xy[b]
            mask[min(y,v):max(y,v)+1,min(x,w):max(x,w)+1]=0
    return cv2.distanceTransform(mask,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)

def verify_route(path,xy,segment,cut):
    length=0;rot=0;prev=None
    for x,y in zip(path,path[1:]):
        arc=([xy[x],xy[y]] if edge(x,y)!=cut else segment if x==cut[0] else segment[::-1])
        for a,b in zip(arc,arc[1:]):
            dy,dx=b[0]-a[0],b[1]-a[1]
            l=abs(dy)+abs(dx)
            require(dx*dy==0 and l in (1,16))
            step=(dy//l,dx//l)
            if prev is not None:
                rot+=int(prev!=step)+int((-step[0],-step[1])==prev)
            prev=step;length+=l
    return length,rot

def run_layout(g,miss):
    p=Planner(g)
    cat,ops,_=p.reference(None)
    plan=p.baseplan
    im=cv2.imdecode(np.frombuffer((STUDY/'data'/(g['layout']+'_furnitures.png')).read_bytes(),np.uint8),0)
    dist=cv2.distanceTransform(np.pad((im>=250).astype(np.uint8),1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
    bare=(dist>=9).astype(np.uint8)
    obligations=defaultdict(list)
    for o in miss:
        a,b=int(o['u']),int(o['v'])
        require(p.owner[a]==p.owner[b])
        obligations[p.owner[a]].append((a,b,int(o['missing'])))
    decisions=[];trace={}
    for i,items in obligations.items():
        separation=peers(im.shape,p,plan,i)
        safe=(bare & (separation>=16)).astype(np.uint8)
        used=Counter(edge(x,y) for x,y in zip(plan.routes[i],plan.routes[i][1:]))
        for a,b,n in items:
            origin,end=p.xy[a],p.xy[b]
            require(used[a,b]==2,'unsafe bridge assumption')
            for span in HALF_SPANS:
                patch,y,x=valid_window(safe,origin,end,span,RADIUS)
                segment=bridge_path(patch,origin,end,y,x)
                scope='patch'
                if not segment:
                    if could_link(safe,origin,end,span):
                        scope='extended'
                        pad=RADIUS
                        while not segment and pad<max(im.shape):
                            pad*=2
                            patch,y,x=valid_window(safe,origin,end,span,pad)
                            segment=bridge_path(patch,origin,end,y,x)
                        require(segment,'search incomplete')
                    elif could_link(bare,origin,end,span):
                        scope='reserved'
                    else:
                        scope='no_path'
                z=dict(layout=g['layout'],split=split(g['layout']),u=a,v=b,owner='ABC'[i],
                       missing=n,span=span,method=scope,nominal=max(p.baseplan.times),revised_clear=max(plan.times),
                       steps='',t='',turns='',t25='',by150=0,peer_min='',obstacle_min='')
                if segment:
                    require((segment[0],segment[-1])==(origin,end))
                    ys,xs=zip(*segment)
                    q=np.asarray(ys);r=np.asarray(xs)
                    lower=(float(dist[q,r].min())-.5-math.sqrt(.5))*.05
                    spacing=float(separation[q,r].min())*.05
                    require(lower>=.38 and spacing>=.76)
                    tt,ll,bb,rr=fence(origin,end,span)
                    require(not any(tt<=v<=bb and ll<=w<=rr for v,w in segment))
                    moves,turns=verify_route(plan.routes[i],p.xy,segment,(a,b))
                    seconds=list(plan.times)
                    seconds[i]+=2*((len(segment)-1)/16-1)
                    require(seconds[i]==moves/16+sum(p.dwell[v] for v in set(plan.routes[i])))
                    rotations=list(plan.turns);rotations[i]=turns
                    z.update(steps=len(segment)-1,t=max(seconds),turns=turns,
                             t25=max(t+.25*f for t,f in zip(seconds,rotations)),by150=int(2*max(seconds)<=3*z['nominal']),
                             peer_min=spacing,obstacle_min=lower)
                    trace[f'{a}:{b}:{span}']=segment
                decisions.append(z)
    target=OUT/'bridges'
    target.mkdir(parents=True,exist_ok=True)
    with (target/(g['layout']+'.json.gz')).open('wb') as fp:
        with gzip.GzipFile(fileobj=fp,mode='wb',compresslevel=6,mtime=0,filename='') as f:
            f.write(json.dumps(trace,separators=(',',':')).encode())
    return decisions

def main():
    verify()
    failed=defaultdict(list)
    for row in rows(OUT/'route_cases.csv'):
        if row['status']=='unreachable':
            failed[row['layout']].append(row)
    results=[];summary=[]
    for name,miss in sorted(failed.items()):
        v=run_layout(json_in(REF/'tracks'/(name+'.json')),miss)
        results.extend(v)
        print(name,len(miss),Counter(o['method'] for o in v if o['span']==8),flush=True)
    baseline={v['group']:v for v in rows(OUT/'route_summary.csv')}
    for w in HALF_SPANS:
        for group in ('all','dev','test'):
            r=[x for x in results if x['span']==w and (group=='all' or x['split']==group)]
            ready=[x for x in r if x['t']!='']
            ct=Counter(x['method'] for x in r)
            base=baseline[group]
            record=dict(span=w,group=group,attempts=len(r),repaired=len(ready),
                patch=ct['patch'],extended=ct['extended'],reserved=ct['reserved'],no_path=ct['no_path'],
                pass150=sum(x['by150'] for x in r),
                all_cases=int(base['n']),total_pass150=int(base['revised_pass150'])+sum(x['by150'] for x in r),
                steps_median=median(x['steps'] for x in ready),max_steps=max(x['steps'] for x in ready),
                min_clearance=min(x['obstacle_min'] for x in ready),min_peers=min(x['peer_min'] for x in ready))
            print(record)
            summary.append(record)
    require(len(results)==3*935)
    write_csv(OUT/'detour_cases.csv',results)
    write_csv(OUT/'detour_summary.csv',summary)
if __name__=='__main__':
    main()
