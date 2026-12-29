"""Construct 5 cm access branches to additional 80 cm targets, holding all three
origins fixed. No closure or radio gate in this separate, full-denominator study.
The original 7,942 targets remain mandatory. Extra points need inspection time.
"""
import cv2,json,gzip,math
import numpy as np
from array import array
from collections import deque,defaultdict
from statistics import mean,median
from common import OUT,REF,STUDY,verify,require,rows,json_in,write_csv,json_out,split
from geometry import source,space,clearance
cv2.setNumThreads(1)
def expand(path):
    out=[path[0]]
    for (r,c),(y,x) in zip(path,path[1:]):
        require(abs(y-r)+abs(x-c)==16)
        out.extend([(r+(y-r)*k//16,c+(x-c)*k//16) for k in range(1,17)])
    return out

def mask_for(bare,walks,i):
    m=np.ones_like(bare,dtype=np.uint8)
    for j,q in enumerate(walks):
        if j!=i:
            rr,cc=zip(*q)
            m[rr,cc]=0
    # For perpendicular and parallel integer unit steps, closest separation
    # between two axis-aligned, disjoint paths occurs at integer samples.
    return bare & (cv2.distanceTransform(m,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)>=16)

def bfs(mask,seeds,goals):
    """Return a shortest path forest from all pixels already in a flight path."""
    width=mask.shape[1]
    avail=bytearray(mask.tobytes())
    pred=array('i',[-1])*len(avail)
    queue=deque()
    for y,x in seeds:
        ix=y*width+x
        if pred[ix]==-1:
            require(avail[ix]==1,'reservation intersects active path')
            queue.append(ix)
            avail[ix]=0
            pred[ix]=ix
    # Outside is sealed by geometry.clearance (at least eight pixels of zeros).
    require(not any((mask[0].any(),mask[-1].any(),mask[:,0].any(),mask[:,-1].any())))
    while queue:
        x=queue.popleft()
        for y in (x-1,x+1,x-width,x+width):
            if avail[y]:
                avail[y]=0
                pred[y]=x
                queue.append(y)
    paths={}
    for y,x in goals:
        v=y*width+x
        if pred[v]<0:continue
        seq=[]
        while pred[v]!=v:
            seq.append(divmod(v,width))
            v=pred[v]
        seq.append(divmod(v,width))
        if len(seq)>1:paths[(y,x)]=seq
    return paths

def work(path,dwell):
    return (len(path)-1)+sum(dwell.get(x,0) for x in set(path))
def augment(path,branches,targets,dwell,limit):
    budget=limit-work(path,dwell)
    used=set(path)
    children=defaultdict(list)
    for t in sorted(targets,key=lambda x:(len(branches[x]),x)):
        if t in used:continue
        sequence=branches[t];fresh=[]
        for x in sequence:
            if x in used:
                parent=x;break
            fresh.append(x)
        else:raise ValueError('disconnected target')
        price=2*len(fresh)+sum(dwell.get(x,0) for x in fresh)
        if price>budget:continue
        budget-=price
        for x in reversed(fresh):
            children[parent].append(x)
            used.add(x);parent=x
    out=[]
    for x in path:
        out.append(x)
        if x not in children:continue
        stack=[(x,iter(children.pop(x)))]
        while stack:
            z,it=stack[-1]
            y=next(it,None)
            if y is None:
                stack.pop()
                if stack:out.append(stack[-1][0])
            else:
                out.append(y)
                stack.append((y,iter(children.pop(y,()))))
    require(not children and set(out)==used)
    require(work(out,dwell)<=limit)
    return out

def condensed(path):
    # Store only turn vertices (coordinates in 5 cm pixels).
    a=np.asarray(path)
    keep=np.any(np.diff(a,2,axis=0)!=0,axis=1)
    return a[np.r_[True,keep,True]].tolist() if len(path)>1 else a.tolist()
def turns(path):
    dirs=np.diff(np.array(path),axis=0)
    return int((1-(dirs[1:]*dirs[:-1]).sum(axis=1)).sum())
def budget_with_yaw(path,branches,targets,dwell,limit):
    """Take the longest feasible prefix of the nearest-first detour list.
    Adding a branch inserts a closed walk without deleting old visits. Angular
    distance is a metric, so inserted turns cannot reduce prior rotation cost.
    One 90-degree turn costs 0.25 units, i.e. 4 fine-grid traversal ticks.
    """
    require(work(path,dwell)+4*turns(path)<=limit)
    order=sorted(targets,key=lambda x:(len(branches[x]),x))
    low,high=0,len(order)+1
    best=path
    while high-low>1:
        mid=(low+high)//2
        proposal=augment(path,branches,order[:mid],dwell,math.inf)
        if work(proposal,dwell)+4*turns(proposal)<=limit:
            best=proposal;low=mid
        else:high=mid
    return best
def trial(name,im,h):
    D=clearance(im)
    allxy,adj,_,cc=space(D)
    dwell={x:16*(1+2*int(-1 in y)) for x,y in zip(allxy,adj)}
    g=json_in(REF/'tracks'/(name+'.json'))
    require(g['source_sha256']==h)
    with gzip.open(OUT/'routes'/(name+'.json.gz'),'rt') as f:archive=json.load(f)
    tracks=[expand([allxy[v] for v in archive['paths'][i]]) for i in archive['cases']['-1:-1']['revised']]
    orig=set().union(*tracks)&set(allxy)
    require(orig=={allxy[i] for i in cc[0]})
    initial=set(allxy)-orig
    frozen=max(g['repeat']['weighted']['seconds'])
    bare=(D>=9).astype(np.uint8)
    first=[bfs(mask_for(bare,tracks,i),tracks[i],initial) for i in range(3)]
    reachable=set().union(*(x.keys() for x in first))
    assigned=[set() for _ in range(3)]
    for t in sorted(reachable):
        i=min((j for j in range(3) if t in first[j]),key=lambda j:(len(first[j][t]),j))
        assigned[i].add(t)
    reference=next(x for x in rows(REF/'refine.csv') if x['layout']==name and x['step_px']=='1')
    geomax=int(reference['from_entry'])
    require(len(orig)+len(reachable)<=geomax)
    result=[];detail=dict(layout=name,scale_m=.05,source=h,flights={})
    for mode,limit in [('base',frozen*16),('same_budget',frozen*16),('bounded',frozen*24),
                       ('bounded25',frozen*24),('expanded',math.inf)]:
        walks=tracks.copy()
        todo=initial.copy()
        if mode!='base':
            # Provisional Voronoi allocation, then a second pass for the leftovers.
            for sweep in range(2):
                order=sorted(range(3),key=lambda i:(work(walks[i],dwell),i))
                for rank,i in enumerate(order):
                    goals=todo if sweep else (todo&assigned[i])
                    remain=limit-work(walks[i],dwell)
                    if not goals or remain<18:continue
                    if rank==0 and sweep==0:found=first[i]
                    else:found=bfs(mask_for(bare,walks,i),walks[i],goals)
                    chosen=goals&found.keys()
                    allocate=budget_with_yaw if mode=='bounded25' else augment
                    walks[i]=allocate(walks[i],found,chosen,dwell,limit)
                    todo.difference_update(walks[i])
        counts=[len(set(w)&dwell.keys()) for w in walks]
        times=[work(w,dwell)/16 for w in walks]
        rot=[turns(w) for w in walks]
        extra=sum(counts)-len(orig)
        require(sum(counts)==len(allxy)-len(todo) and len(todo)<=len(initial))
        result.append(dict(layout=name,split=split(name),mode=mode,targets=len(allxy),prior=len(orig),
           full_access=geomax,reachable_with_peer_reservations=len(reachable)+len(orig),
           covered=sum(counts),extra=extra,share=sum(counts)/len(allxy),
           counts=':'.join(map(str,counts)),work=':'.join(map(str,times)),nominal=frozen,
           makespan=max(times),ratio=max(times)/frozen,with_turns=max(t+.25*k for t,k in zip(times,rot)),
           total_work=sum(times),missing=len(todo),raw_min_slots=max(max((11*d+1279)//1280 for d in counts),
                               (1+sum((11*d+1279)//1280 for d in counts))//2)))
        detail['flights'][mode]=[condensed(w) for w in walks]
    folder=OUT/'expanded'
    folder.mkdir(exist_ok=True)
    with (folder/(name+'.json.gz')).open('wb') as fp:
        with gzip.GzipFile(fileobj=fp,filename='',mode='wb',compresslevel=5,mtime=0) as f:
            f.write(json.dumps(detail,separators=(',',':')).encode())
    return result

def run():
    verify()
    report=[]
    for name,image,h in source():
        v=trial(name,image,h);report.extend(v)
        print(name,[(r['covered'],round(r['ratio'],2)) for r in v],flush=True)
    write_csv(OUT/'expanded_maps.csv',report)
    summary=[]
    for tag in ('all','dev','test'):
        for mode in ('base','same_budget','bounded','bounded25','expanded'):
            d=[q for q in report if (tag=='all' or q['split']==tag) and q['mode']==mode]
            t=dict(group=tag,mode=mode,n=len(d))
            for k in ('targets','prior','full_access','reachable_with_peer_reservations','covered','extra','missing',
                   'nominal','makespan','total_work'):t[k]=sum(q[k] for q in d)
            t.update(share=t['covered']/t['targets'],mean_map_share=mean(x['share'] for x in d),
              median_time_ratio=median(x['ratio'] for x in d),max_time_ratio=max(x['ratio'] for x in d),
              maps_above95=sum(x['share']>=.95 for x in d),raw_exceeding_four=sum(x['raw_min_slots']>4 for x in d))
            summary.append(t)
    print(summary[:5])
    write_csv(OUT/'expanded_summary.csv',summary)
if __name__=='__main__':run()
