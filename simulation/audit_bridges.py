"""Independent, integer morphology audit of fine-grid paths. No planner imports."""
from collections import Counter,defaultdict
import gzip, json
import cv2
import numpy as np
from common import OUT,REF,STUDY,verify,rows,json_in,require,digest,write_csv,json_out
cv2.setNumThreads(1)

def disk(radius):
    y,x=np.mgrid[-radius:radius+1,-radius:radius+1]
    return ((y*y+x*x)<radius*radius).astype(np.uint8)

def rect(a,b,span):
    y,x=a
    z,w=b
    cy,cx=(y+z)//2,(x+w)//2
    r,c=(2,span) if x==w else (span,2)
    return cy-r,cy+r,cx-c,cx+c

def connected(mask,a,b,rct,pad=None):
    h,w=mask.shape
    y1,y2,x1,x2=rct
    if pad:
        top=max(min(a[0],b[0])-pad,0)
        left=max(min(a[1],b[1])-pad,0)
        h=min(h,max(a[0],b[0])+pad+1)
        w=min(w,max(a[1],b[1])+pad+1)
    else:
        top=left=0
    region=mask[top:h,left:w].copy()
    region[max(0,y1-top):y2-top+1,max(0,x1-left):x2-left+1]=0
    _,grid=cv2.connectedComponents(region,connectivity=4)
    left_id=grid[a[0]-top,a[1]-left]
    return left_id!=0 and left_id==grid[b[0]-top,b[1]-left]

def expand(sections):
    out=[sections[0]]
    for (y,x),(v,w) in zip(sections,sections[1:]):
        require(sorted([abs(y-v),abs(x-w)])==[0,16])
        out.extend((y+(v-y)*k//16,x+(w-x)*k//16) for k in range(1,17))
    return np.array(out,dtype=np.int32)

def turn_count(points):
    movement=np.diff(points,axis=0)
    require((np.abs(movement).sum(axis=1)==1).all())
    return int(np.sum(1-(movement[:-1]*movement[1:]).sum(axis=1)))

def audit(layout,items):
    g=json_in(REF/'tracks'/(layout+'.json'))
    with gzip.open(OUT/'bridges'/(layout+'.json.gz'),'rt') as f:
        paths=json.load(f)
    image=STUDY/'data'/(layout+'_furnitures.png')
    require(digest(image)==g['source_sha256'])
    ar=cv2.imdecode(np.frombuffer(image.read_bytes(),np.uint8),0)
    free=cv2.erode((ar>=250).astype(np.uint8),disk(9),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    xys={int(k):tuple(v['rc']) for k,v in g['facts'].items()}
    cost={int(k):3 if -1 in v['nesw'] else 1 for k,v in g['facts'].items()}
    walks=g['repeat']['weighted']['routes']
    work=[len(r)-1+sum(cost[k] for k in set(r)) for r in walks]
    require(sum(len(set(t)) for t in walks)==len(xys)==len(set().union(*walks)))
    samples=[expand([xys[v] for v in path]) for path in walks]
    active=[set(t) for t in walks]
    rotations=list(map(turn_count,samples))
    for i,z in enumerate(samples):
        require((z[0]==z[-1]).all() and np.all(free[tuple(z.T)]))
    safe=[]
    for i in range(3):
        rsv=np.ones_like(free)
        for j,trajectory in enumerate(samples):
            if i!=j:
                rsv[tuple(trajectory.T)]=0
        mask=cv2.erode(rsv,disk(16),borderType=cv2.BORDER_CONSTANT,borderValue=1) & free
        require(np.all(mask[tuple(samples[i].T)]))
        safe.append(mask)
    verified=Counter()
    missing=Counter()
    for r in items:
        u,v,h=(int(r[k]) for k in ['u','v','span'])
        ident=f'{u}:{v}:{h}'
        a,b=xys[u],xys[v]
        i='ABC'.index(r['owner'])
        require({u,v}<=active[i] and max(work)==int(r['nominal']))
        fence=rect(a,b,h)
        low,high,left,right=fence
        indexes=[ix for ix,uv in enumerate(zip(walks[i],walks[i][1:])) if set(uv)=={u,v}]
        require(len(indexes)==2)
        if r['method'] in ('no_path','reserved'):
            require(not connected(safe[i],a,b,fence) and connected(free,a,b,fence)==(r['method']=='reserved'))
            require(r['t']=='' and int(r['by150'])==0 and ident not in paths)
            missing[(h,r['method'])]+=1
            continue
        route=np.array(paths.pop(ident))
        require(route.dtype.kind=='i' and (route[0]==a).all() and (route[-1]==b).all())
        require((route>=0).all() and (route<np.array(free.shape)).all())
        require(len(route)==int(r['steps'])+1 and safe[i][tuple(route.T)].all())
        y,x=route.T
        require(not (((y>=low)&(y<=high)&(x>=left)&(x<=right))).any())
        inside=np.all((route>=np.minimum(a,b)-64)&(route<=np.maximum(a,b)+64))
        require(inside==(r['method']=='patch'))
        if not inside:
            require(r['method']=='extended' and not connected(safe[i],a,b,fence,64))
        t=samples[i]
        for start in reversed(indexes):
            k=start*16
            segment=route if tuple(t[k])==a else route[::-1]
            require(np.array_equal(segment[[0,-1]],t[[k,k+16]]))
            t=np.concatenate([t[:k],segment,t[k+17:]])
        require((t[0]==t[-1]).all() and np.array_equal(t[0],samples[i][0]))
        require(len(t)==len(samples[i])+2*(len(route)-17))
        require(safe[i][tuple(t.T)].all())
        y,x=t.T
        require(not (((y>=low)&(y<=high)&(x>=left)&(x<=right))).any())
        time=list(work)
        time[i]=(len(t)-1)/16+sum(cost[k] for k in active[i])
        turns=rotations[:]
        turns[i]=turn_count(t)
        require(max(time)==float(r['t']) and turns[i]==int(r['turns']))
        require(max(d+q*.25 for d,q in zip(time,turns))==float(r['t25']))
        require(int(r['by150'])==int(max(time)<=1.5*max(work)))
        verified[(h,r['method'])]+=1
    require(not paths)
    return [dict(layout=layout,span=h,patch=verified[h,'patch'],extended=verified[h,'extended'],
                 no_path=missing[h,'no_path'],reserved=missing[h,'reserved']) for h in [4,8,12]]

def run():
    verify()
    batches=defaultdict(list)
    cuts={(x['layout'],x['u'],x['v']) for x in rows(OUT/'route_cases.csv') if x['status']=='unreachable'}
    expected={key+(str(h),) for key in cuts for h in (4,8,12)}
    for r in rows(OUT/'detour_cases.csv'):
        expected.remove((r['layout'],r['u'],r['v'],r['span']))
        batches[r['layout']].append(r)
    require(not expected)
    report=[]
    for name,items in sorted(batches.items()):
        report.extend(audit(name,items))
        print(name,len(items),flush=True)
    write_csv(OUT/'bridge_checks.csv',report)
    totals=[]
    for row in rows(OUT/'detour_summary.csv'):
        if row['group']!='all': continue
        h=int(row['span'])
        s={field:sum(x[field] for x in report if x['span']==h) for field in ('patch','extended','reserved','no_path')}
        require(sum(s.values())==935 and all(int(row[k])==s[k] for k in s))
        totals.append(dict(span=h,**s))
    print(totals)
    json_out(OUT/'bridge_checks.json',totals)
if __name__=='__main__':run()
