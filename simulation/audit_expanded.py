"""Independent audit from compressed turning points and the original images."""
import cv2, numpy as np, gzip,json,math
from collections import defaultdict
from itertools import combinations
from statistics import mean,median
from common import OUT,REF,STUDY,rows,verify,require,write_csv,json_out,digest,json_in
from guard_code import protect

def reconstruct(poly):
    y,x=poly[0]
    points=[(y,x)]
    for v,w in poly[1:]:
        require((y==v) != (x==w))
        while (y,x)!=(v,w):
            y+=int(v>y)-int(v<y)
            x+=int(w>x)-int(w<x)
            points.append((y,x))
    require(points[-1]==points[0])
    return np.array(points)
def run():
    verify()
    cv2.setNumThreads(1)
    items=defaultdict(dict)
    for r in rows(OUT/'expanded_maps.csv'):
        items[r['layout']][r['mode']]=r
    audits=[];miss=[]
    for name,sub in sorted(items.items()):
        with gzip.open(OUT/'expanded'/(name+'.json.gz'),'rt') as f:
            a=json.load(f)
        g=json_in(REF/'tracks'/(name+'.json'))
        img=STUDY/'data'/(name+'_furnitures.png')
        require(a['source']==g['source_sha256']==digest(img))
        b=cv2.imdecode(np.frombuffer(img.read_bytes(),np.uint8),0)
        # Independent binary mask by erosion, not the planner's EDT.
        ys,xs=np.mgrid[-9:10,-9:10]
        m=cv2.erode((b>=250).astype('uint8'),(xs**2+ys**2<81).astype('uint8'),
                    borderType=cv2.BORDER_CONSTANT,borderValue=0)
        dd=cv2.distanceTransform(np.pad((b>=250).astype('uint8'),1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
        raw=np.argwhere(m[8::16,8::16])*16+8
        catalog=set(map(tuple,raw.tolist()))
        orig={tuple(x['rc']) for x in g['facts'].values()}
        roots=[tuple(g['facts'][str(r[0])]['rc']) for r in g['repeat']['weighted']['routes']]
        def rate(u):
            y,x=u
            for v,w in ((y-16,x),(y+16,x),(y,x-16),(y,x+16)):
                if (v,w) not in catalog or not np.all(m[min(y,v):max(y,v)+1,min(x,w):max(x,w)+1]):return 3
            return 1
        cost={x:rate(x) for x in catalog}
        _,lab=cv2.connectedComponents(m,connectivity=4)
        require(len({lab[x] for x in roots})==1)
        same={x for x in catalog if lab[x]==lab[roots[0]]}
        require(len(same)==int(sub['base']['full_access']))
        require(sub.keys()==a['flights'].keys() and len(sub)==5)
        flights={}
        for mode,s in sub.items():
            paths=list(map(reconstruct,a['flights'][mode]))
            data=set();cnt=[];times=[];masks=[];rot=[];wall=math.inf
            for j,t in enumerate(paths):
                require(tuple(t[0])==roots[j])
                require((t>=0).all() and (t<m.shape).all() and m[tuple(t.T)].all())
                wall=min(wall,(float(dd[tuple(t.T)].min())-.5-math.sqrt(.5))*.05)
                plane=np.ones_like(m)
                plane[tuple(t.T)]=0
                checked={z for z in catalog if not plane[z]}
                require(not data.intersection(checked))
                data.update(checked);cnt.append(len(checked))
                times.append((len(t)-1)/16+sum(cost[z] for z in checked))
                # Count a 180-degree reversal twice, a right angle once.
                dirs=np.diff(t,axis=0)
                rot.append(int((dirs[:-1]!=dirs[1:]).any(axis=1).sum()+(dirs[:-1]==-dirs[1:]).all(axis=1).sum()))
                masks.append(plane)
            apart=math.inf
            for j,plane in enumerate(masks):
                dist=cv2.distanceTransform(plane,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
                for i in range(j):
                    apart=min(apart,float(dist[tuple(paths[i].T)].min())*.05)
            require(apart>=.8 and wall>=.38)
            require(orig<=data<=same and sum(cnt)==len(data)==int(s['covered']))
            require(':'.join(map(str,cnt))==s['counts'] and len(catalog)==int(s['targets']))
            require(max(times)==float(s['makespan']) and sum(times)==float(s['total_work']))
            require(max(t+.25*r for t,r in zip(times,rot))==float(s['with_turns']))
            if mode!='expanded':require(max(times)<=int(s['nominal'])*(1.5 if mode in ('bounded','bounded25') else 1))
            if mode=='bounded25':require(float(s['with_turns'])<=1.5*int(s['nominal']))
            flights[mode]=data
            audited=protect(tuple(cnt))
            audits.append(dict(layout=name,mode=mode,count=len(data),time=max(times),minimum_spacing=apart,
                          wall=wall,raw_slots=int(s['raw_min_slots']),fixed_encoder_fit=int(audited is not None),
                          turn25_within_150=int(float(s['with_turns'])<=1.5*int(s['nominal']))))
        for y,x in sorted(catalog-flights['same_budget']):
            miss.append(dict(layout=name,row_px=y,col_px=x,bounded=int((y,x) in flights['bounded']),
                  expanded=int((y,x) in flights['expanded']),same_component=int((y,x) in same)))
    require(len(audits)==100)
    write_csv(OUT/'expanded_audit.csv',audits)
    write_csv(OUT/'remaining_targets.csv',miss)
    totals=[]
    for m in ('base','same_budget','bounded','bounded25','expanded'):
        p=[x for x in audits if x['mode']==m]
        rec=dict(mode=m,targets=sum(x['count'] for x in p),n=len(p),min_gap=min(x['minimum_spacing'] for x in p),
                 min_clearance=min(x['wall'] for x in p),raw_fits=sum(x['raw_slots']<=4 for x in p),
                 protected_fits=sum(x['fixed_encoder_fit'] for x in p),
                 turns_in_budget=sum(x['turn25_within_150'] for x in p))
        totals.append(rec)
    print(totals)
    json_out(OUT/'coverage_audit.json',totals)
if __name__=='__main__':run()
