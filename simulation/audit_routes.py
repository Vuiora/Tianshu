"""Independent route validation from serialized walks. Does not import planner.py."""
import gzip,json,math
from itertools import combinations
from collections import defaultdict,Counter
import numpy as np
from common import REF,OUT,rows,json_in,write_csv,require,json_out,verify,STUDY


def raster_audit(g):
    import cv2
    import hashlib
    image=(STUDY/'data'/(g['layout']+'_furnitures.png')).read_bytes()
    require(hashlib.sha256(image).hexdigest()==g['source_sha256'])
    arr=cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_GRAYSCALE)
    occ=np.pad((arr>=250).astype(np.uint8),1)
    dist=cv2.distanceTransform(occ,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
    xy={int(v):tuple(f['rc']) for v,f in g['facts'].items()}
    require(len(set(xy.values()))==len(xy))
    vertices={v:float(dist[y,x]) for v,(y,x) in xy.items()}
    require(min(vertices.values())>=9)
    edges={}
    for v,r in g['facts'].items():
        a=int(v)
        y,x=xy[a]
        for i,b in enumerate(r['nesw']):
            if b<0:
                continue
            z,w=xy[b]
            require((z-y,w-x)==((-16,0),(0,16),(16,0),(0,-16))[i])
            require(g['facts'][str(b)]['nesw'][(i+2)%4]==a)
            d=float(dist[min(y,z):max(y,z)+1,min(x,w):max(x,w)+1].min())
            require(d>=9 and abs(d-r['min_distance_px'][i])<.0001)
            edges[(a,b)]=d
    return xy,vertices,edges


def timeline(path,xy,vertex,edge,dwell):
    seen=set()
    track=[]
    changes=0
    prev=None
    clearance=math.inf
    for i,w in enumerate(path):
        if i:
            u=path[i-1]
            clearance=min(clearance,edge[u,w])
            direction=(xy[w][0]-xy[u][0],xy[w][1]-xy[u][1])
            if prev is not None:
                changes+=int(prev!=direction)+int(prev==(-direction[0],-direction[1]))
            prev=direction
        else:
            clearance=vertex[w]
        track.append(xy[w])
        if w not in seen:
            track.extend([xy[w]]*dwell[w])
            seen.add(w)
    return np.asarray(track,dtype=float),seen,changes,(clearance-.5-math.sqrt(.5))*.05


def spacing(a,b):
    # Ended patrols remain at their start/return position. Minimise squared relative distance on [0,1].
    m=max(len(a),len(b))
    ids=np.arange(m)
    r=a[np.minimum(ids,len(a)-1)]-b[np.minimum(ids,len(b)-1)]
    delta=r[1:]-r[:-1]
    numer=np.einsum('ij,ij->i',delta,r[:-1])
    denom=np.einsum('ij,ij->i',delta,delta)
    position=r[:-1]+np.clip(-numer/np.maximum(denom,1.),0.,1.)[:,None]*delta
    return float(np.sqrt(np.min(np.einsum('ij,ij->i',position,position))))*.05


def audit(layout,tab):
    obj=json_in(REF/'tracks'/(layout+'.json'))
    with gzip.open(OUT/'routes'/(layout+'.json.gz'),'rt',encoding='utf-8') as f:
        replay=json.load(f)
    walks=replay['paths']
    xy,vertex,edges=raster_audit(obj)
    start=tuple(p[0] for p in obj['repeat']['weighted']['routes'])
    dwell={int(x):1+2*(sum(y>=0 for y in m['nesw'])!=4) for x,m in obj['facts'].items()}
    neighbours=defaultdict(list)
    for x,y in edges:
        neighbours[x].append(y)
    require(set(tab)==set(replay['cases']))
    cache={}
    stats=[]
    def walk_info(index):
        if index not in cache:
            path=walks[index]
            timeline_arr,who,rotation,wall=timeline(path,xy,vertex,edges,dwell)
            cache[index]=(timeline_arr,who,rotation,wall,set(zip(path,path[1:])))
        return cache[index]
    for label,trial in tab.items():
        a,b=map(int,label.split(':'))
        doc=replay['cases'][label]
        if doc['missing']:
            seen=set(start)
            order=list(start)
            for x in order:
                for y in neighbours[x]:
                    if (x,y) not in ((a,b),(b,a)) and y not in seen:
                        order.append(y)
                        seen.add(y)
            require(list(sorted(xy.keys()-seen))==doc['missing'])
            require(len(doc['missing'])==int(trial['missing']) and trial['status']=='unreachable')
            require(all(trial[k]=='' and k not in doc for k in ('old','short','revised')))
            continue
        for method in ('old','short','revised'):
            used=set()
            tracks=[];times=[];rotation=[]
            wall=math.inf
            ix=doc[method]
            require(len(ix)==3)
            for i,j in enumerate(ix):
                path=walks[j]
                require(path[0]==path[-1]==start[i])
                t,visited,rot,distance,pairs=walk_info(j)
                require(used.isdisjoint(visited) and (a,b) not in pairs and (b,a) not in pairs)
                used.update(visited)
                tracks.append(t)
                times.append(len(t)-1)
                rotation.append(rot)
                wall=min(wall,distance)
            require(used==set(xy))
            require(max(times)==int(trial[method]) and rotation==list(map(int,trial[method+'_turn_list'].split(':'))))
            require(times==list(map(int,trial[method+'_per_aircraft'].split(':'))))
            require([len(set(walks[j])) for j in ix]==list(map(int,trial[method+'_counts'].split(':'))))
            require(sum(len(walks[j])-1 for j in ix)==int(trial[method+'_move']))
            require(wall>=.38)
            if method=='revised':
                separation=min(spacing(x,y) for x,y in combinations(tracks,2))
                require(separation>=.76)
                stats.append(dict(layout=layout,edge=label,wall=wall,spacing=separation,inspections=len(used),
                                  end=max(times),travel=sum(len(walks[j])-1 for j in ix)))
    return stats


def run():
    verify()
    idx=defaultdict(dict)
    for name in ['route_normal','route_cases']:
        for r in rows(OUT/(name+'.csv')):
            k=r['u']+':'+r['v']
            require(k not in idx[r['layout']])
            idx[r['layout']][k]=r
    total=[]
    for layout,tab in sorted(idx.items()):
        z=audit(layout,tab)
        total.extend(z)
        print(layout,len(z),flush=True)
    require(len(total)==6947+20)
    write_csv(OUT/'route_checks.csv',total)
    stats=dict(layouts=len(idx),nominal=sum(r['edge']=='-1:-1' for r in total),feasible=len(total)-20,
               rejected=sum(len(x) for x in idx.values())-len(total),min_separation=min(r['spacing'] for r in total),
               min_clearance=min(r['wall'] for r in total),total_revised_edges=sum(r['travel'] for r in total),
               covered_per_replay_sum=sum(r['inspections'] for r in total))
    print('Verified routes',stats)
    json_out(OUT/'route_checks.json',stats)
if __name__=='__main__':
    run()
