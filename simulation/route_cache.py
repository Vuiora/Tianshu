
"""Offline precomputation, checked at snapshot load and at each single-edge request."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import gzip, hashlib, json, random, sys, time
from statistics import median
from common import REF,OUT,ROOT,STUDY,PROTOCOL,rows,json_in,write_csv,json_out,verify,require,digest,percentile,SEED
from planner import Planner,edge

VERSION="patrol-cache-1"
PARAMS={"step_px":16,"pixel_m":.05,"clearance_m":.38,"spacing_m":.76,
        "fleet":3,"rounds":6,"orders":2,"turn_cost":0}
def implementation():
    files=(ROOT/'planner.py',ROOT/'replay_routes.py',PROTOCOL/'transfer.py',
           PROTOCOL/'recovery.py',PROTOCOL/'obstruction.py')
    return hashlib.sha256(''.join(digest(p) for p in files).encode()).hexdigest()

def inspected_snapshot(layout,algorithm):
    path=REF/'tracks'/(layout+'.json')
    g=json_in(path)
    source=digest(STUDY/'data'/(layout+'_furnitures.png'))
    require(g['layout']==layout and g['source_sha256']==source,'source mismatch')
    meta=dict(version=VERSION,layout=layout,source_sha256=source,facts_sha256=digest(path),
              implementation=algorithm,parameters=dict(PARAMS),
              starts=[t[0] for t in g['repeat']['weighted']['routes']])
    return g,meta

def routefile(layout):
    return OUT/'routes'/(layout+'.json.gz')

def build():
    verify()
    algorithm=implementation()
    manifests={}
    validated=json_in(OUT/'route_checks.json')
    require((validated['feasible'],validated['rejected'])==(6947,935))
    for f in sorted((REF/'tracks').glob('*.json')):
        _,meta=inspected_snapshot(f.stem,algorithm)
        manifests[f.stem]=dict(snapshot=meta,route_sha256=digest(routefile(f.stem)))
    json_out(OUT/'cache_manifest.json',manifests)
    return manifests

def freeze(meta):
    return hashlib.sha256(json.dumps(meta,separators=(',',':'),sort_keys=True).encode()).hexdigest()

class MapCache:
    """Caller must refresh the snapshot identifier whenever any input changes.
    A trusted local manifest protects against accidental edits, not a malicious publisher.
    This index contains only the original 80 cm graph, not the fine-grid extension.
    """
    def __init__(self,layout,manifest,compressed=None):
        graph,meta=inspected_snapshot(layout,implementation())
        require(meta==manifest['snapshot'],'stale input or changed algorithm')
        self.snapshot=freeze(meta)
        self.planner=Planner(graph)
        raw=routefile(layout).read_bytes() if compressed is None else compressed
        require(hashlib.sha256(raw).hexdigest()==manifest['route_sha256'],'cache hash mismatch')
        z=json.loads(gzip.decompress(raw))
        self.paths=tuple(tuple(p) for p in z['paths'])
        self.cases={tuple(map(int,k.split(':'))):v for k,v in z['cases'].items()}
        self.valid={edge(a,b) for trajectory in self.planner.base for a,b in zip(trajectory,trajectory[1:])}
        require(self.valid|{(-1,-1)}==self.cases.keys(),'incomplete cache')
        self.packed_bytes=len(raw)

    def resolve(self,snapshot,closures,policy='revised'):
        require(self.snapshot==snapshot,'stale snapshot')
        require(policy in ('revised','short','old'),'unsupported policy')
        # No-match, unsupported and unreachable are distinct states.
        if type(closures) not in (list,tuple) or len(closures)>1:
            raise ValueError('one original closure or none required')
        link=None
        if closures:
            e=closures[0]
            require(type(e) in (tuple,list) and len(e)==2 and all(type(x) is int for x in e),'edge format')
            link=edge(*e)
            if link not in self.valid:raise KeyError(link)
        packet=self.cases[link or (-1,-1)]
        if packet['missing']:
            require(not any(k in packet for k in ('old','short','revised')),'conflicting record')
            return None
        ids=packet[policy]
        require(len(ids)==3 and all(type(i) is int and 0<=i<len(self.paths) for i in ids),'invalid route reference')
        routes=tuple(self.paths[i] for i in ids)
        plan=self.planner.measure(policy,routes)
        self.planner.validate(plan,link)
        return plan

def size(obj,seen=None):
    if seen is None: seen=set()
    if id(obj) in seen:return 0
    seen.add(id(obj))
    n=sys.getsizeof(obj)
    if isinstance(obj,dict):n+=sum(size(k,seen)+size(v,seen) for k,v in obj.items())
    elif isinstance(obj,(tuple,list,set,frozenset)):n+=sum(size(x,seen) for x in obj)
    return n

def test_errors(obj,name,meta,edge1):
    def reject(fn):
        try:fn()
        except (ValueError,KeyError):return 1
        raise AssertionError('unsafe acceptance')
    x=obj.snapshot
    counts={}
    for key,call in {
      'unknown':lambda:obj.resolve(x,[(-1,-1)]),
      'multiple':lambda:obj.resolve(x,[edge1,edge1]),
      'new_snapshot':lambda:obj.resolve(x+'0',[edge1]),
      'format':lambda:obj.resolve(x,[('a',True)]),
      'wrong_policy':lambda:obj.resolve(x,[edge1],'other'),
      'stale_version':lambda:MapCache(name,dict(meta,snapshot=dict(meta['snapshot'],version='obsolete'))),
      'changed_origins':lambda:MapCache(name,dict(meta,snapshot=dict(meta['snapshot'],starts=[10,11,12]))),
      'changed_threshold':lambda:MapCache(name,dict(meta,snapshot=dict(meta['snapshot'],parameters={}))),
      'damaged_archive':lambda:MapCache(name,meta,b'corrupt record'),
    }.items(): counts[key]=reject(call)
    orig=obj.cases[edge1]['revised']
    try:
        obj.cases[edge1]['revised']=[-1,-1,-1]
        counts['bad_index']=reject(lambda:obj.resolve(x,[edge1]))
        obj.cases[edge1]['revised']=[orig[0]]*3
        counts['bad_route']=reject(lambda:obj.resolve(x,[edge1]))
    finally:
        obj.cases[edge1]['revised']=orig
    return counts

def describe(key,times):
    return dict(scope=key,n=len(times),median_ms=median(times),p95_ms=percentile(times,.95),
                p99_ms=percentile(times,.99),max_ms=max(times))
def run():
    manifest=build()
    cases=defaultdict(list)
    for row in rows(OUT/'route_cases.csv'):
        cases[row['layout']].append(row)
    cold=[];timing=[];metrics=[];rng=random.Random(SEED)
    for i,(name,batch) in enumerate(sorted(cases.items())):
        tick=time.perf_counter_ns()
        obj=MapCache(name,manifest[name])
        snap=obj.snapshot
        cold.append((time.perf_counter_ns()-tick)/1e6)
        memory=size((obj.paths,obj.cases,obj.valid))
        rng.shuffle(batch)
        metrics.append(dict(layout=name,n=len(batch),compressed=obj.packed_bytes,python_index_bytes=memory))
        for rec in batch:
            a,b=int(rec['u']),int(rec['v'])
            start=time.perf_counter_ns()
            plan=obj.resolve(snap,[(b,a)])
            ms=(time.perf_counter_ns()-start)/1e6
            if rec['revised']:
                require(plan is not None and max(plan.times)==int(rec['revised']))
                require(':'.join(map(str,plan.times))==rec['revised_per_aircraft'])
            else: require(plan is None and rec['status']=='unreachable')
            timing.append((rec['status'],ms))
        if not i:
            normal=obj.resolve(snap,[])
            require(normal is not None)
            sample=next(k for k in sorted(obj.valid) if not obj.cases[k]['missing'])
            tests=test_errors(obj,name,manifest[name],sample)
    available=sum(x!='unreachable' for x,_ in timing)
    require(available==6947 and len(timing)==7882)
    brief=dict(checked=len(timing),returned=available,rejected_no_route=len(timing)-available,
               compressed_bytes=sum(v['compressed'] for v in metrics),
               max_index_bytes=max(v['python_index_bytes'] for v in metrics),
               negative_checks=tests)
    data=[describe('snapshot_load',cold),describe('all',[t for _,t in timing]),
          describe('feasible',[t for k,t in timing if k!='unreachable'])]
    data.extend(describe(k,[t for s,t in timing if s==k]) for k in ['cross','local','unreachable'])
    print(brief,data,flush=True)
    write_csv(OUT/'cache_timing.csv',data)
    write_csv(OUT/'cache_memory.csv',metrics)
    json_out(OUT/'cache_verification.json',brief)
if __name__=='__main__':run()
