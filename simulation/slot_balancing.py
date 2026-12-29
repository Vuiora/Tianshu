"""Repartition patrols to fit the same four-slot radio window. Simulation only.

A layer active g times sends g MDS blocks of equal size, one symbol from each in
turn. Thus each block sees every g-th state of the stationary erasure chain.
Padding counts against capacity. There are three competing streams.
"""
import math,gzip,json
from collections import Counter
from functools import lru_cache
from itertools import product
from statistics import mean,median
import numpy as np
from common import OUT,REF,rows,require,verify,json_in,json_out,write_csv,split,stable_seed
from adaptive_link import tail_table
from communication_coded import Q,CAP,selftest
from planner import Planner,tree_data,edge
from service import COUNT,least_rate
from uplink import run_field,MIN_SERVICE
from layer_selector import select
LIMIT=116            # floor(128/1.1). g opportunities of 116 packets each.
MARKOV=.80
TARGET=.99
@lru_cache(None)
def law(mode,g):
    require(mode in ('iid','burst') and 1<=g<=4)
    rho=0 if mode=='iid' else (MARKOV-Q)/(1-Q)
    return tail_table(Q,Q+(1-Q)*rho**g)
@lru_cache(None)
def format_one(mode,g,d):
    k=(d+g-1)//g
    if not 1<=k<=LIMIT:return None
    table=law(mode,g)
    for r in range(LIMIT-k+1):
        loss=g*float(table[k+r,r])
        if 3*loss<=1-TARGET:
            return (g,k,r,loss)
    return None
@lru_cache(None)
def ceilings(mode):
    return {g:max(d for d in range(1,g*LIMIT+1) if format_one(mode,g,d)) for g in range(1,5)}
@lru_cache(None)
def codes(mode,d):
    caps=ceilings(mode)
    choices=[]
    for activations in COUNT:
        if any(n>caps[g] for n,g in zip(d,activations)):continue
        parts=tuple(format_one(mode,g,n) for n,g in zip(d,activations))
        require(all(parts))
        packets=tuple(g*(k+r) for g,k,r,_ in parts)
        bound=1-math.fsum(f for g,k,r,f in parts)
        require(bound>=TARGET and all(g*k>=n and g*k-n<g for (g,k,r,_),n in zip(parts,d)))
        choices.append((sum(packets),-bound,activations,parts,packets))
    if not choices:return None
    total,neg,active,parts,packets=min(choices)
    # Each missing layer defines the pair transmitted in that slot.
    plan=tuple(tuple(x for x in 'ABC' if x!=skip) for skip,n in zip('ABC',active) for _ in range(4-n))
    require(not run_field(packets,CAP).audit(plan,MIN_SERVICE))
    return dict(parts=parts,stream=packets,bound=-neg,plan='/'.join(''.join(s) for s in plan),
                capacity=least_rate(packets)[0],total=total)

def sizes(zones):
    return tuple(map(len,zones))

def adjacent_branches(p,zones,adj,i,receivers):
    """Enumerate possible single subtree transfers preserving roots and both zones."""
    seen=set()
    area=zones[i]
    root=p.starts[i]
    outside={u:j for j in receivers for u in zones[j]}
    for rev,dfs in product((False,True),repeat=2):
        seq,kids=tree_data(adj,root,area,reverse=rev,depth_first=dfs)
        size={};touch={}
        for x in reversed(seq):
            mask=0
            for y in adj[x]:
                if y in outside:mask|=1<<outside[y]
            total=1
            for k in kids[x]:
                total+=size[k];mask|=touch[k]
            size[x]=total;touch[x]=mask
            if x==root or not mask:continue
            for j in receivers:
                if mask&(1<<j):
                    if (x,j,total) in seen:continue
                    seen.add((x,j,total))
                    yield j,total,x,kids

def penalty(d,bounds):
    excess=[max(0,n-b) for n,b in zip(d,bounds)]
    return sum(excess),max(excess),sum((n-b)**2 for n,b in zip(d,bounds))

def adapt(p,zones,adj,bounds,variant):
    # Multiple root orders avoid tying one partition to an arbitrary tree.
    for iteration in range(15):
        d=sizes(zones)
        key=penalty(d,bounds)
        if key[0]==0:return zones
        best=None
        for i in range(3):
            if d[i]<=bounds[i]:continue
            receivers=[j for j in range(3) if j!=i and d[j]<bounds[j]]
            for j,count,x,kids in adjacent_branches(p,zones,adj,i,receivers):
                dn=list(d);dn[i]-=count;dn[j]+=count
                cost=penalty(dn,bounds)
                if cost>=key:continue
                tie=(x*2654435761+variant*132409+iteration*277)%2147483629
                if variant==0: order=(cost,count,i,j,x)
                elif variant==1: order=(cost[0],-count,cost[1],-x,i,j)
                elif variant==2: order=(cost[0],cost[1],abs(count-(d[i]-bounds[i])//2),tie,i,j)
                elif variant==3: order=(cost[0],cost[1],tie,count,i,j)
                else: order=(cost[0],cost[1],abs(count-max(1,bounds[j]-d[j])),x,i,j)
                if best is None or order<best[0]:best=(order,i,j,x,kids)
        if best is None:return None
        _,i,j,x,kids=best
        moved=[x]
        for v in moved:moved.extend(kids[v])
        upd=list(zones)
        upd[i]=zones[i].difference(moved)
        upd[j]=zones[j].union(moved)
        zones=tuple(upd)
    return zones if penalty(sizes(zones),bounds)[0]==0 else None

def propose(p,mode,initial=None,link=None):
    base=initial or p.zones
    ceilings_by_count=ceilings(mode)
    adj=p.blocked(link)
    bounds_list=[tuple(ceilings_by_count[n] for n in c) for c in COUNT]
    if sum(sizes(base))>max(map(sum,bounds_list)):return
    if codes(mode,sizes(base)):yield base;return
    found=set()
    for cap in sorted(bounds_list,key=lambda q:penalty(sizes(base),q)):
        if sum(cap)<len(p.target):continue
        for i in range(5):
            zones=adapt(p,base,adj,cap,i)
            if zones and zones not in found:
                require(codes(mode,sizes(zones)) is not None)
                found.add(zones)
                yield zones
        if len(found)>=8:break

def templates(p,mode):
    ready=[]
    for zones in propose(p,mode):
        plan=p.compress(zones,None,'quota')
        p.validate(plan)
        if 2*max(plan.times)<=3*max(p.baseplan.times):
            ready.append((plan.rank(),zones,plan))
    return sorted(ready,key=lambda q:q[0])

def best_replacement(p,bank,link):
    best=None
    for _,zones,base in bank:
        if not any(link in (edge(a,b) for a,b in zip(walk,walk[1:])) for walk in base.routes):
            chosen=base
        else:
            try:chosen=p.compress(zones,link,'quota')
            except ValueError as exc:
                if str(exc)!='zone is disconnected':raise
                continue
        if max(chosen.times)*2<=3*max(p.baseplan.times) and (best is None or chosen.rank()<best.rank()):
            best=chosen
    if best:p.validate(best,link)
    return best

def pooled(p,bank,mode):
    """A partition valid for a tighter design can also serve as a candidate
    for a looser one. All three airframes retain their original starting points.
    """
    if mode not in bank:
        for tag in ('burst','iid'):
            bank[tag]=templates(p,tag)
        candidates={z:(r,z,plan) for s in ('burst','iid') for r,z,plan in bank[s]}
        for tag in ('burst','iid'):
            bank[tag]=sorted((t for z,t in candidates.items() if codes(tag,sizes(z))),key=lambda x:x[0])
    return bank[mode]

def search_with_closure(p,mode,link,paths):
    # A fixed no-fault partition can itself disconnect on an interior cut.
    # Seed the quota transfer from the new connected zones, not the broken tree.
    if len(p.target)>sum(max(ceilings(mode).values()) for _ in range(3)):return None
    adj=p.blocked(link)
    seen=set()
    possible=[]
    for group in paths:
        z=tuple(frozenset(w) for w in group)
        if z in seen:continue
        seen.add(z)
        for zones in propose(p,mode,z,link):
            option=p.compress(zones,link,'live_quota')
            if 2*max(option.times)<=3*max(p.baseplan.times):
                possible.append(option)
    if not possible:return None
    best=min(possible,key=lambda o:o.rank())
    p.validate(best,link)
    return best
