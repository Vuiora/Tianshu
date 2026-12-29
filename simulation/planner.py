"""Three fixed-origin patrols. No case tables, outcome labels or device I/O are used here."""
from collections import deque
from functools import lru_cache
from math import sqrt
from typing import NamedTuple
import common  # register the original protocol imports
from obstruction import edge, path_search
from recovery import solve as old_forest
from transfer import repair as old_transfer


class Plan(NamedTuple):
    name: str
    routes: tuple
    times: tuple
    turns: tuple

    def rank(self):
        return (max(self.times), sum(self.times), sum(self.turns))


def closed_tree(start, children):
    path = [start]
    stack = [(start,iter(children[start]))]
    while stack:
        u,it = stack[-1]
        v = next(it, None)
        if v is None:
            stack.pop()
            if stack:
                path.append(stack[-1][0])
        else:
            path.append(v)
            stack.append((v,iter(children[v])))
    return tuple(path)


def bfs_path(adj, a, targets):
    """One nearest target reached via visited vertices. Obstructed links have been removed."""
    prev={a:None}
    q=deque([a])
    while q:
        x=q.popleft()
        for y in adj[x]:
            if y in prev:
                continue
            prev[y]=x
            if y in targets:
                result=[]
                while y!=a:
                    result.append(y)
                    y=prev[y]
                return result[::-1]
            q.append(y)
    raise ValueError('disconnected patrol zone')


def replace_edge(path, link, bypass):
    walk = [path[0]]
    for x,y in zip(path,path[1:]):
        if edge(x,y)==link:
            walk.extend(bypass[1:] if x==link[0] else bypass[::-1][1:])
        else:
            walk.append(y)
    return tuple(walk)


def tree_data(adj, root, allowed, reverse=False, depth_first=False):
    q=deque([root])
    children={x:[] for x in allowed}
    order=[]
    visited={root}
    while q:
        x=q.pop() if depth_first else q.popleft()
        order.append(x)
        for y in (reversed(adj[x]) if reverse else adj[x]):
            if y in allowed and y not in visited:
                visited.add(y)
                children[x].append(y)
                q.append(y)
    if visited!=allowed:
        raise ValueError('zone is disconnected')
    return order, children


def nearest_tour(adj, root, xy, priority):
    """Visit constrained neighbours first or maintain heading. Only move on certified edges."""
    remaining=set(adj)
    remaining.remove(root)
    path=[root]
    while remaining:
        x=path[-1]
        live=[y for y in adj[x] if y in remaining]
        if live:
            if len(live)==1:
                y=live[0]
            else:
                old=path[-2] if len(path)>1 else None
                a,b=xy[x]
                incoming=(a-xy[old][0],b-xy[old][1]) if old is not None else None
                def key(y):
                    free=sum(z in remaining for z in adj[y])
                    turn=int((xy[y][0]-a,xy[y][1]-b)!=incoming)
                    if priority==0:
                        return free,turn,y
                    if priority==1:
                        return turn,free,-y
                    return free,turn,-y
                y=min(live,key=key)
            path.append(y)
        else:
            path.extend(bfs_path(adj,x,remaining))
        remaining.remove(path[-1])
    if path[-1]!=root:
        path.extend(bfs_path(adj,path[-1],{root}))
    return tuple(path)


class Planner:
    """V1 reproduces the article. V2 keeps a feasible incumbent and searches for shorter tours."""
    def __init__(self,g,rounds=6,orders=2):
        self.g=g
        self.base=tuple(tuple(path) for path in g['repeat']['weighted']['routes'])
        self.starts=tuple(p[0] for p in self.base)
        self.zones=tuple(frozenset(p) for p in self.base)
        self.owner={v:i for i,p in enumerate(self.zones) for v in p}
        self.adj={int(v):tuple(y for y in f['nesw'] if y>=0) for v,f in g['facts'].items()}
        self.xy={int(v):tuple(f['rc']) for v,f in g['facts'].items()}
        self.bound={(int(x),y):f['min_distance_px'][i] for x,f in g['facts'].items()
                    for i,y in enumerate(f['nesw']) if y>=0}
        if len(set(self.xy.values()))!=len(self.xy) or len({(r%16,c%16) for r,c in self.xy.values()})!=1:
            raise ValueError('not a regular collision grid')
        for x,y in self.bound:
            d=[abs(a-b) for a,b in zip(self.xy[x],self.xy[y])]
            if sorted(d)!=[0,16] or (y,x) not in self.bound or self.bound[x,y]<9:
                raise ValueError('uncertified map edge')
        self.dwell={int(v):f['inspection_units'] for v,f in g['facts'].items()}
        self.mass={x:w+2 for x,w in self.dwell.items()}
        self.target=frozenset(self.adj)
        if set(self.owner)!=set(self.adj) or sum(map(len,self.zones))!=len(self.owner):
            raise ValueError('initial routes do not partition the graph')
        self.rounds=rounds
        self.orders=orders
        self.loop=lru_cache(maxsize=128)(self._loop)
        self.baseplan=self.measure('nominal', self.base)

    def validate(self,plan,link=None,px=.05,min_clear=.38,min_spacing=.76):
        """Spacing is certified for any timing by disjoint unit grid edges.
        On the regular NESW lattice, two vertex-disjoint unit segments have
        distance at least one lattice step. All turns take place on a vertex.
        A second independent audit evaluates actual synchronized interpolants.
        """
        if len(plan.routes)!=3 or 16*px < min_spacing:
            raise ValueError("fleet size or separation bound")
        seen=set()
        wall=float("inf")
        for index,path in enumerate(plan.routes):
            if not path or path[0]!=path[-1] or path[0]!=self.starts[index]:
                raise ValueError("origin or closure")
            if not seen.isdisjoint(path):
                raise ValueError("shared vertex")
            seen.update(path)
            if len(path)-1+sum(self.dwell[x] for x in set(path))!=plan.times[index]:
                raise ValueError("wrong inspection time")
            for x,y in zip(path,path[1:]):
                if (x,y) not in self.bound or edge(x,y)==link:
                    raise ValueError("unknown or forbidden edge")
                wall=min(wall,self.bound[x,y])
        if seen!=self.target:
            raise ValueError("missing targets")
        bound=(wall-.5-sqrt(.5))*px
        if bound<min_clear:
            raise ValueError("obstacle clearance")
        return bound

    def steps(self,p):
        last=None
        turns=0
        pos=self.xy
        for x,y in zip(p,p[1:]):
            dr=pos[y][0]-pos[x][0]
            dc=pos[y][1]-pos[x][1]
            if last is not None and last!=(dr,dc):
                turns+=2 if last==(-dr,-dc) else 1
            last=(dr,dc)
        return turns

    def measure(self,name,paths):
        routes=tuple(tuple(p) for p in paths)
        times=tuple(len(p)-1+sum(self.dwell[x] for x in set(p)) for p in routes)
        return Plan(name,routes,times,tuple(self.steps(p) for p in routes))

    def blocked(self,link):
        if link is None:
            return self.adj
        a,b=link
        if b not in self.adj[a] or a not in self.adj[b]:
            raise ValueError("unknown edge")
        changed=self.adj.copy()
        changed[a]=tuple(t for t in changed[a] if t!=b)
        changed[b]=tuple(t for t in changed[b] if t!=a)
        return changed

    def reference(self,link):
        """Generate both original solutions directly from facts and the observed lost edge."""
        if link is None:
            return 'nominal',[self.baseplan],set()
        a,b=link
        broken=self.owner[a]
        if self.owner[b]!=broken:
            raise ValueError("The closure must occur on an original patrol edge")
        d=path_search(self.adj,[a],link,self.zones[broken],b)
        if d:
            routes=list(self.base)
            routes[broken]=replace_edge(routes[broken],link,d)
            return 'local',[self.measure('local',routes)],set()
        unseen=self.target-path_search(self.adj,self.starts,link,self.target)
        if unseen:
            return 'unreachable',[],unseen
        # Original module signatures take this dispatch category; derived only from live connectivity.
        event=dict(u=a,v=b,zone='ABC'[broken],status='reassign_bound')
        tr=old_transfer(self.g,event)
        _,plans=old_forest(self.g,[event])
        a1=self.measure("transfer",tr['routes'])
        a2=self.measure("bfs",plans[f'{a}-{b}'])
        return 'cross',[a1,a2],set()

    def _loop(self,root,zone,link):
        adj={x:tuple(y for y in self.adj[x] if y in zone and
                     (not link or (x,y)!=link and (y,x)!=link)) for x in zone}
        _,children=tree_data(adj,root,zone)
        rebuilt=closed_tree(root,children)
        tours=[rebuilt]+[nearest_tour(adj,root,self.xy,i) for i in range(self.orders)]
        # Turns are only a tie breaker in the main comparison.
        best=min(tours,key=lambda p:(len(p),self.steps(p)))
        return best

    def compress(self,zones,link,name,seed=None):
        routes=[]
        for j,(root,zone) in enumerate(zip(self.starts,zones)):
            blocked=link if link and link[0] in zone and link[1] in zone else None
            p=self.loop(root,zone,blocked)
            if seed is not None:
                previous=seed.routes[j]
                if (len(previous),seed.turns[j])<(len(p),self.steps(p)):
                    p=previous
            routes.append(p)
        return self.measure(name,routes)

    def shift_step(self,zones,adj):
        """Move a connected branch of a heavy zone via one permitted boundary edge.
        Tree parents are never removed from the donor's rooted remainder.
        """
        weights=[sum(self.mass[x] for x in area) for area in zones]
        key=lambda v:(max(v),sum(z*z for z in v))
        before=key(weights)
        winner=None
        owner={v:j for j,area in enumerate(zones) for v in area}
        for i,area in enumerate(zones):
            if len(area)<=1 or weights[i]<=min(weights)+3:
                continue
            root=self.starts[i]
            for k,flags in enumerate(((False,False),(True,False),(False,True),(True,True))):
                rev,deep=flags
                order,kids=tree_data(adj,root,area,reverse=rev,depth_first=deep)
                mass={}
                touch={}
                for x in reversed(order):
                    mask=0
                    for y in adj[x]:
                        if owner[y]!=i:
                            mask|=1<<owner[y]
                    subtotal=self.mass[x]
                    for y in kids[x]:
                        subtotal+=mass[y]
                        mask|=touch[y]
                    mass[x]=subtotal
                    touch[x]=mask
                    if x==root or not mask:
                        continue
                    for j in range(3):
                        if mask & (1<<j) and weights[i]>weights[j]+subtotal:
                            after=weights[:]
                            after[i]-=subtotal
                            after[j]+=subtotal
                            value=key(after)
                            orderkey=(value,subtotal,i,j,k,x)
                            if value<before and (winner is None or orderkey<winner[0]):
                                winner=(orderkey,kids)
        if winner is None:
            return None
        (_,_,i,j,_,x),kids=winner
        branch=[x]
        for y in branch:
            branch.extend(kids[y])
        updated=list(zones)
        updated[i]=updated[i].difference(branch)
        updated[j]=updated[j].union(branch)
        return tuple(updated)

    def improve(self,link,category,options,rounds=None):
        """Never adopt an alternative with larger modelled makespan."""
        if not options:
            return None,None,0
        k=self.rounds if rounds is None else rounds
        v1=min(options,key=lambda p:p.rank())
        v2=v1
        mid=v1
        shifts=0
        adj=self.blocked(link)
        tried=set()
        for option in options:
            zones=tuple(frozenset(p) for p in option.routes)
            p=self.compress(zones,link,"loop_"+option.name,option)
            if p.rank()<mid.rank():
                mid=p
            if p.rank()<v2.rank():
                v2=p
            if category!='cross':
                continue
            for iteration in range(k):
                if zones in tried:
                    break
                tried.add(zones)
                zones=self.shift_step(zones,adj)
                if zones is None:
                    break
                candidate=self.compress(zones,link,"balance_"+option.name)
                if candidate.rank()<v2.rank():
                    v2=candidate
                    shifts=iteration+1
        if not v2.name.startswith("balance_"):
            shifts=0
        self.validate(v2,link)
        return mid,v2,shifts
