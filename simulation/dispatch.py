"""Tianshu offline simulation API. Consumes only local map facts and a single closure.
No reference outcome, alarm history, hardware commands or live radio access.
"""
import argparse,json
from pathlib import Path
from common import REF,require,json_in
from planner import Planner,edge
from adaptive_link import designs
from slot_balancing import codes,pooled,best_replacement,search_with_closure
from guard_code import protect,LAWS
from communication_coded import CAP

def counts(p):
    return tuple(len(set(a)) for a in p.routes)

class Dispatcher:
    def __init__(self,graph):
        self.planner=Planner(graph)
        self.bank={}
        self.name=graph['layout']
        self.valid={edge(a,b) for path in self.planner.base for a,b in zip(path,path[1:])}

    def decide(self,closure=None,strict=False):
        link=None
        if closure is not None:
            require(isinstance(closure,(tuple,list)) and len(closure)==2 and
                    all(type(n)==int for n in closure),'expected one integer edge pair')
            link=edge(*closure)
            require(link in self.valid,'not a registered patrol edge')
        p=self.planner
        deadline=1.5*max(p.baseplan.times)
        state={'layout':self.name,'cut':link,'n':len(p.target),'starts':p.starts,
               'deadline':deadline,'strict':strict,'accepted':False}
        category,options,miss=p.reference(link)
        if miss:return dict(state,status='unreachable',missing=sorted(miss))
        old=min(options,key=lambda s:s.rank())
        short,new,_=p.improve(link,category,options)
        plans=[('revised',new),('short',short),('old',old)]
        timely=[(k,o) for k,o in plans if max(o.times)<=deadline]
        picked=None
        if len(p.target)*11<=8*CAP*10:
            feasible=[]
            for key,plan in timely:
                d=counts(plan)
                design=designs(d)
                if design['rate']<=CAP:
                    feasible.append((max(plan.times),design['packets'],key,plan))
            if feasible:
                _,_,label,picked=min(feasible,key=lambda z:z[:2])
            if not picked:
                for tag,candidate in sorted(timely,key=lambda z:max(z[1].times)):
                    if codes('burst',counts(candidate)):
                        label,picked=tag,candidate
                        break
            if not picked:
                label='quota'
                picked=best_replacement(p,pooled(p,self.bank,'burst'),link)
                if not picked:picked=search_with_closure(p,'burst',link,[o.routes for _,o in plans])
        if not picked:
            return dict(state,status='capacity' if timely else 'late',best_route=max(new.times))
        lower=p.validate(picked,link)
        d=counts(picked)
        scheme=protect(d)
        require(scheme and min(scheme['lower'][:2])>=.99 and max(picked.times)<=deadline)
        if strict and min(scheme['lower'])<.99:
            return dict(state,status='unsupported_stress',bounds=scheme['lower'],laws=LAWS)
        return dict(state,accepted=True,status='simulation_ready',policy=label,demand=d,
               work=picked.times,clearance_lower_m=lower,routes=picked.routes,radio=scheme,laws=LAWS)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--layout',default='office_i',choices=sorted(x.stem for x in (REF/'tracks').glob('*.json')))
    ap.add_argument('--cut',type=int,nargs=2,metavar=('U','V'),help='one original undirected patrol edge')
    ap.add_argument('--strict',action='store_true',help='require the 99 percent union bound for all four design laws')
    ap.add_argument('--output',type=Path,help='write plan JSON to a new file including node sequences')
    a=ap.parse_args()
    core=Dispatcher(json_in(REF/'tracks'/(a.layout+'.json')))
    result=core.decide(a.cut,a.strict)
    if a.output:
        with a.output.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    result.pop('routes',None)
    if 'missing' in result:result['missing']=len(result['missing'])
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
