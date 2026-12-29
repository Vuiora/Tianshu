"""Batch upload experiment; normalized slots and erasure stress. No hardware interface."""
from pathlib import Path
import sys, csv, json, math, itertools, statistics
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from layer_selector import Field,Layer,select
OUT=Path(__file__).resolve().parent/'report'
MIN_SERVICE=Fraction(11,10)
def run_field(weights,rate,limit=3,missing=False):
    streams=tuple(Layer(s,int(d),int(rate),(1,),limit,4,4,True) for s,d in zip("ABC",weights))
    cross={(x,y):(2,4) for x,y in itertools.permutations("ABC",2) if not(missing and (x,y)==('A','C'))}
    return Field(streams,4,(3,),2,cross)
def least_rate(weights,limit=3,missing=False,margin=MIN_SERVICE):
    # Independent enumeration of sets of per-stream service counts, including idle slots.
    legal=[s for k in range(4) for s in itertools.combinations("ABC",k)
           if 2*(len(s)-1)<=limit and not(missing and 'A' in s and 'C' in s)]
    counts=set(tuple(sum(i in slot for slot in plan) for i in "ABC") for plan in itertools.combinations_with_replacement(legal,4))
    v=min(max(math.ceil(margin*d/n) for d,n in zip(weights,a)) for a in counts if min(a)>0)
    field=run_field(weights,v,limit,missing)
    plan=select(field,margin)
    assert plan is not None and not field.audit(plan,margin)
    if v>1:assert select(run_field(weights,v-1,limit,missing),margin) is None
    return v,'/'.join(''.join(s) if s else '-' for s in plan)
def probability(n,p,r,blackout=0.0):
    """Conditional model. r includes initial transmission. Outcome demands every source record."""
    return (1-blackout)*math.exp(n*math.log1p(-p**r))
def save(rows,name):
    with (OUT/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    with (OUT/'geometry.csv').open() as f: geo=list(csv.DictReader(f))
    result=[];grid=[]
    for g in geo:
        # Joint station replay. Sources are exactly the vertices assigned in the registered sweep.
        weights=list(map(int,g['points_abc'].split(':')));n=sum(weights);assert n==int(g['nodes'])
        k=next(r for r in range(1,12) if probability(n,.05,r)>=.99)
        v,plan=least_rate(weights);pairs,_=least_rate(weights,limit=4)
        miss,_=least_rate(weights,missing=True)
        vk,secure=least_rate([k*d for d in weights])
        result.append(dict(layout=g['layout'],vertices=n,packets_abc=g['points_abc'],rate_pair_only=pairs,
                        rate_audited=v,plan=plan,rate_missing_AC=miss,attempts=k,rate_repeated=vk,plan_repeated=secure,
                        independent_probability=probability(n,.05,k),blackout_02_probability=probability(n,.05,k,.02),
                        rate_underestimate=int(pairs<v),at_128=int(v<=128)))
        for p in [.01,.05,.10,.20]:
            for r in range(1,9):
                prob=probability(n,p,r)
                # P(at least one missing) <= N*p^r holds even without independence across records.
                grid.append(dict(layout=g['layout'],vertices=n,erasure=p,attempts=r,complete=prob,
                                 lower_union=max(0,1-n*p**r),blackout02=.98*prob))
    save(result,'communication.csv');save(grid,'stress.csv')
    for r in result:print(r['layout'],r['rate_pair_only'],r['rate_audited'],r['rate_missing_AC'],r['attempts'],r['rate_repeated'])
    for key in ('rate_pair_only','rate_audited','rate_missing_AC','attempts','rate_repeated','independent_probability','blackout_02_probability','at_128','rate_underestimate'):
        a=[r[key] for r in result];print(key,min(a),statistics.median(a),max(a),sum(a))
    print('5% loss only',[(r,sum(row['complete']>=.99 for row in grid if row['erasure']==.05 and row['attempts']==r)) for r in range(1,7)])
if __name__=='__main__':main()
