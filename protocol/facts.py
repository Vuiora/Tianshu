"""Rebuild a provenance graph and re-evaluate alarm queries. For study data only."""
import csv, json, itertools, hashlib
from pathlib import Path
from statistics import median
from collections import Counter
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'report'
def read(path):
    with path.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def dump(fn,rec):
    with (OUT/fn).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rec[0]));w.writeheader();w.writerows(rec)
def aggregate(records,first,deadline,view):
    # True/False describe on-record evidence, never physical absence of a fire.
    visible=[r for r in records if int(r['time'])<=deadline]
    n=len({r['label'] for r in visible})
    by_place=len({r['loc'] for r in visible})>1
    by_type=len({r['type'] for r in visible})>1
    if view=='count':return [n>=2]*2
    if view=='place':return [by_place,None]
    if view=='mechanism':return [None,by_type]
    if view=='joint':return [by_place,by_type]
    raise ValueError(view)
def qualification(ev,expected,now):
    required={'task','revision','source','sample','valid_to','site','feature','state','frame','mechanism'}
    if not required<=set(ev) or any(ev[k] is None or ev[k]=='' for k in required):return 'missing'
    if any(ev[k]!=expected[k] for k in ('task','revision','site','feature')):return 'scope'
    if not (ev['sample']<=now<=ev['valid_to']):return 'expired_or_future'
    return 'valid'
def reconcile(evidence,expected,now):
    active={};rejected=[]
    for e in evidence:
        rule=qualification(e,expected,now)
        if rule!='valid':rejected.append(rule);continue
        ident=tuple(e[k] for k in ('task','revision','site','feature','mechanism','source','sample','frame'))
        if ident in active and active[ident]!=e:return 'conflict',rejected+['id_collision']
        active[ident]=e
    if not active:return 'unknown',rejected
    states=set(e['state'] for e in active.values())
    if len(states)>1:return 'conflict',rejected
    return states.pop(),rejected
def test():
    t=dict(task='T1',revision=1,site='D1',feature='passage')
    ev=dict(t,source='A',sample=1,valid_to=12,site='D1',feature='passage',state='pass',frame=12,mechanism='range')
    assert reconcile([ev,ev],t,11)[0]=='pass'
    assert reconcile([ev],t,13)[0]=='unknown'
    assert reconcile([ev],t,0)[0]=='unknown'
    assert reconcile([dict(ev,source=None)],t,11)[0]=='unknown'
    assert reconcile([dict(ev,revision=0)],t,11)[0]=='unknown'
    assert reconcile([ev,dict(ev,state='blocked',source='B')],t,11)[0]=='conflict'
    assert reconcile([ev,dict(ev,state='blocked')],t,11)[1]==['id_collision']
    assert reconcile([ev,dict(ev,state='blocked',valid_to=9)],t,11)[0]=='pass'
    assert reconcile([],t,11)[0]=='unknown'
    assert reconcile([dict(ev,site='D2')],t,11)[0]=='unknown'
    assert reconcile([dict(ev,feature='smoke')],t,11)[0]=='unknown'
    assert reconcile([ev,dict(ev,site='D2',state='blocked')],t,11)==('pass',['scope'])
def main():
    test();OUT.mkdir(exist_ok=True)
    dat=ROOT.parent/'evidence'
    rec=read(dat/'activation_long.csv')
    checks=read(dat/'trial_evidence_wait.csv')
    assert len(rec)==142 and len(checks)==8
    reports=[]; logs=[]; unique={}
    for row in checks:
        key=row['trial']
        g=sorted([r for r in rec if r['trial']==key],key=lambda r:(int(r['time']),r['label']))
        f=g[0];start=int(f['time']); assert start==int(row['first_location_s'])
        assert g[0]['loc']==g[1]['loc'] and g[0]['type']==g[1]['type']=='Ion'
        for r in g:
            ident=r['label']; assert ident not in unique
            unique[ident]={'entity':key+'-'+r['loc'],'state':'reported','name':'烟感激活记录','feature':{'mechanism':r['type'],'unit':'s','t':int(r['time'])},'evidence':{'file':'Activation_Times.csv','column':ident,'record':1},'rule':'retrospective_record_only'}
        for horizon in [5,10,20,30,60]:
            truth=[int(row[k])<=horizon for k in ('wait_second_location_s','wait_other_type_s')]
            for name in ('count','place','mechanism','joint'):
                result=aggregate(g,f,start+horizon,name)
                if name=='joint':assert truth==result
                for q,y,j in zip(('site','technology'),truth,result):
                    logs.append(dict(trial=key,window=horizon,view=name,query=q,reference=int(y),answer=int(j) if j is not None else '?',status='unknown' if j is None else ('ok' if j==y else 'wrong')))
    for (h,v),group in itertools.groupby(sorted(logs,key=lambda r:(r['window'],r['view'])),key=lambda r:(r['window'],r['view'])):
        group=list(group);c=Counter(r['status'] for r in group)
        reports.append(dict(window=h,view=v,total=len(group),ok=c['ok'],wrong=c['wrong'],unknown=c['unknown'],
            site_confirmations=sum(r['reference'] for r in group if r['query']=='site'),
            type_confirmations=sum(r['reference'] for r in group if r['query']=='technology')))
    dump('query_cases.csv',logs);dump('queries.csv',reports)
    graph=dict(record_count=len(unique),facts=unique)
    (OUT/'alarms.json').write_text(json.dumps(graph,ensure_ascii=False,indent=1),encoding='utf8')
    print('Passed 12 schema checks and',len(logs),'descriptive evaluations.',[r for r in reports if r['window']==30])
if __name__=='__main__':main()
