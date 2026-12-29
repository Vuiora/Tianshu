"""Second-stage improvement after the joint capacity diagnosis. Closed-loop selection,
packet schedules and added routes are logged separately from the original study."""
import gzip,json
from collections import defaultdict,Counter
from statistics import mean
from common import OUT,REF,rows,write_csv,json_in,json_out,verify,require,split
from planner import Planner
from slot_balancing import codes,ceilings,sizes,pooled,best_replacement,search_with_closure
from joint_sim import parts,quota,need_slots,schedule
from communication_coded import selftest,CAP
MODES=('iid','burst')
def key(x):return (x['layout'],x['u'],x['v'])
def count(plan):return tuple(len(set(w)) for w in plan.routes)
def timely(t,nom):return t*2<=3*nom
def make_archive(name,buffer,items):
    folder=OUT/'quota_paths'
    folder.mkdir(exist_ok=True)
    z=dict(paths=list(buffer),updates=items)
    ztext=json.dumps(z,separators=(',',':')).encode()
    with (folder/(name+'.json.gz')).open('wb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0,compresslevel=5,filename='') as a:a.write(ztext)
def attempt(mode,table,lookup,nom,link,normal,p,bank,walks):
    # Each candidate into this function is verified from its graph and its routes.
    decision=schedule([(a,b,c) for a,b,c in lookup if timely(c,nom)],mode)
    require(bool(decision)==bool(table[mode+'_pick']))
    if decision:
        label,d,t,_=decision
        require(label==table[mode+'_pick'] and d==parts(table[mode+'_demand']))
        return 'existing',label,d,t,None
    for label,d,t in lookup:
        if timely(t,nom) and codes(mode,d):
            return 'striped',label,d,t,None
    if table['status']=='unreachable':return None
    if len(p.target)>8*CAP/1.1:return None
    plan=best_replacement(p,pooled(p,bank,mode),link)
    if not plan:plan=search_with_closure(p,mode,link,walks)
    if plan:return 'repartition','quota',count(plan),max(plan.times),plan
    return None

def run():
    verify()
    byname=defaultdict(list)
    for r in rows(OUT/'route_cases.csv'):byname[r['layout']].append(r)
    normal={r['layout']:r for r in rows(OUT/'route_normal.csv')}
    joints={key(t):t for t in rows(OUT/'joint_cases.csv')}
    detours={key(t):t for t in rows(OUT/'detour_cases.csv') if t['span']=='8'}
    records=[];designs={};sizes_seen=set();examples=[]
    for name,batch in sorted(byname.items()):
        p=Planner(json_in(REF/'tracks'/(name+'.json')))
        base=normal[name];bank={};buffer={};items={}
        with gzip.open(OUT/'routes'/(name+'.json.gz'),'rt') as f:
            stored=json.load(f)
        for r in batch:
            ref=joints[key(r)]
            nom=int(r['nominal'])
            link=int(r['u']),int(r['v'])
            opts=[(lbl,parts(r[lbl+'_counts']),int(r[lbl])) for lbl in ('revised','short','old') if r[lbl]]
            if ref['fine_add']=='1':
                opts.append(('bridge',parts(base['old_counts']),float(detours[key(r)]['t'])))
            opts.sort(key=lambda o:o[2])
            lookup=stored['cases'][r['u']+':'+r['v']]
            walks=[tuple(stored['paths'][j] for j in lookup[k]) for k in ('revised','short','old') if k in lookup]
            result={x:r[x] for x in ['layout','u','v','status','split','nominal']}
            result['fine']=int(ref['fine_add'])
            for mode in MODES:
                chosen=attempt(mode,ref,opts,nom,link,base,p,bank,walks)
                stem=mode+'_'
                result.update({stem+'s2':int(ref[stem+'best']),stem+'s2plus':int(ref[stem+'plus'])})
                result.update({stem+k:'' for k in ['reason','route','time','demand','schedule','v','packets','p','relative_time']})
                result[stem+'s3']=result[stem+'s3plus']=0
                if not chosen:
                    result[stem+'reason']='no_route' if not opts else (
                      'late' if not any(timely(o[2],nom) for o in opts) else 'capacity')
                    continue
                reason,route,d,t,solution=chosen
                require(timely(t,nom) and sum(d)==int(r['targets']))
                result[stem+'s3']=int(route!='bridge')
                result[stem+'s3plus']=1
                require(result[stem+'s3']>=result[stem+'s2'])
                if reason=='existing':
                    v,s,pb,plan=quota(d)[mode]
                    total=sum(s)
                else:
                    z=codes(mode,d)
                    require(z and z['capacity']<=CAP and z['bound']>=.99)
                    v,pb,plan,total=z['capacity'],z['bound'],z['plan'],z['total']
                    designs[mode+'/' + ':'.join(map(str,d))]=z
                    for g,k,rr,f in z['parts']:sizes_seen.add((k,rr))
                if solution:
                    require(reason=='repartition')
                    p.validate(solution,link)
                    ids=[buffer.setdefault(q,len(buffer)) for q in solution.routes]
                    items[f'{link[0]}:{link[1]}:{mode}']=ids
                result.update({stem+'reason':reason,stem+'route':route,stem+'time':t,
                         stem+'demand':':'.join(map(str,d)),stem+'schedule':plan,stem+'v':v,
                         stem+'packets':total,stem+'p':pb,
                         stem+'relative_time':t/float(r['revised']) if r['revised'] else ''})
            records.append(result)
        if items:make_archive(name,buffer,items)
        for mode in MODES:
            orig=parts(base['old_counts'])
            z=quota(orig)[mode]
            if z[0]<=CAP:
                tag='existing'; d=orig; t=int(base['revised']);rate=z[0];packets=sum(z[1]);bound=z[2]
            elif codes(mode,orig):
                tag='striped'; d=orig;t=int(base['revised']); v=codes(mode,d)
                rate,packets,bound=v['capacity'],v['total'],v['bound']
            else:
                if pooled(p,bank,mode):
                    tag='repartition'
                    rank,zones,sol=bank[mode][0];d=sizes(zones);t=rank[0]
                    v=codes(mode,d);rate,packets,bound=v['capacity'],v['total'],v['bound']
                else:
                    tag='capacity';d=orig;t=int(base['revised']);rate=z[0];packets=sum(z[1]);bound=z[2]
            examples.append(dict(layout=name,mode=mode,method=tag,n=sum(d),source=base['old_counts'],
                     initial_rate=z[0],demand=':'.join(map(str,d)),rate=rate,packets=packets,bound=bound,
                     original_time=int(base['old']),v2_time=int(base['revised']),v3_time=t))
        print(name, len(items),len(buffer),flush=True)
    require(len(records)==7882)
    summaries=[]
    for tag in ('all','dev','test',*sorted(normal)):
        sample=[r for r in records if tag in ('all',r['split'],r['layout'])]
        for mode in MODES:
            f=mode+'_'
            s={k:sum(r[f+k] for r in sample) for k in ('s2','s2plus','s3','s3plus')}
            c=Counter(r[f+'reason'] for r in sample)
            ratios=[r[f+'relative_time'] for r in sample if r[f+'reason']=='repartition']
            summary=dict(group=tag,mode=mode,n=len(sample),**s)
            for k in ('existing','striped','repartition','no_route','late','capacity'):summary[k]=c[k]
            summary.update(slower_when_repartitioned=sum(v>1 for v in ratios),
                        mean_repartition_time_ratio=mean(ratios) if ratios else '',
                        max_repartition_time_ratio=max(ratios) if ratios else '',
                        aggregate_lower_bound=sum(r[f+'p'] or 0 for r in sample)/len(sample))
            require(s['s3plus']==s['s2plus']+c['striped']+c['repartition'])
            summaries.append(summary)
    print(*summaries[:6],sep='\n')
    write_csv(OUT/'slot_cases.csv',records)
    write_csv(OUT/'slot_summary.csv',summaries)
    write_csv(OUT/'slot_normal.csv',examples)
    json_out(OUT/'slot_codes.json',dict(sorted(designs.items())))
    json_out(OUT/'slot_decodes.json',selftest(sizes_seen))
    json_out(OUT/'slot_limits.json',{m:ceilings(m) for m in MODES})
if __name__=='__main__':run()
