"""Reproduce Tianshu in a fresh directory. Raw files are never fetched unless requested."""
import sys,os,shutil,subprocess,hashlib,csv,json,argparse,tempfile,time
from pathlib import Path
BASE=Path(__file__).resolve().parent
BASE_STEPS=[['protocol/geometry.py','--all'],['protocol/refine.py'],['evidence/analyze.py'],
            ['protocol/facts.py'],['protocol/uplink.py'],['protocol/obstruction.py'],
            ['protocol/recovery.py'],['protocol/transfer.py']]
STEPS='''adaptive_repair diagnose replay_routes audit_routes route_cache refine_detours audit_bridges
communication_coded adaptive_link alarm_replay joint_sim experiment_slots packet_replay
guard_code packet_guard_replay audit_joint expand_patrol audit_expanded audit_dispatch'''.split()
VARIABLE={'timing.csv','timing_summary.csv','cache_verification.json','cache_timing.csv','cache_memory.csv','dispatch_timing.csv'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read_manifest():
    data={}
    for line in (BASE/'SHA256SUMS').read_text('utf-8').splitlines():
        val,rel=line.split('  ',1)
        p=(BASE/rel).resolve()
        if not p.is_relative_to(BASE) or rel in data or not p.is_file() or sha(p)!=val:
            raise ValueError('Invalid or modified archive entry: '+rel)
        data[rel]=val
    if not data:raise ValueError('Empty package')
    print('Archive validation passed:',len(data),'files',flush=True)
    return data

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--inputs',type=Path,help='Root containing data/ and evidence/ raw inputs')
    parser.add_argument('--download',action='store_true',help='Fetch missing public inputs from pinned repositories')
    parser.add_argument('--work',type=Path,help='Path of a new result directory')
    opt=parser.parse_args()
    if not __debug__:raise ValueError('Please enable assertions')
    ref=read_manifest()
    if opt.check_only:return
    if not opt.inputs and not opt.download:parser.error('Use --inputs DIR or --download, or --check-only.')
    src=opt.inputs.resolve() if opt.inputs else BASE
    with (BASE/'maps.tsv').open(encoding='utf8') as f:
        raw=['data/'+x['file'] for x in csv.DictReader(f,delimiter='\t')]
    raw+=['evidence/'+line.split()[1] for line in (BASE/'evidence/checksums.sha256').read_text('ascii').splitlines()]
    if len(set(raw))!=29:raise ValueError('Input list changed')
    for rel in raw:
        path=(src/rel).resolve()
        if not path.is_relative_to(src):raise ValueError('Input path outside source')
        if not path.is_file() and not opt.download:raise SystemExit('Missing input '+rel)
    if opt.work:
        work=opt.work.resolve()
        work.mkdir(parents=True,exist_ok=False)
    else:work=Path(tempfile.mkdtemp(prefix='tianshu-run-'))
    print('Results:',work,flush=True)
    def put(origin,rel):
        dst=(work/rel).resolve()
        if not dst.is_relative_to(work):raise ValueError('Unsafe path')
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(origin/rel,dst)
    for rel in raw:
        if (src/rel).is_file():put(src,rel)
    expected=[];machine=[]
    for rel in ref:
        result=rel.startswith('simulation/results/')
        if result and Path(rel).name in VARIABLE:machine.append(rel)
        elif result or rel.startswith('protocol/report/') or (rel.startswith('evidence/') and rel.endswith('.csv')):
            expected.append(rel)
        elif (rel.endswith('.py') and rel!='reproduce.py') or rel in ('maps.tsv','simulation/inputs.sha256','evidence/checksums.sha256'):
            put(BASE,rel)
    if any((work/f).exists() for f in expected+machine):raise RuntimeError('No gold outputs may be preloaded')
    cmds=[[*x] for x in BASE_STEPS]+[['simulation/'+x+'.py'] for x in STEPS]
    if opt.download:
        for i in (0,2):cmds[i].append('--download')
    env=dict(os.environ,PYTHONUTF8='1',PYTHONHASHSEED='0')
    began=time.perf_counter()
    for i,cmd in enumerate(cmds,1):
        log=work/(f'{i:02}-'+Path(cmd[0]).stem+'.log')
        print(f'[{i}/{len(cmds)}]',*cmd,flush=True)
        with log.open('wb') as stream:
            code=subprocess.call([sys.executable,'-B',*cmd],cwd=work,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if code:raise SystemExit(f'Failed step {i}, see {log}')
    diffs=[f for f in expected if not (work/f).is_file() or sha(work/f)!=ref[f]]
    for rel in machine:
        if not (work/rel).is_file():diffs.append(rel)
    fresh=json.loads((work/'simulation/results/cache_verification.json').read_text(encoding='utf8'))
    old=json.loads((BASE/'simulation/results/cache_verification.json').read_text(encoding='utf8'))
    for k in ('checked','returned','rejected_no_route','negative_checks'):
        if fresh[k]!=old[k]:diffs.append('cache verification field '+k)
    summary=dict(steps=len(cmds),elapsed_seconds=round(time.perf_counter()-began,1),
        checked=len(expected),prior=sum(not f.startswith('simulation/') for f in expected),
        current=sum(f.startswith('simulation/') for f in expected),
        machine_dependent=sorted(machine),differences=diffs)
    (work/'replay.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps(summary,indent=2))
    if diffs:raise SystemExit('Verification differences found. Check Python and dependency versions.')
if __name__=='__main__':main()
