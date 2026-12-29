"""Read original observations before attributing gains to any new method."""
import csv
from collections import Counter
from statistics import mean, median
from common import OUT, REF, EVIDENCE, verify, rows, split, write_csv, json_out, percentile


def run():
    verify()
    initial = rows(OUT/"adaptive_cases.csv")
    cases = rows(REF/"obstruction_cases.csv")
    stats=[]
    for sub in ["dev", "test", "all"]:
        chosen=[c for c in initial if sub=="all" or split(c["layout"])==sub]
        feasible=[c for c in chosen if c["baseline"]]
        cross=[c for c in feasible if c["status"]=="reassign_bound"]
        record=dict(split=sub,cases=len(chosen),feasible=len(feasible),cross=len(cross))
        for field in ["baseline","adaptive","oracle"]:
            v=[float(c[field]) for c in feasible]
            label={"baseline":"replan","adaptive":"gate","oracle":"paper"}[field]
            record[label+"_mean"]=mean(v)
            record[label+"_p99"]=percentile(v,.99)
            record[label+"_by150"]=sum(x<=1.5 for x in v)
        record["gate_slower_paper"]=sum(float(c["adaptive"])>float(c["oracle"]) for c in cross)
        record["gate_slower_bfs"]=sum(float(c["adaptive"])>float(c["baseline"]) for c in cross)
        record["paper_missed_deadlines"]=sum(float(c["oracle"])>1.5 for c in feasible)
        print(record)
        stats.append(record)
    write_csv(OUT/"diagnosis.csv",stats)
    assert len(initial)==len(cases) and stats[-1]["paper_by150"]==6767
    print("Gap to fixed-start upper bound",stats[-1]["paper_missed_deadlines"])
    comm=rows(REF/"communication.csv")
    print("Fixed transmissions:",Counter(r["attempts"] for r in comm))
    print("ceiling 128:",sum(int(r["rate_repeated"])<=128 for r in comm))
    print("alarm:",[r for r in rows(REF/"queries.csv") if r["window"]=="30" and r["view"] in ("count","joint")])
if __name__=="__main__":
    run()
