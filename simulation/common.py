"""Shared, file-scoped experiment inputs. All branches use the same split."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
PROTOCOL = STUDY / "protocol"
REF = PROTOCOL / "report"
EVIDENCE = STUDY / "evidence"
OUT = ROOT / "results"
SEED = 20261229
TEST = frozenset("office_" + x for x in "defghi")
FIRE_TEST = frozenset(("SDC33", "SDC35", "SDC38", "SDC39"))
sys.path[:0] = [str(PROTOCOL), str(STUDY / "scripts")]


def require(condition, message="verification failure"):
    if not condition:
        raise ValueError(message)


def rows(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p, values):
    values = list(values)
    if not values:
        raise ValueError("empty output "+str(p))
    path = Path(p)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(values[0]))
        w.writeheader()
        w.writerows(values)


def json_out(p, data):
    path = Path(p)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                    encoding="utf-8", newline="\n")


def json_in(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def stable_seed(*fields):
    return int.from_bytes(hashlib.sha256("/".join(map(str,(SEED,)+fields)).encode()).digest()[:8],"big")


def split(name):
    return "test" if name in TEST or name in FIRE_TEST else "dev"


def percentile(seq, p):
    return sorted(seq)[max(0, math.ceil(len(seq)*p)-1)] if seq else None


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O")
    data = rows(REF/"geometry.csv")
    require(len(data)==20 and sum(int(d["nodes"]) for d in data)==7942)
    require(len(rows(REF/"obstruction_cases.csv"))==7882)
    require(len(rows(EVIDENCE/"activation_long.csv"))==142)
    require(len(rows(REF/"communication.csv"))==20)
    require(len(TEST)==6 and TEST<=set(d["layout"] for d in data))
    sums = ROOT/"inputs.sha256"
    if sums.is_file():
        for line in sums.read_text(encoding="utf-8").splitlines():
            expected,name = line.split("  ", 1)
            require(expected == digest(STUDY/name), "Input changed: " + name)
