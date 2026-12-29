"""Exact rate for the symmetric four-slot instance in this experiment only."""
from functools import lru_cache
from itertools import product
from common import require
from uplink import run_field,MIN_SERVICE
from layer_selector import select
COUNT=tuple(v for v in product(range(1,5),repeat=3) if sum(v)==8)

@lru_cache(None)
def least_rate(weights):
    # There are four slots, up to two simultaneous streams. Any positive
    # count triple <=4 whose sum is 8 is feasible by omitting i in 4-count_i slots.
    # With no inter-slot interference, adding a legal activation can never hurt.
    require(len(weights)==3 and all(type(v) is int and v>0 for v in weights))
    v=min(max((11*d+10*n-1)//(10*n) for d,n in zip(weights,a)) for a in COUNT)
    field=run_field(weights,v)
    plan=select(field,MIN_SERVICE)
    require(plan is not None and not field.audit(plan,MIN_SERVICE))
    if v>1:
        require(select(run_field(weights,v-1),MIN_SERVICE) is None,'not minimal')
    return v,'/'.join(''.join(s) if s else '-' for s in plan)
