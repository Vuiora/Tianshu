"""Bounded-horizon selector for concurrent layers in a flow field.

The selector is deliberately independent of sensors, radios and vehicle control.
It accepts an evidence snapshot, finds a schedule that satisfies hard constraints,
and returns a certificate that can be written to the Fact Graph.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import ceil


@dataclass(frozen=True)
class Layer:
    """One batch, available at slot 1. rate is net work per active slot.

    Deadline and validity are inclusive. clear means an upstream check passed.
    """

    name: str
    demand: int
    rate: int
    cost: tuple[int, ...]
    incoming_limit: int
    deadline: int
    valid_through: int
    clear: bool


@dataclass(frozen=True)
class Field:
    layers: tuple[Layer, ...]
    horizon: int
    budget: tuple[int, ...]
    interference_limit: int
    # (sender, receiver) -> (upper bound, valid through slot)
    interference: dict[tuple[str, str], tuple[int, int]]

    def __post_init__(self):
        def natural(value):
            return type(value) is int and value >= 0

        if (
            not self.layers
            or not self.budget
            or not natural(self.horizon)
            or not self.horizon
        ):
            raise ValueError("empty field, budget or horizon")
        if not all(natural(v) for v in (*self.budget, self.interference_limit)):
            raise ValueError("invalid budget or interference limit")
        names = set()
        for layer in self.layers:
            if (
                not isinstance(layer.name, str)
                or not layer.name
                or layer.name in names
                or type(layer.clear) is not bool
            ):
                raise ValueError("each layer requires a unique name and clearance flag")
            names.add(layer.name)
            values = (
                layer.demand,
                layer.rate,
                layer.deadline,
                layer.valid_through,
                layer.incoming_limit,
                *layer.cost,
            )
            if len(layer.cost) != len(self.budget) or not all(
                natural(v) for v in values
            ):
                raise ValueError("invalid layer parameters")
            if min(layer.demand, layer.rate, layer.deadline) <= 0:
                raise ValueError("workload, rate and deadline must be positive")
        for (sender, receiver), (value, end) in self.interference.items():
            if sender not in names or receiver not in names or sender == receiver:
                raise ValueError("invalid interference record")
            if not natural(value) or not natural(end):
                raise ValueError("invalid interference value or validity")

    def reject(self, slot: int, names: tuple[str, ...] | list[str]) -> str:
        """Return a hard-rejection reason. Missing evidence is never zero interference."""
        if (
            type(slot) is not int
            or not 1 <= slot <= self.horizon
            or len(names) != len(set(names))
        ):
            return "invalid_slot"
        by_name = {layer.name: layer for layer in self.layers}
        if any(name not in by_name for name in names):
            return "unknown_layer"
        selected = [by_name[name] for name in names]
        for layer in selected:
            if not layer.clear or slot > min(layer.deadline, layer.valid_through):
                return f"clearance_or_expiry:{layer.name}"
        for index, limit in enumerate(self.budget):
            if sum(layer.cost[index] for layer in selected) > limit:
                return f"budget:{index}"
        for receiver in selected:
            total = 0
            for sender in names:
                if sender == receiver.name:
                    continue
                link = self.interference.get((sender, receiver.name))
                if link is None or slot > link[1]:
                    return f"unknown_or_expired:{sender}->{receiver.name}"
                if link[0] > self.interference_limit:
                    return f"pair:{sender}->{receiver.name}"
                total += link[0]
            if total > receiver.incoming_limit:
                return f"cumulative:{receiver.name}"
        return ""

    def audit(self, slots: tuple[tuple[str, ...], ...], required=Fraction(1)) -> str:
        if not isinstance(required, (int, Fraction)) or required <= 0:
            raise ValueError("use a positive integer or Fraction")
        if len(slots) != self.horizon:
            return "horizon"
        for slot, names in enumerate(slots, 1):
            if reason := self.reject(slot, names):
                return reason
        for layer in self.layers:
            if (
                sum(layer.name in row for row in slots) * layer.rate
                < required * layer.demand
            ):
                return "insufficient:" + layer.name
        return ""


def select(field: Field, required=Fraction(11, 10), *, exact=True):
    """Schedule one cycle. None is inconclusive for greedy search.

    Costs are nonnegative. No switching costs, cross-slot coupling or arrivals
    during the cycle. Revalidate against current evidence before reusing a plan.
    """
    if not isinstance(required, (int, Fraction)) or required <= 0:
        raise ValueError("use a positive integer or Fraction")
    if exact and (len(field.layers) > 12 or field.horizon > 10):
        raise ValueError("use exact=False for large inputs")
    slots = [[] for _ in range(field.horizon)]
    need = {
        layer.name: ceil(Fraction(required) * layer.demand / layer.rate)
        for layer in field.layers
    }

    def limit(layer):
        return min(field.horizon, layer.deadline, layer.valid_through)

    order = sorted(
        field.layers,
        key=lambda layer: (limit(layer) - need[layer.name], -layer.demand, layer.name),
    )
    if any(not layer.clear or need[layer.name] > limit(layer) for layer in order):
        return None
    remaining = [list(field.budget) for _ in slots]
    inbound = [{} for _ in slots]

    def fits(layer, slot):
        if any(cost > left for cost, left in zip(layer.cost, remaining[slot])):
            return False
        left = layer.incoming_limit
        for other in slots[slot]:
            incoming = field.interference.get((other, layer.name))
            outgoing = field.interference.get((layer.name, other))
            if not incoming or not outgoing or min(incoming[1], outgoing[1]) < slot + 1:
                return False
            left -= incoming[0]
            if left < 0 or max(incoming[0], outgoing[0]) > field.interference_limit:
                return False
            if outgoing[0] > inbound[slot][other]:
                return False
        return True

    def change(layer, slot, sign):
        if sign < 0:
            slots[slot].pop()
            del inbound[slot][layer.name]
        left = layer.incoming_limit
        for other in slots[slot]:
            inbound[slot][other] -= (
                sign * field.interference.get((layer.name, other))[0]
            )
            left -= field.interference.get((other, layer.name))[0]
        for index, cost in enumerate(layer.cost):
            remaining[slot][index] -= sign * cost
        if sign > 0:
            slots[slot].append(layer.name)
            inbound[slot][layer.name] = left

    def options(layer):
        result = [slot for slot in range(limit(layer)) if fits(layer, slot)]
        return sorted(result, key=lambda slot: (len(slots[slot]), slot))

    def search(index):
        if index == len(order):
            return True
        layer = order[index]
        for chosen in combinations(options(layer), need[layer.name]):
            for slot in chosen:
                change(layer, slot, 1)
            if search(index + 1):
                return True
            for slot in chosen:
                change(layer, slot, -1)
        return False

    if exact:
        if not search(0):
            return None
    else:
        for layer in order:
            available = options(layer)
            if len(available) < need[layer.name]:
                return None
            for slot in available[: need[layer.name]]:
                change(layer, slot, 1)
    result = tuple(tuple(sorted(row)) for row in slots)
    if reason := field.audit(result, required):
        raise RuntimeError("certificate failed " + reason)
    return result


def max_service_factor(field: Field):
    """Return the exact max-min service factor and its schedule."""
    levels = sorted(
        {
            Fraction(layer.rate * slots, layer.demand)
            for layer in field.layers
            for slots in range(1, field.horizon + 1)
        }
    )
    low, high, best, schedule = 0, len(levels), Fraction(0), None
    while low < high:
        middle = (low + high) // 2
        trial = select(field, levels[middle])
        if trial is None:
            high = middle
        else:
            low = middle + 1
            best, schedule = levels[middle], trial
    return best, schedule
