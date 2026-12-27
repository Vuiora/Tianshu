"""Simulation settings shared by the solvers and the standard-library audit."""

from __future__ import annotations

from dataclasses import dataclass, replace

LIGHT_TRIM_KG = 0.150
SYNC = dict(kg=0.015, stiffness=3500.0, damping=10.0, play=0.00008, limit=4.0)
CHANGES = dict(
    move=10.0, guard=0.10, follow=1.0, fade=1.5, trim_delta_kg_m=0.20, synchronizer=SYNC
)


@dataclass(frozen=True)
class Trial:
    name: str
    direction: float = 0.0
    force_N: float = 0.0
    lag_ms: float = 0.0
    dropout_s: float = 0.0
    fail: int = 0
    cap_factor: float = 1.0
    lift_loss_N: float = 0.0
    extra_kg: float = 0.0
    dt: float = 0.0005
    line_error_mm: float = 0.0
    recover: bool = True
    trim_kg: float = 0.300
    slot_mm: int = 90


def standard_trials():
    return {
        "nominal": Trial("nominal"),
        "disturbance": Trial("disturbance", direction=90.0, force_N=3.0),
        "dropout": Trial("dropout", direction=45.0, force_N=3.0, dropout_s=0.25),
        "single_loss": Trial("singleloss", fail=1),
    }


def cases():
    yield "nominal", Trial("quiet")
    yield "nominal", Trial("refine", force_N=3.0, dt=0.00025)
    for a in range(0, 360, 30):
        yield "directions", Trial(f"gust{a}", a, 3.0)
        yield "delay44", Trial(f"delay{a}", a, 3.0, lag_ms=44)
    for ms in [14, 22, 30, 50, 76]:
        yield "delay", Trial(f"age{ms}", 210, 3.0, lag_ms=ms)
    for a in (0, 45, 135, 225, 315):
        yield "recovery", Trial(f"recover{a}", a, 3.0, dropout_s=0.25)
    yield "recovery", Trial("longgap", 210, 3.0, dropout_s=1.5, lag_ms=44)
    for i in (-1, 1):
        yield (
            "line",
            Trial("tolerance" + ("P" if i > 0 else "N"), 0, 3.0, line_error_mm=i),
        )
    yield "load", Trial("load150", 0, 3.0, extra_kg=0.150)
    yield "buoyancy", Trial("buoy2", 0, 3.0, lift_loss_N=2.0)
    yield "negative", Trial("unsettled", 45, 3.0, dropout_s=0.25, recover=False)
    yield "negative", Trial("weaker", 0, 3.0, cap_factor=0.95)
    for i in range(1, 7):
        yield "loss", Trial(f"loss{i}", fail=i)


def selection(scenario, light=False, wide=False):
    selected = (
        list(cases())
        if scenario == "all"
        else [(scenario, standard_trials()[scenario])]
    )
    if light:
        selected = [
            (group, replace(trial, name="lt" + trial.name, trim_kg=LIGHT_TRIM_KG))
            for group, trial in selected
        ]
    if wide:
        selected = [
            (group, replace(trial, name="w" + trial.name, slot_mm=130))
            for group, trial in selected
        ]
    return selected
