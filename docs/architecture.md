# Architecture

## Purpose

Tianshu models cooperative work on a floating platform. The operating-system analogy describes how the team organizes research. Each subsystem declares a resource budget and exposes results that a separate audit can check. [中文整机架构图与分区接口](system.zh-CN.md).

- Inputs are immutable calibration, geometry, mass, control, and seat tables.
- Stateful workers represent the six aircraft, the allocation layer, the flexible platform, the manipulator, and the optical observation model.
- Contracts expose force, timing, geometry and audit fields. Each simulation process owns its model state.
- Audits run after simulation and do not modify physics state.
- Evidence is versioned by suite, seed, controller law and disturbance direction.

## Data flow

~~~mermaid
flowchart LR
    A["Inputs and case generator"] --> B["Six aircraft and platform"]
    B --> C["Force requests and offers"]
    C --> D["Load allocation and 24 rotors"]
    D --> B
    B --> E["Stereo observation and arm"]
    E --> F["Contact forces and latch"]
    F --> B
    B --> G["Local physics traces"]
    G --> H["Motor, task and seat audits"]
    H --> I["Verdict comparison"]
    J["Archived scorecards"] --> I
~~~

The control loop samples per-aircraft force demand, actual response and available transfer margin. roles.Exchange computes scalar transfers while preserving signed total. synergy.Cusp adds bounded prediction and posture-gain reduction before the exchange step. The model records the macro state, role offers, accepted transfers, motor commands, flexible-frame response, contacts and optical checks.

## Acceptance order

1. Physical-model checks cover mass, rope geometry, contact separation, motor capacity and trajectory.
2. The manipulation model checks grip, lift, move, seat, interlock, release, withdrawal and verification.
3. Independent observation checks synthetic stereo samples against the target marker.
4. Connection-seat screening checks retained extrema and 17 branch-tolerance combinations.
5. The system score combines required conditions into strict_pass, overall and the published scorecards.

A failed case remains in the archive. The runner never turns a failure into a success.

## Reproducibility and boundaries

The [case generator](../tianshu/cases.py) fixes seeds and disturbance directions. The [runner](../tianshu/runner.py) writes new results under `runs/`. The [archive checker](../tianshu/verify.py) checks the published summaries without reading those traces. Full replay also checks the continuous motor response and recomputes the connection-seat equilibrium at retained load extrema.

The model uses synthetic sensing, simulated timing and analytic primitives. It does not include a radio stack, GPS, motor firmware, hardware-in-the-loop bridge, obstacle-avoidance certification or a physical helium-envelope model. A real flight program would need separate flight-control, communications, structures, energy and safety work.
