# Tianshu · 天枢

[中文说明](README.zh-CN.md) · [Architecture](docs/architecture.md) · [Experiments](docs/experiments.md) · [Apache 2.0](LICENSE)

**CNC first articles** · [Chinese handoff prompt](docs/cnc-handoff-prompt.zh-CN.md) · [U13 L2 R1 shop package and licenses](manufacturing/L2-R1/README.md). The 15 samples are for unpowered, unloaded bench checks only. Run `python -B tools/check_cnc.py --prepare` from a source checkout to verify the archive and create local inspection sheets.

**How can six quadrotors share a load while a robotic arm installs a part?** Tianshu brings together a 2.5 m helium envelope, six tension lines, a flexible frame, an arm, a gripper and a mechanical latch. The archived **FloatWork U13** baseline tracks every rotor from pickup to a post-installation load test.

**U14c remains an offline candidate.** It passed 60/60 simulated repairs at the design point. With 30 g extra per aircraft and 2 N less net buoyancy, it failed 12/12 additional trials, even though the gross mass stayed below 29 kg. A separate 0.25 m vertical cycle with the arm parked passed 41/49 cases. All six single-aircraft thrust losses failed. No continuous flight-and-repair mission or hardware flight has been validated. [Read the evidence requirements](docs/physical-evidence.zh-CN.md) and [flight limits](docs/flight-readiness.zh-CN.md) in Chinese.

The U13 reference simulation below met the 10% rotor reserve requirement in 16 of 16 axial cusp trials. All ten off-axis trials failed. The gripper slipped more than 1 mm in each.

![U13 simulation summary](docs/U13.png)

## What is included

- A reduced six-aircraft MuJoCo model built from analytic primitives.
- Role allocation and shared-force exchange for normal and reverse 3 N disturbance cases.
- A cusp, relay, filtered-hysteresis, and plain comparison controller.
- Mechanical, motor-capacity, lock, impact, optical-observation, mass, and connection-seat audits.
- Text inputs and compact CSV/JSON result summaries for U12, U13 and U14.
- A command line entry point for listing cases, checking the archive, running one case, or reproducing a complete suite.

The design process borrows from operating systems. Teams agree on interfaces and shared budgets, propose changes within a component, then test the complete assembly before accepting a change. [How the modules fit together →](docs/architecture.md)

## Quick start

From the repository root, check the archived results with Python 3.10+ and the standard library. The separate read-only evidence screen returns exit code 2 while flight is blocked. Neither command communicates with aircraft.

~~~shell
python -m tianshu verify
python -m tianshu preflight --json
~~~

To run the physics model, use a virtual environment and install the simulation dependencies.

~~~powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m tianshu list
python -m tianshu run --case cuspautoN0
python -m tianshu liftoff --scenario nominal --light --wide --json
~~~

The run command writes traces to `runs/`. It reports both the simulated outcome and the archived verdict. Exit code 0 means they agree, including for a known failure such as `y300autoP0`. To regenerate both full suites, allow about 5 GB of free space.

~~~powershell
python -m tianshu reproduce --version 12 --workers 4
python -m tianshu reproduce --version 13 --workers 4
~~~

Replaying a suite can take several minutes. This overwrites matching files in `runs/` and leaves the published data in `results/` intact. Keep Python assertions enabled. The audits use them to catch inconsistent traces.

## Main evidence

| Archive | Scope | Public reference |
| --- | --- | --- |
| U12 | 80 cases covering automatic, off, fixed, solo, stress, and angle groups | [scorecard](results/u12/scorecard.csv), [groups](results/u12/groups12.csv), [audit](results/u12/eyes12.json) |
| U13 | 84 cases covering cusp, relay, filtered, plain, limits, and angle groups | [scorecard](results/u13/scorecard13.csv), [groups](results/u13/groups13.csv), [audit](results/u13/eyes13.json) |
| U14 variants | 324 repair trials, 147 independent vertical cycles and 52 static bounds | [repair](docs/u14-transfer.zh-CN.md), [clearance](docs/flight-clearance.zh-CN.md), [static loads](results/u14/u14_load_bounds.csv) |

U13 assumes a 23.444 N thrust ceiling per aircraft, a total mass of 28.763821 kg including the 250 g part, and a 30 ms delay on the load-transfer command. The last three columns below describe the **negative X direction only**. Each controller used the same eight seed and impact-angle pairs per direction.

| controller | positive | negative | minimum command reserve | minimum response reserve | mean switches |
| --- | ---: | ---: | ---: | ---: | ---: |
| plain | 8/8 | 0/8 | 9.692% | 10.331% | n/a |
| relay | 8/8 | 8/8 | 10.024% | 10.412% | 141.0 |
| filtered hysteresis | 8/8 | 8/8 | 10.042% | 10.413% | 18.5 |
| cusp | 8/8 | 8/8 | 10.067% | 10.413% | 8.0 |

Compared with filtered hysteresis, the cusp controller reduced mean switching by 56.8% in reverse. The worst command margin improved by only 0.025 percentage points. A 50 ms transfer delay or withholding the first aircraft's offer caused the reverse test to fail. [Read the failure analysis and protocol](docs/experiments.md).

## License and provenance

The original simulation source is released under [Apache-2.0](LICENSE). The separate CNC archive contains BX2 and BX2-D trial designs under GPL-3.0-only with corresponding source and notices. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the boundaries. Original upstream CAD assemblies, firmware, meshes and teaching videos are excluded.

Contributions should preserve deterministic seeds, add an audit or a test for new behavior, and state whether a result is simulation-only. See [CONTRIBUTING.md](CONTRIBUTING.md).
