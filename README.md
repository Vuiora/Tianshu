# Tianshu · 天枢

[中文说明](README.zh-CN.md) · [Architecture](docs/architecture.md) · [Experiments](docs/experiments.md) · [Apache 2.0](LICENSE)

**How can six quadrotors share a load while a robotic arm installs a part?** Tianshu brings together a 2.5 m helium envelope, six tension lines, a flexible frame, an arm, a gripper and a mechanical latch in one offline MuJoCo simulation. The current model, **FloatWork U13**, tracks every rotor from pickup to a post-installation load test.

In the reference simulation, the cusp controller met the 10% rotor reserve requirement in 16 of 16 axial trials. All ten off-axis trials failed. The gripper slipped more than 1 mm in each. These results describe the simulated setup only. The software has no connection to flight hardware.

![U13 simulation summary](docs/U13.png)

## What is included

- A reduced six-aircraft MuJoCo model built from analytic primitives.
- Role allocation and shared-force exchange for normal and reverse 3 N disturbance cases.
- A cusp, relay, filtered-hysteresis, and plain comparison controller.
- Mechanical, motor-capacity, lock, impact, optical-observation, mass, and connection-seat audits.
- Text inputs and compact, reviewed CSV/JSON result summaries for U12 and U13.
- A command line entry point for listing cases, checking the archive, running one case, or reproducing a complete suite.

The design process borrows from operating systems. Teams agree on interfaces and shared budgets, propose changes within a component, then test the complete assembly before accepting a change. [How the modules fit together →](docs/architecture.md)

## Quick start

From the repository root, check all 164 records with Python 3.10+ and the standard library.

~~~shell
python -m tianshu verify
~~~

To run the physics model, use a virtual environment and install the simulation dependencies.

~~~powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m tianshu list
python -m tianshu run --case cuspautoN0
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

U13 assumes a 23.444 N thrust ceiling per aircraft, a total mass of 28.763821 kg including the 250 g part, and a 30 ms delay on the load-transfer command. The last three columns below describe the **negative X direction only**. Each controller used the same eight seed and impact-angle pairs per direction.

| controller | positive | negative | minimum command reserve | minimum response reserve | mean switches |
| --- | ---: | ---: | ---: | ---: | ---: |
| plain | 8/8 | 0/8 | 9.692% | 10.331% | n/a |
| relay | 8/8 | 8/8 | 10.024% | 10.412% | 141.0 |
| filtered hysteresis | 8/8 | 8/8 | 10.042% | 10.413% | 18.5 |
| cusp | 8/8 | 8/8 | 10.067% | 10.413% | 8.0 |

Compared with filtered hysteresis, the cusp controller reduced mean switching by 56.8% in reverse. The worst command margin improved by only 0.025 percentage points. A 50 ms transfer delay or withholding the first aircraft's offer caused the reverse test to fail. [Read the failure analysis and protocol](docs/experiments.md).

## License and provenance

The original source in this repository is released under [Apache-2.0](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the upstream references and excluded materials. No third-party CAD, firmware, mesh, or proprietary dataset is redistributed.

Contributions should preserve deterministic seeds, add an audit or a test for new behavior, and state whether a result is simulation-only. See [CONTRIBUTING.md](CONTRIBUTING.md).
