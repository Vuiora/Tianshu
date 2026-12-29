# Third-party notices and provenance

The [Apache License 2.0](LICENSE) covers the Tianshu contributors’ original code, documentation, schematic geometry and simulation summaries. The [NOTICE](NOTICE) identifies this distribution. When redistributing it, include the license, retain applicable notices and mark modified files as required by Section 4.

## Simulation dependencies

Users install the packages separately. This repository ships no third-party runtime binaries or dependencies. Check the licenses in each installed distribution, including any bundled libraries.

| Dependency | Upstream license and source | Use |
| --- | --- | --- |
| NumPy | [BSD-3-Clause and bundled-library notices](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | Array operations and linear algebra |
| MuJoCo | [Apache-2.0](https://github.com/google-deepmind/mujoco/blob/main/LICENSE) | Rigid-body dynamics and simulated contacts |
| Python | [PSF license and history](https://docs.python.org/3/license.html) | Interpreter and standard library |

## Arm and hardware references

The six-axis arm study used the Dummy-B V2 / J23-BX2 configuration as a dimensional and kinematic reference. The original [Dummy-Robot project by 稚晖君 / peng-zhihui](https://github.com/peng-zhihui/Dummy-Robot) and related community designs have their own terms. The reference package credits 木子晓汶 for PCB work and the community for the V2 model. Its source materials include a GPLv3 license. Additional [video teaching material](https://www.bilibili.com/video/BV18x421Q7Td/) carries separate noncommercial terms.

Tianshu supplies its own [schematic arm](inputs/arm.xml) made of geometric primitives, joint axes and offsets, with [lumped masses](tianshu/world.py) and an independently modeled [gripper](tianshu/passive.py). No original drawings, CAD surfaces, meshes, PCB layouts, firmware, software libraries, tutorials, vendor packages or videos from those projects are included or relicensed. Obtain any such items directly from their respective authors and follow their license terms. The simulation does not grant any manufacturing or branding rights over external designs.

## U13 L2 R1 shop archive

The [CNC shop archive](manufacturing/L2-R1/README.md) is a separate collection. The six BX2 interface parts and two BX2-D profile specimens, their drawings, geometry and parameter sources retain GPL-3.0-only. The archive includes both license texts, source and modification histories under `03_许可与参数/BX2/` and `03_许可与参数/BX2-D/`. Retain the corresponding sources and notices when redistributing these materials. Apache-2.0 applies to the remaining original Tianshu materials as identified in the enclosed notices. The simulation wheel does not include this collection.

## Research references

The [order parameter overview](https://www.scholarpedia.org/article/Order_parameters) and [discussion of cusp dynamics](https://pmc.ncbi.nlm.nih.gov/articles/PMC9041743/) motivated the comparison in [synergy.py](tianshu/synergy.py). The model coefficients, numerical experiments and result figure are specific to this project. The articles are linked for reading only.
