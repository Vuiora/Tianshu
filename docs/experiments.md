# Experiments and limits

## U12 baseline

U12 contains 80 archived cases. It compares automatic exchange, exchange off, a fixed role, one requester at a time, stress limits and ten off-axis directions. In the single-requester group, all six aircraft remain available to take load. The automatic and fixed axial groups both pass 16/16. [Per-case results](../results/u12/scorecard.csv) · [Interaction analysis](../results/u12/interactions.csv).

## U13 controller comparison

U13 contains 84 archived cases. Each controller is tested with the same seeds and eight positive plus eight negative X-axis disturbances.

- plain has no cooperative switching.
- relay uses a two-threshold relay.
- filtered adds a low-pass transition.
- cusp integrates a bounded dimensionless cusp normal form and records its macro state.
- limits13 changes timing, offer availability or integration step.
- angles13 rotates the 3 N disturbance through ten non-X-axis directions.

The nominal cusp group passes 16/16 at system level. The ten angle cases include the current failure boundary, including one connection-seat screen rejection. The archive is evidence for this reduced model and seed set only. It is not a reliability estimate.

## Reported quantities

- Command and response reserve are computed against the 23.444 N per-aircraft input.
- gap is the minimum modeled clearance in millimetres.
- drift is the modeled slip measure.
- peak_transfer_N and transfer_Ns describe cooperative exchange.
- switches counts sign changes in the macro allocation state.
- overall is the conjunction of recorded audit conditions and the independent eye screen.

Use the [U12](../results/u12/scorecard.csv) and [U13](../results/u13/scorecard13.csv) scorecards for exact values. In the per-case JSON files, `cmd_N` is four times the highest commanded rotor force. In the scorecard, `cmd_N` is the peak aircraft collective. To compute the command margin from the scorecard use `100 × (1 − 4 × max_cmd_rotor_N / 23.444)`. Apply the same formula to `max_rotor_N` for simulated response.

## Matched conditions

Default physics and control steps are 0.5 and 2 ms. Each U13 comparison pairs seeds 531–538 with eight post-installation impact directions at 45° intervals. The ±3 N disturbance acts on the part for about four seconds during transfer. The later impact applies 5 N for 0.30 s after release. Its magnitude integrates to 1.5 N·s. The 30 ms delay applies to load transfers only. The initial synthetic stereo estimate and final observation use separate samples.

The six local offers are cleared by one shared allocator. The controller conserves the sum of scalar thrust transfers but can change platform moments. Its modes are designed into the controller. The results establish performance for these coupled simulations only.

The reference environment used CPython 3.14.7, NumPy 2.5.3 and MuJoCo 4.2.0 on Windows. JSON input restores the flexibility matrix in column-major order to preserve the original floating-point reduction order. Contact dynamics can amplify rounding differences across solver builds. Reproduction reports verdict changes and maximum absolute differences in both margins and slip.

## Known failure boundaries

- The plain controller passes 8/8 positive axial cases and 0/8 negative axial cases.
- A 50 ms transfer delay fails the reverse axial condition in the limits set.
- Removing aircraft 1 from the offer set fails the reverse condition.
- All ten directions in angles13 exceed 1 mm of part slip. The 300° case also fails 17 connection-seat checks. Its simulated pitch reaches 118.09° against a 112° upper bound. [Seat report](../results/u13/eyes13.json).

The offline side-slip monitor uses a 0.45 N threshold selected using U12. It warned 15–25 ms before excessive slip in the ten U13 off-axis trials. It takes no corrective action. No out-of-sample reliability claim follows from these cases.

## Next validation steps

Before physical work, identify actual aircraft, battery, propeller, tether, balloon, frame, arm and controller part numbers. Re-identify mass, thrust, stiffness, delay, sensing noise and failure modes from bench data. Then run hardware-in-the-loop tests with props removed, tethered load tests, emergency-stop tests and an independent safety review. Do not infer a flight envelope from these files.
