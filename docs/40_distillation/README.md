# Distillation: from a teacher that sees to a student that remembers (Phase 3)

> **Status, 2026-12-23: first of seven students trained and tested; the rest are running.** Numbers are provisional
> until all of them have been tested on fresh terrain.
> Code: `algorithms/distill/`, `scripts/train_distill.py`, `scripts/probe_memory.py`, `scripts/plot_students.py`.

## The problem

The teacher reads a height map of the ground around it and its own exact speed. A real Go2 has neither. The student
gets only what the robot can measure: turning rate, tilt, the command, joint angles and speeds, and its last action
(45 numbers, with sensor noise). One such reading cannot tell a stair from flat ground. A few seconds of them might,
because by then the feet have touched the steps. So the student needs memory, and its memory has to stand in for the map.

## The students

All copy teacher v3 (3000 iterations) on the same terrain, spread evenly over all ten difficulty levels.

| Name | Who drives during training | What it learns to copy | Memory |
|---|---|---|---|
| `dagger_gru` | student (teacher hands over during the first 100 iterations) | teacher's action | GRU, 256 numbers |
| `bc_gru` | teacher, always | teacher's action | same |
| `dagger_mlp` | student | teacher's action | none |
| `rma_gru` | student | what the teacher *saw*, as its first layer encodes it | GRU, 256 numbers |
| `dagger_ssm` | student | teacher's action | state-space, 256 numbers |
| `blind_mlp`, `blind_gru` | student, learning by reward (PPO) | nothing: no teacher | none / GRU |

**Why the driver matters.** If the teacher always drives, the student only sees situations an expert gets into. Its
first small mistake takes it somewhere it has never been. With DAgger (Ross et al. 2011) the student drives and the
teacher labels the situations the student actually causes.

**The RMA-style student.** The teacher's first layer computes `W_seen x + W_hidden e + b`, where `e` is the speed and
height map. `e` affects the action only through `z = W_hidden e`. The student learns to guess `z` from its history,
and the rest of the teacher runs unchanged. In the original RMA (Kumar et al. 2021) the encoder for `z` is trained
along with the base policy. Using the teacher's own first layer means both methods share one teacher.
A test checks that a perfect guess gives exactly the teacher's action.

**The state-space student.** Its memory is 128 decaying oscillators (the linear recurrent unit of Orvieto et al. 2023),
with starting lifetimes from 0.04 to 10 s. It holds as many numbers as the GRU with 11,776 memory weights against 232,704.

## Tests

The Phase 2 terrain test (4000 robots, every terrain type and height) and push test, unchanged, so students can be
read against the teacher directly.

## Results so far

The student with memory (`dagger_gru`, 1000 iterations, 1h22m) against its teacher, on the usual test terrain:

| | Teacher | Student |
|---|---|---|
| Up stairs, 15.5–20 cm (n = 240) | 92.9% (89.0–95.5) | 82.9% (77.6–87.1) |
| Up stairs, 18.5–20 cm (n = 80) | 85% | 68% |
| Down stairs, 15.5–20 cm (n = 240) | 96.7% | 97.1% |
| All terrain (n = 4000) | 98.6% | 97.8% |
| Speed error, all terrain | 0.116 m/s | 0.128 m/s |
| Still standing after a 2 m/s push (n = 512) | 99.6% | 90.2% |
| Still standing after a 3 m/s push (n = 512) | 87.3% | 41.6% |

Brackets are 95% intervals. The teacher's checkpoint was chosen on this terrain, which flatters it: on fresh terrain it
climbed 88.8%. The student has not been tested there yet.

![Success on up stairs by step height](students_stairs.png)
![Share of robots still standing after a push](students_pushes.png)

- **The student climbs almost everything the teacher climbs, without seeing it.** It falls behind only on the tallest steps, above about 16 cm.
- **It is much easier to knock over.** Up to the hardest push seen in training (1.41 m/s) the two are level; beyond it
  the student falls away. The teacher is told its exact speed at the moment of the push and the student has to work it
  out. That is a guess at the cause; it has not been tested.
- **Whether memory is what makes this work is still open.** That needs the student without memory, which is queued.

## What does the memory know?

This is the part of the project that is not a reproduction. The students are never asked to describe the ground; they
only copy the teacher. `probe_memory.py` asks whether they ended up storing it anyway. It fits a linear readout from the
frozen memory to the true ground height at 187 points around the robot, its speed error and the friction, and scores it
on terrain columns the readout never saw.

- **Tilt and steps are scored separately.** On a slope the robot's own tilt gives the ground away, no memory needed. The
  first version of the probe mixed the two and could not tell a map from a tilt sensor, so its scores are not reported.
  Now the best-fitting plane is removed first, and only what is left (steps, bumps, edges) counts as a map.
- **Controls:** the same readout on the current sensor reading, on all readings of the last 0.5 s, and on an untrained
  memory of the same kind. Random memories already hold some history, so only the gain over that one was learned. Each
  terrain type gets its own readout, so knowing which terrain it is on earns nothing.
- **Error bars** come from resampling whole patches of ground, because robots on the same patch are not independent.
- **Behind against ahead, on irregular ground only.** Ground behind the robot has been walked on and ground ahead has
  not, so a real map should gain more behind. Stairs cannot show this: they repeat, so knowing the last step gives the
  next one (in a made-up test, a readout that knew only the steps behind predicted those ahead with R² = 0.998). Bumpy
  ground and scattered obstacles do not repeat, so the comparison is made there.
- **Closest work found so far:** SleepWalking (arXiv 2608.30883) trains a blind policy's memory to reconstruct
  the terrain, and REAL (arXiv 2603.17653) distils into a Mamba student that also uses vision. Neither a state-space
  student nor reading terrain from memory is new on its own. The open question is what appears without a
  reconstruction loss, and whether the kind of memory changes it. This was a short search, not a full review.

## Known limits, before any result

- One training seed per student.
- Blind RL gets 1500 iterations; the students also benefit from the teacher's 3000. If blind RL is still improving
  at 1500, the comparison needs a longer run.
- Gradients reach back 24 steps (0.48 s). The GRU can carry information for longer but is never directly taught to.
- Simulation only. A second simulator (MuJoCo) comes last.
