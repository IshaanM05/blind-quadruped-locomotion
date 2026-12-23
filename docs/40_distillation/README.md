# Distillation: from a teacher that sees to a student that remembers (Phase 3)

> **Status, 2026-12-23: code finished and tested, no student trained yet.** Runs are queued behind the Phase 2
> ablations. There are no results on this page until they exist.
> Code: `algorithms/distill/`, `scripts/train_distill.py`, `scripts/probe_memory.py`.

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

## What does the memory know?

This is the part of the project that is not a reproduction. The students are never asked to describe the ground; they
only copy the teacher. `probe_memory.py` asks whether they ended up storing it anyway. It fits a linear readout from the
frozen memory to the true ground height at 187 points around the robot, its speed error and the friction, and scores it
on terrain columns the readout never saw.

- **Controls:** the same readout on the current sensor reading alone, and on an untrained memory of the same kind.
  Random memories already hold some history, so only the gain over that one was learned.
- **What to expect:** ground behind the robot has been walked on and ground ahead has not. A real memory of the terrain
  should score higher behind.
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
