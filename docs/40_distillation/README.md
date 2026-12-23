# Distillation: from a teacher that sees to a student that remembers (Phase 3)

> **Status, 2026-12-23: three of eleven students trained and tested; the rest are running.** Numbers are
> provisional until all of them have been tested on fresh terrain.
> Code: `algorithms/distill/`, `scripts/train_distill.py`, `scripts/probe_memory.py`, `scripts/plot_students.py`.

## The problem

The teacher reads a height map of the ground around it and its own exact speed. A real Go2 has neither. The student
gets only what the robot can measure: turning rate, tilt, the command, joint angles and speeds, and its last action
(45 numbers, with sensor noise). The usual argument is that one such reading cannot tell a stair from flat ground,
while a few seconds of them can, because by then the feet have touched the steps. So the student should need memory, and
its memory should stand in for the map. The results below test both halves of that argument.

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
| `dagger_mlp_nolast`, `dagger_gru_nolast` | student | teacher's action, without seeing its own last one | none / GRU |
| `dagger_mlp_seed43`, `dagger_gru_seed43` | student | teacher's action; second training seed | none / GRU |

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

Three students with the same training time (1000 iterations, about 1h20m), on the usual test terrain:

| | Teacher | With memory (`dagger_gru`) | Without memory (`dagger_mlp`) | Memory, but only watched (`bc_gru`) |
|---|---|---|---|---|
| Up stairs, 15.5–20 cm (n = 240) | 92.9% (89.0–95.5) | 82.9% (77.6–87.1) | 80.0% (74.5–84.6) | 0.4% (0.1–2.3) |
| Up stairs, 18.5–20 cm (n = 80) | 85% | 68% | 68% | 0% |
| Down stairs, 15.5–20 cm (n = 240) | 96.7% | 97.1% (94.1–98.6) | 94.2% (90.4–96.5) | 52.9% |
| All terrain (n = 4000) | 98.6% | 97.8% (97.2–98.2) | 97.5% (96.9–97.9) | 23.8% |
| Falls, all terrain | 0.3% | 0.4% | 0.6% | 74.1% |
| Speed error, all terrain | 0.116 m/s | 0.128 m/s | 0.155 m/s | 0.553 m/s |
| Still standing after a 2 m/s push (n = 512) | 99.6% | 90.2% (87.4–92.5) | 80.9% (77.2–84.0) | 12.7% |
| Still standing after a 3 m/s push (n = 512) | 87.3% | 41.6% (37.4–45.9) | 31.4% (27.6–35.6) | 6.4% |

Brackets are 95% intervals over robots; they do not cover the luck of a training run. The teacher's checkpoint was chosen
on this terrain, which flatters it: on fresh terrain it climbed 88.8%. The students have not been tested there yet.

![Success on up stairs by step height](students_stairs.png)
![Share of robots still standing after a push](students_pushes.png)

- **Both students that drove climb almost everything the teacher climbs, without seeing it.** They fall behind only on
  the tallest steps, above about 16 cm.
- **In these runs, climbing hardly needs memory.** On stairs, up or down, and over all terrain the two are too close to
  tell apart. **Earlier work found the opposite**, so this needs checking before it counts (next section).
- **Memory helps with speed and with pushes.** Without it the speed error grows from 0.128 to 0.155 m/s, and fewer robots
  survive a hard push: about 10 points fewer at 2, 2.5 and 3 m/s. This fits what the memory turns out to hold ("What does
  the memory know?" below): the robot's speed.
- **The students are much easier to knock over than the teacher.** Up to about the hardest push seen in
  training (1.41 m/s) they are nearly level; beyond it the students fall away. The teacher is told its exact speed at
  the moment of the push and a student has to work it out. That is a guess at the cause; it has not been tested.
- **Who drives during training decides everything.** The student that only watched copied the teacher more closely in
  training (error 0.02 against 0.09) and is useless on its own: it falls within 5 s on flat ground without a push. Its
  first small mistakes lead to situations the teacher never got into, where it was never told what to do.

![Distance between student's and teacher's action over time](who_drives.png)

The figure shows this directly (2000 robots, test terrain). While the teacher drives, the student that only watched is
the better copier. Once it drives itself, its error grows more than tenfold within 2 s and only 14% of robots are still
standing after 6 s. The student that practised stays close to the teacher either way, and 99.6% are standing.

## Does climbing need memory? An open disagreement

Lee et al. 2020, the paper this project follows, compared students with short and long memory and found that longer
memory handles higher steps and holds a line better under a steady sideways push. Siekmann et al. 2021 found the same for
a two-legged robot on stairs: a network with memory climbed well, one without did not. The runs here agree about pushes
and disagree about steps.

A likely reason is what one reading contains. Here it includes the student's own last action. Next to the joint angles,
that shows where a leg was sent but did not get, which is a sign that the foot hit something. The students in Lee et al. do not
get their previous foot targets, and Siekmann et al. list no previous actions either. So part of what memory did for them may
come for free here. That is a guess until these runs finish:

1. The same pair without the last action. If the guess is right, the student without memory should now fail on tall steps
   and the one with memory should not.
2. A second training seed of both original students.
3. A larger test: 4000 robots on tall up stairs alone, on two unseen terrains. The 240 robots above cannot resolve a
   difference of a few points.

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
  next one (in a made-up test, a readout that knew only the steps behind predicted those ahead with R² = 0.998).
  Scattered obstacles, 0.4–1 m wide, are the fair test. Bumpy ground does not repeat either, but its bumps are random
  every 10 cm, so even a perfect memory would know only the few spots the feet touched.

**First result, provisional: the memory is more a speedometer than a map** (`dagger_gru`; 1 = perfect, 0 = no better
than the average).

![What a linear readout finds in the student's memory](memory_contents.png)

| R² of the readout | Memory | Last 0.5 s of readings | Untrained memory |
|---|---|---|---|
| How far forward speed is off the command | **0.83** | 0.56 | 0.62 |
| Up stairs, steps behind | 0.16 | 0.15 | 0.10 |
| Up stairs, steps ahead | 0.12 | 0.11 | 0.08 |
| Obstacles, ground behind | 0.05 | 0.06 | 0.02 |
| Obstacles, ground ahead | 0.00 | −0.01 | −0.02 |
| Bumpy ground, behind or ahead | 0.00 | 0.00 | 0.00 |

- Training taught the memory to work out how fast the robot is moving, which no sensor reports.
- It holds a little about steps, but hardly more than the last half second of readings already gives away. On obstacles,
  the fair test for a map, it holds slightly less than those readings do.
- So the student climbs 83% of tall stairs without a map that this readout can find. That does not prove there is none:
  a map could be stored in a form a linear readout misses.
- **A small neural network as the readout finds no map either.** For up stairs and obstacles its score for the memory
  cannot be told apart from its score for the last half second (steps behind 0.16 against 0.15, obstacles behind 0.03
  against 0.03). On down stairs and slopes the memory holds a little more, by 0.02 to 0.05. The check is weaker
  on obstacles, where the network had too little data and scored below the linear readout.
- The student without memory points the same way: it cannot store a map at all, and climbs about as well.

**Closest work found so far.** SleepWalking (arXiv 2608.30883) trains a blind policy's memory to reconstruct
the terrain, and REAL (arXiv 2603.17653) distils into a Mamba student that also uses vision. Neither a state-space
student nor reading terrain from memory is new on its own. BARK (arXiv 2612.37229) reads contacts, tilt and ground
height out of a blind quadruped's frozen features, but trained them with a terrain-height loss. A humanoid paper on terrain
memory (arXiv 2612.02168) also trains its memory on the true terrain, and finds it matters for stairs (72% against 38% on
17.5 cm). The open question is what appears without such a loss, and whether the kind of memory changes it. Seven papers
in all, some read only in part; not a full review.

## Known limits

- One training seed per student so far; the two main ones get a second.
- Blind RL gets 1500 iterations; the students also benefit from the teacher's 3000. If blind RL is still improving
  at 1500, the comparison needs a longer run.
- Gradients reach back 24 steps (0.48 s). The GRU can carry information for longer but is never directly taught to.
- Simulation only. A second simulator (MuJoCo) comes last.
