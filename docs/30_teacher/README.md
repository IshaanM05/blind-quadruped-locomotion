# The teacher: terrain, curriculum, randomization, asymmetric critic (Phase 2)

> **Status, 2026-12-23: done, except a second seed for the critic ablation (queued).** Code: `tasks/rough/`,
> `mdp/privileged.py`, `mdp/locomotion.py`. Every run has a row in `notes/experiment_log.md`.

**What.** A Go2 that walks over stairs, slopes, bumps and obstacles. It is a *teacher*: it sees the ground
through a height scan that a real, blind robot would not have. Phase 3 trains a student without that
sense to copy it.

**Result.** On terrain it had never been tested on, teacher v3 (3000 iterations) climbs 15.5–20 cm stairs 88.8% of
the time and succeeds in 98.2% of all trials. Isaac Lab's stock policy (1500 iterations) gets 0.8% and 83.6% there.

![Success going up stairs, by step height](stairs_by_height.png)

*The usual test terrain. 80 trials per point, so a point can be off by about 10 percentage points. Each line is one
training run.*

## How it is tested

`scripts/eval_terrain.py` puts 4000 robots on terrain not used in training: 5 types, 10 difficulty levels, 80
robots per combination. Each is told to walk straight ahead at 0.5–1.0 m/s. It succeeds if it gets 3.5 m
from its start within 12 s without its trunk touching the ground. Every policy gets the same terrain,
commands and physics.

| | v3, 3000 it. | v3, 1500 it. | v2, 1500 it. | v1, 1900 it. | Stock, 1500 it. |
|---|---|---|---|---|---|
| Up 15.5–20 cm stairs (n=240) | **92.9%** | 8.8% | 0% | 5.0% | 1.3% |
| Down 15.5–20 cm stairs (n=240) | **96.7%** | 82.1% | 86.7% | 90.8% | 96.3% |
| All terrain (n=4000) | **98.6%** | 90.5% | 56.0% | 89.2% | 83.7% |
| Velocity error (m/s) | **0.116** | 0.163 | 0.311 | 0.155 | 0.194 |

The 3000-iteration checkpoint was the best of nine tested on this terrain, which flatters it. So the final version was
tested once more on fresh terrain, with fixed physics and with the training randomization switched on:

| Fresh terrain | v3, fixed physics | v3, randomized | Stock, fixed | Stock, randomized |
|---|---|---|---|---|
| Up 15.5–20 cm stairs (n=240) | **88.8%** (84–92) | **88.3%** (84–92) | 0.8% | 0% |
| Up 18.5–20 cm stairs (n=80) | 82.5% | 77.5% | 0% | 0% |
| Down 15.5–20 cm stairs (n=240) | 94.6% | 97.5% | 96.7% | 97.9% |
| All terrain (n=4000) | **98.2%** | **98.3%** | 83.6% | 84.2% |

Brackets are 95% intervals. These are the numbers to quote.

## Pushes

![Survival after a sudden push](push_survival.png)

*Flat ground, 512 robots per point, a push in a random direction. v3 at 3000 iterations.*

v3 survives a 3 m/s push 87.3% of the time, against 68.6% for stock and 45.9% for v1. The hardest push in training was
1.41 m/s. By 4 m/s v3 is no better than stock (52.0% against 52.5%). Training longer did not improve this: v3
survived 3 m/s 92.2% of the time at iteration 1500 and 85.5% at 2400.

## Four things that went wrong, and what each one taught

**1. A wrong metric passed a teacher that could not climb.** v1 was accepted in September on a "tracking error"
of 0.123 m/s. That number averaged a running per-episode sum, so it was not an error in m/s, and nobody
had tested stairs separately. *Lesson: test the claim itself, here "climbs stairs", per terrain type.*

**2. The commands capped the curriculum.** The curriculum moves a robot to harder terrain when it gets far
enough from its start. v1 used Phase 1's commands, with random turning, so even a perfect walker went in
circles and was rarely promoted. Simulating that perfect walker (`evaluation.curriculum_ceiling`) gives a
mean level of 2.9 out of 9, against 5.8 with the heading commands used now. *Lesson: work out the best
possible score before reading a curve.*

**3. The robot learned to crawl.** With better commands, v2 shuffled along with its trunk 9 cm off the ground. That
earns the speed reward on easy ground but climbs almost no stairs (1.4% over all heights). Its *mean* terrain level still rose to
4.07, because slopes and down stairs carried the average. v3 adds one penalty, `low_body`, for a trunk below
28 cm. It is one-sided, so the policy still chooses its own posture. *Lesson: log the level per terrain type.*

**4. The policy fed on its own output.** v3's first long run crashed at about iteration 2445. The policy sees its
own last action, and nothing limited how large an action could be. The numbers went from normal to infinity
within 15 iterations. Actions are now capped at 10, which walking exceeds about once in 10,000 actions.
*Lesson: the error message named the action noise, but the first thing to jump was the value loss.*

## The curriculum at work

![Terrain level by type during training](levels_by_terrain.png)

*Continuing a run places robots back at random levels, which causes the two resets. The dashed line is a
simulated perfect walker under our commands.*

Robots start at random levels between 0 and 5. A robot that walks more than half a tile moves up. One that
covers less than half the distance it was told to moves down. One that beats the top level is sent to a random one.

- **Slopes and obstacles** are learned within about 600 iterations.
- **Up stairs** falls almost to zero first, then climbs for the next 2000 iterations. At iteration 1500 it was
  still rising steadily. Stopping there would have given 8.8% on the tall stairs instead of 92.9%.

## What the policy learns from

- **Terrain** (`ROUGH_TERRAIN_CFG`): five types in equal shares. Stairs up and down with 5–20 cm steps, random
  bumps of 2–10 cm, slopes of 5–25°, and obstacles of 5–15 cm.
- **Height scan**: 187 downward rays around the robot. The actor gets it with noise. It is what the student loses.
- **Randomized physics**: friction, trunk mass (−1 to +3 kg), motor gains (±20%), a push of up to 1 m/s per
  axis every 10–15 s, and sensor noise. Training on many versions of the physics makes one policy work across all
  of them, usually at some cost in the ideal case.
- **Asymmetric critic**: the critic also sees noiseless state, true friction, the last push and foot contacts. This is
  allowed because the critic only helps estimate how good a state is during training. Only the actor is deployed.

## Ablations

Both use v3's setup for 1500 iterations and are compared with v3 at 1500. The ablation runs have the action cap
and v3's first 1500 iterations did not; the cap made no difference to v3's test scores.

| | Up stairs, all heights | Up 15.5–20 cm | All terrain | Survives 3 m/s push |
|---|---|---|---|---|
| v3 at 1500 iterations | 66.8% | 8.8% | 90.5% | 92.2% |
| No curriculum: random difficulty from the start | 31.5% | 0% (of 240) | 83.3% | 77.0% |
| Symmetric critic: no extra information | 95.0% | 83.3% | 96.9% | 79.7% |

**The curriculum pays off almost entirely on the way up.** Without it the robot climbs 81–100% of
stairs up to 9.5 cm, 30% at 9.5–11 cm and none above 12.5 cm. On every other terrain it stays within 3 points of v3.
One seed each, so the size of the gap is uncertain, but it fell short of both runs that had a curriculum.
This run was paused at iteration 800 and continued from the checkpoint.

**The critic's extra information did not help here; the run without it climbed better.** That is the opposite of what I
expected, and one pair of runs cannot say why. Both runs climbed the same curriculum, with the symmetric one about 300
iterations ahead on up stairs by the end. Success on tall stairs rises steeply at that stage (v3 went from 8.8% to 76.7%
between iterations 1500 and 2400), so a modest lead turns into a large gap. The runs also differ in the action cap, which
only the ablations had. A second seed of both, each with the cap, is queued. Until then, the only safe reading is that this
project has no evidence that a privileged critic helps.

## Limits

- One training seed per policy. How soon a run stops crouching varies a lot between runs, so differences between
  versions are partly luck.
- v3 trained for longer than v1, v2 and stock.
- Everything here is simulation.
