# Handoff: start here in a new session

Blind quadruped locomotion (Unitree Go2) by teacher-student distillation in Isaac Lab, following the
16-week guide at `/home/ishaan/Desktop/IsaacLab-Proj/isaaclab_quadruped_rl_guide.md`. Results live in
`notes/experiment_log.md` (one row per run); this file only says where things stand and what is next.

## Where things stand (2026-12-23)

- **Phases 0, 0.5, 1**: done. The flat policy tracks to 0.058 m/s, but 6.6% of robots fall within 20 s (re-measured 2026-12-23).
- **Phase 2, rough-terrain teacher: done.** On terrain never used to pick the checkpoint, teacher v3 (3000 iterations) climbs
  15.5-20 cm stairs 88.8% of the time and succeeds in 98.2% of all trials (stock: 0.8% and 83.6%). Report: `docs/30_teacher/README.md`.
  - Open question: removing the critic's extra information gave a *better* run. A second seed of both versions is queued.
- **Phase 3, distillation: training since 19:05 on 2026-12-23.** The first blind student (`dagger_gru`) climbs 15.5-20 cm stairs
  82.9% of the time against the teacher's 92.9% on the same terrain, but survives a 3 m/s push only 41.6% of the time against
  87.3%. The student that only watched the teacher (`bc_gru`) fails: 23.8% over all terrain.
  - **Without memory (`dagger_mlp`) it climbs about as well**: 80.0%, within the error bars. Memory helps with speed error
    (0.128 against 0.155 m/s) and pushes (90.2 against 80.9% at 2 m/s). The memory probe agrees: it holds the robot's
    speed, and neither a linear nor a network readout finds a map.
  - **This disagrees with Lee et al. 2020 and Siekmann et al. 2021** (memory helps with steps). Suspected reason: our
    students see their own last action. Being tested by `dagger_*_nolast` (last action hidden), `dagger_*_seed43`, and
    4000 robots on tall stairs (`eval_terrain.py --tall-up-stairs`). Do not claim it before those are in.
  - Order: `blind_mlp`, the two `nolast`, the two `seed43`, `rma_gru`, `dagger_ssm`, `blind_gru`, fresh-terrain test of
    all students (quote those numbers), tall-stairs test, then the two second seeds for the critic ablation.
  - Progress: `logs/console/phase3_queue.log`. Restarting `study/prep/paused_queue/phase3.sh` (local) skips finished
    runs. Design: `docs/40_distillation/README.md`.

## Next steps, in order

1. As runs finish, fill the comparison table and the memory-probe result into `docs/40_distillation/README.md`, and redraw
   its figures with `scripts/plot_students.py`.
2. Settle the critic ablation in `docs/30_teacher/README.md` with the second seeds.
3. MuJoCo sim-to-sim with the best student.

## Commands

Always `source ../activate_isaaclab.sh` first, in the same shell call. Use `python -u`:
`simulation_app.close()` drops buffered output.

```bash
scripts/run_training.sh NAME TASK --num_envs 4096 --max_iterations 1500   # detached; status in logs/console/NAME.status
python -u scripts/eval_terrain.py --policy NAME=CKPT --out results/X.json # success per terrain type and level
python -u scripts/eval_push.py --policy NAME=CKPT --out results/Y.json    # survival vs push strength
python -u scripts/train_distill.py --teacher CKPT --name NAME             # Phase 3
```

Checkpoints: **teacher v3** `logs/rsl_rl/quadruped_distill_rough_go2/2026-12-23_09-17-15_teacher_v3_ext2/model_2999.pt`;
v3 at 1499 `logs/rsl_rl/quadruped_distill_rough_go2/2026-12-23_05-19-34_teacher_v3/model_1499.pt`; v1
`logs/rsl_rl/quadruped_distill_rough_go2/2026-09-22_10-54-27/model_1900.pt`; stock
`../IsaacLab/logs/rsl_rl/unitree_go2_rough/2026-09-20_10-26-29/model_1499.pt`.

## Traps already hit

- Isaac Lab's `error_vel_xy` is a running sum per episode, not a mean error in m/s.
- A curriculum level means little without its ceiling: check `evaluation.curriculum_ceiling` whenever
  commands or episode length change.
- Mean terrain level can rise while one terrain type stays at zero. Read `Curriculum/terrain_levels/<type>`.
- Without `low_body`, every rough policy first learned a deep crouch that cannot climb. Stock left it by iteration
  1000, v1 between 1200 and 1600, v2 never did in 1500. Check trunk height, not only reward.
- Going *down* stairs is easy and going *up* is hard. An average over "stairs" hides that.
- 4096 envs on rough terrain need `gpu_max_rigid_patch_count = 10 * 2**15`, or PhysX drops contacts.
- One run hung in September (process alive, GPU idle). Cause unknown. `run_training.sh` now blocks
  sleep and kills a run that prints nothing for 10 minutes.
- The error "normal expects all elements of std >= 0" was not about the noise. Look back in the log for the first
  jump in value loss and the reward term that jumped with it.
- `--resume` takes no value; `max_iterations` counts *additional* iterations, checkpoints go to a new folder, and
  terrain levels restart from random.
- A 1500-iteration rough run takes 2.3-2.8 h on the RTX 4080 Laptop.

## Conventions

- Stock tasks are baselines only. Rewards, curriculum and randomization are our own composition.
- Every policy is judged by the same script, terrain, commands and physics, with sample sizes.
- Before pushing: `ruff format . && ruff check . && pytest -q`, with the ruff version pinned in `pyproject.toml`.
  CI checks formatting *before* tests, so one unformatted file means the tests never run.
- Smoke-test every new config small before a long run. Keep 1500 iterations for headline runs.
- Log runs in `notes/experiment_log.md` and sessions in `../docs/WORKLOG.md` (outside this repo).
- `study/` is private and gitignored. Never push it.
