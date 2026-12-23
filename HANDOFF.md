# Handoff: start here in a new session

Blind quadruped locomotion (Unitree Go2) by teacher-student distillation in Isaac Lab, following the
16-week guide at `/home/ishaan/Desktop/IsaacLab-Proj/isaaclab_quadruped_rl_guide.md`. Results live in
`notes/experiment_log.md` (one row per run); this file only says where things stand and what is next.

## Where things stand (2026-12-23)

- **Phases 0, 0.5, 1**: done. Phase 1's logged "eval" errors used a wrong metric (see the correction
  at the top of the experiment log); re-measuring them is on the list below.
- **Phase 2, rough-terrain teacher: gate passed on 2026-12-23.** Teacher v3 at 3000 iterations climbs 15.5-20 cm
  stairs 92.9% of the time and succeeds in 98.6% of all trials (stock: 1.3% and 83.7%). The full story, figures
  and limits are in `docs/30_teacher/README.md`.
  - Running since 15:20 on 2026-12-23: `ablation_no_curriculum` (from checkpoint 800), then `ablation_symmetric_critic`,
    then the final tests: v3 and stock on fresh terrain (`terrain_eval_final_fresh_*.json`), pushes (`push_eval_final.json`),
    the Phase 1 flat policy re-measured, and videos in `media/`. Progress: `logs/console/resume_queue.log`.
- **Phase 3, distillation**: code written and tested for all students, plus a probe of what their memory holds. Design:
  `docs/40_distillation/README.md`. The seven runs start by themselves after the Phase 2 queue; progress in
  `logs/console/phase3_queue.log`. Restarting `study/prep/paused_queue/phase3.sh` (local) skips finished runs.

## Next steps, in order

1. Fill the ablation table, the fresh-terrain result and the push figure into `docs/30_teacher/README.md`
   (`python scripts/plot_teacher.py --export-curves` redraws the figures).
2. Correct the Phase 1 numbers with the re-measured flat policy.
3. Phase 3, in this agreed order: DAgger GRU student, behaviour cloning, no-memory student, blind RL
   (`-Blind-v0`, `-BlindGRU-v0`); then an RMA-style adaptation module; then a state-space or attention
   student against the GRU; MuJoCo sim-to-sim last.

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
