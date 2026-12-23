# Handoff: start here in a new session

Blind quadruped locomotion (Unitree Go2) by teacher-student distillation in Isaac Lab, following the
16-week guide at `/home/ishaan/Desktop/IsaacLab-Proj/isaaclab_quadruped_rl_guide.md`. Results live in
`notes/experiment_log.md` (one row per run); this file only says where things stand and what is next.

## Where things stand (2026-12-23)

- **Phases 0, 0.5, 1**: done. Phase 1's logged "eval" errors used a wrong metric (see the correction
  at the top of the experiment log); re-measuring them is on the list below.
- **Phase 2, rough-terrain teacher: gate passed on 2026-12-23** by teacher v3 at iteration 2400. On terrain
  it had never been tested on it climbs 15.5-20 cm stairs 69.6% of the time (n=240) and succeeds in 96.8% of
  all trials (n=4000). The tallest steps (18.5-20 cm) are the weak spot at 54%. How it got there:
  - v1 (September) was logged as a pass by mistake. Its commands made robots walk in circles, which capped
    the terrain curriculum. Fixed in `RoughCommandsCfg`.
  - v2 (that fix only) learned to crawl. v3 adds the `low_body` penalty and walks upright.
  - v3 needed more than 1500 iterations: 8.8% on the tall up stairs at 1499, 76.7% at 2400 (usual terrain).
  - That run crashed at about 2445 because actions were unbounded. `ACTION_LIMIT` now caps them everywhere.
  - Running now, in one queue: v3 from 2400 to 3000 (`teacher_v3_ext2`), then both ablations
    (`ablation_no_curriculum`, `ablation_symmetric_critic`). Check `logs/console/*.status`; test results go
    to `results/terrain_eval_<name>_nominal.json`.
- **Phase 3, distillation**: code written and tested (`algorithms/distill/`, `scripts/train_distill.py`),
  no real run yet. It now has a teacher worth copying.

## Next steps, in order

1. Choose the teacher: v3 at 2400 or a later checkpoint from `teacher_v3_ext2`. Confirm the choice on fresh terrain
   (`--terrain-seed`), because picking the best of several checkpoints on one terrain flatters it.
2. Ablations on v3's config: `-NoCurriculum-v0` and `-SymmetricCritic-v0`, 1500 iterations each, compared with v3
   at iteration 1499 (not with the longer run).
3. `eval_push.py` for all policies; videos per terrain type; fill in `docs/30_teacher/README.md`.
4. Re-measure the Phase 1 flat policy with the corrected `play_policy.py`.
5. Phase 3, in this agreed order: DAgger GRU student, behaviour cloning, no-memory student, blind RL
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

Checkpoints: **v3 at 2400** `logs/rsl_rl/quadruped_distill_rough_go2/2026-12-23_07-39-18_teacher_v3_ext/model_2400.pt`;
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
