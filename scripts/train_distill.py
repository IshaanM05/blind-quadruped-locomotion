"""Phase 3: distil the privileged teacher into a blind student (own loop, not rsl_rl's).

    python -u scripts/train_distill.py --teacher /path/model_1499.pt --name dagger_gru
    ... --mode bc         teacher drives throughout (behaviour cloning)
    ... --mode rma        frozen teacher + a GRU that guesses what the teacher saw
    ... --memory ssm      linear state-space memory instead of the GRU
    ... --no-memory       plain MLP student: is the GRU doing real work?
    ... --hide-last-action   the student cannot see what it just told its legs to do

Writes logs/distill/<time>_<name>/ with student_*.pt, config.json and TensorBoard curves.
"""

import argparse
import copy
import json
import time
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--teacher", required=True)
parser.add_argument("--name", required=True)
parser.add_argument("--mode", choices=["dagger", "bc", "rma"], default="dagger")
parser.add_argument("--no-memory", action="store_true")
parser.add_argument("--memory", choices=["gru", "ssm"], default="gru")
parser.add_argument("--hide-last-action", action="store_true", help="not with --mode rma")
parser.add_argument("--iterations", type=int, default=1000)
parser.add_argument(
    "--warmup", type=int, default=100, help="iterations over which the teacher hands over (DAgger)"
)
parser.add_argument("--num-envs", type=int, default=4096)
parser.add_argument(
    "--steps", type=int, default=24, help="window length = truncation of backprop through time"
)
parser.add_argument("--lr", type=float, default=1e-3, help="decays linearly to a tenth of this")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--sim-device", default="cuda", help="cpu is only for smoke tests")
parser.add_argument("--log-root", type=Path, default=Path("logs/distill"))
args = parser.parse_args()
if args.hide_last_action and args.mode == "rma":
    parser.error("--hide-last-action needs a student that outputs actions")
simulation_app = AppLauncher(headless=True, device=args.sim_device).app

import gymnasium as gym  # noqa: E402
import quadruped_distill.tasks  # noqa: E402,F401  (registers the gym IDs)
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from quadruped_distill.algorithms.distill import (  # noqa: E402
    ACTION_LIMIT,
    AdaptedTeacher,
    Student,
    Window,
    load_policy,
    teacher_share,
    update,
)
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

TASK = "QuadrupedDistill-Rough-Go2-Distill-v0"


def main() -> None:
    cfg = parse_env_cfg(TASK, device=args.sim_device, num_envs=args.num_envs)
    cfg.seed = args.seed
    env = gym.make(TASK, cfg=cfg).unwrapped
    n, device = env.num_envs, env.device
    teacher = load_policy(args.teacher, device)
    if teacher.group != "policy":
        raise ValueError("--teacher must be a privileged policy, not a student")

    obs = env.reset()[0]
    env.episode_length_buf = torch.randint_like(
        env.episode_length_buf, int(env.max_episode_length)
    )  # desynchronise
    obs_dim, act_dim = obs["student"].shape[1], env.action_manager.total_action_dim
    if args.mode == "rma":
        student = AdaptedTeacher(obs_dim, copy.deepcopy(teacher.net.actor))
    elif args.no_memory:
        student = Student(
            obs_dim, act_dim, 0, (512, 256, 128), hide_last_action=args.hide_last_action
        )
    else:
        student = Student(
            obs_dim, act_dim, kind=args.memory, hide_last_action=args.hide_last_action
        )
    student.to(device)
    optimizer = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=args.lr)
    schedule = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.1, args.iterations)
    label_dim = student.actor[-1].out_features
    window = Window(args.steps, n, obs_dim, label_dim, device)

    run = args.log_root / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{args.name}"
    run.mkdir(parents=True)
    (run / "config.json").write_text(
        json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1)
    )
    writer = SummaryWriter(str(run))

    def save(iteration: int) -> None:
        torch.save(
            {"model_state_dict": student.state_dict(), "iter": iteration},
            run / f"student_{iteration}.pt",
        )

    start = torch.ones(n, dtype=torch.bool, device=device)
    state = student.initial_state(n, device)
    for it in range(args.iterations):
        tic = time.time()
        share = teacher_share(it, args.warmup, args.mode)
        teacher_drives = torch.rand(n, device=device) < share
        first_state, falls = state, 0
        with torch.no_grad():
            for t in range(args.steps):
                expert = teacher(obs)
                window.start[t], window.obs[t] = start, obs["student"]
                window.label[t] = student.target(obs["policy"], expert)
                action, state = student.step(window.obs[t], state * (~start).unsqueeze(-1))
                obs, _, terminated, truncated, _ = env.step(
                    torch.where(teacher_drives.unsqueeze(-1), expert, action).clamp(
                        -ACTION_LIMIT, ACTION_LIMIT
                    )
                )
                start = terminated | truncated
                falls += int(terminated.sum())
        loss = update(student, optimizer, window, first_state)
        schedule.step()

        falls_per_1000s = 1000 * falls / (n * args.steps * env.step_dt)
        writer.add_scalar("distill/loss", loss, it)
        writer.add_scalar("distill/falls_per_1000s", falls_per_1000s, it)
        writer.add_scalar("distill/teacher_share", share, it)
        print(
            f"Learning iteration {it}/{args.iterations}  mse {loss:.4f}  falls/1000s {falls_per_1000s:.1f}  "
            f"teacher drives {share:.0%}  {time.time() - tic:.1f}s",
            flush=True,
        )
        if it % 100 == 0:
            save(it)
    save(args.iterations)
    writer.close()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
