"""Is a map hidden in the memory where a linear readout cannot find it?

Repeats probe_memory.py's test with a small neural network as the readout, on the rows that script
saved. No Isaac Sim needed; a few minutes per policy on a GPU.

    python -u scripts/probe_nonlinear.py dagger_gru bc_gru
"""

import argparse
import json
from pathlib import Path

import torch
from quadruped_distill.evaluation import bootstrap_r2, mlp_predict, r_squared, ridge_predict

READOUTS = ("memory", "recent", "untrained", "reading")
SCALARS = 7  # targets before the 187 ground heights, see probe_memory.py


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--rows", type=Path, default=Path("logs/probe_rows"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for name in args.names:
        rows = torch.load(args.rows / f"{name}.pt", map_location=args.device, weights_only=False)
        y, column, tile = rows["truth"].double(), rows["column"], rows["tile"]
        behind, ahead = rows["rays"][:, 0] < -0.25, rows["rays"][:, 0] > 0.25
        result = {}
        print(f"\n===== {name} | R2 with a linear -> network readout", flush=True)
        for i, kind in [(None, "all"), *enumerate(rows["kinds"])]:
            use = torch.ones_like(tile, dtype=torch.bool) if i is None else column // 4 == i
            target, fold = y[use], column[use] % 4
            line, entry, network = f"{kind:20s}", {}, {}
            for k in READOUTS:
                x = rows[k][use].float()
                predictions = {
                    "linear": ridge_predict(x, target, fold),
                    "network": mlp_predict(x, target, fold),
                }
                network[k] = predictions["network"][:, SCALARS:]
                entry[k] = {}
                for form, p in predictions.items():
                    ground, guess = target[:, SCALARS:], p[:, SCALARS:]
                    entry[k][form] = {
                        "speed_error_x": r_squared(target[:, 2:3], p[:, 2:3]).item(),
                        "behind": r_squared(ground[:, behind], guess[:, behind], True).item(),
                        "ahead": r_squared(ground[:, ahead], guess[:, ahead], True).item(),
                    }
                a, b = entry[k]["linear"], entry[k]["network"]
                line += f" | {k} behind {a['behind']:.3f} -> {b['behind']:.3f}"
                line += f" ahead {a['ahead']:.3f} -> {b['ahead']:.3f}"
            for region, points in (("behind", behind), ("ahead", ahead)):
                draws = bootstrap_r2(
                    target[:, SCALARS:][:, points],
                    {k: p[:, points] for k, p in network.items()},
                    tile[use],
                )
                for k in READOUTS[1:]:
                    gain = (draws["memory"] - draws[k]).quantile(
                        torch.tensor([0.025, 0.975]).to(draws[k])
                    )
                    entry[k][f"network_memory_gain_{region}_ci95"] = gain.tolist()
            result[kind] = entry
            print(line, flush=True)
        out = Path("results") / f"probe_nonlinear_{name}.json"
        out.write_text(json.dumps(result, indent=1))
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
