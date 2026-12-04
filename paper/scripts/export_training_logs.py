"""Export the logged training/evaluation curves used by the paper's figures.

Reads the Hugging Face ``trainer_state.json`` of the final 10-epoch run and the
TensorBoard event file of the earlier 3-epoch run, and writes small CSV files
to ``paper/figures/data/`` that pgfplots reads directly.

Run from the repository root (the artifact folders are git-ignored, so this
only works on a machine that still has them):

    python paper/scripts/export_training_logs.py
"""

import csv
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "paper", "figures", "data")

TEN_EPOCH_STATE = os.path.join(ROOT, "results", "checkpoint-81570", "trainer_state.json")
# TensorBoard log of the separate 3-epoch run (full data, linear LR decay over 3 epochs).
THREE_EPOCH_EVENTS = os.path.join(ROOT, "results", "logs", "events.out.tfevents.1752552667.*")


def write_csv(name, header, rows):
    path = os.path.join(OUT, name)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def export_ten_epoch_run():
    with open(TEN_EPOCH_STATE) as fh:
        history = json.load(fh)["log_history"]

    train = [h for h in history if "loss" in h and "eval_loss" not in h]
    write_csv(
        "train_loss_10ep.csv",
        ["step", "epoch", "loss"],
        [[h["step"], f"{h['epoch']:.4f}", f"{h['loss']:.4f}"] for h in train],
    )

    evals = [h for h in history if "eval_loss" in h]
    write_csv(
        "eval_10ep.csv",
        ["epoch", "loss", "f1", "exact", "hasans_f1", "noans_f1", "best_f1", "best_f1_thresh"],
        [
            [
                int(round(h["epoch"])),
                f"{h['eval_loss']:.4f}",
                f"{h['eval_f1']:.4f}",
                f"{h['eval_exact']:.4f}",
                f"{h['eval_HasAns_f1']:.4f}",
                f"{h['eval_NoAns_f1']:.4f}",
                f"{h['eval_best_f1']:.4f}",
                f"{h['eval_best_f1_thresh']:.4f}",
            ]
            for h in evals
        ],
    )


def export_three_epoch_run():
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    path = glob.glob(THREE_EPOCH_EVENTS)[0]
    acc = EventAccumulator(path, size_guidance={"scalars": 0})
    acc.Reload()
    tags = {
        "loss": "eval/loss",
        "f1": "eval/f1",
        "hasans_f1": "eval/HasAns_f1",
        "noans_f1": "eval/NoAns_f1",
        "best_f1": "eval/best_f1",
    }
    series = {k: [e.value for e in acc.Scalars(t)] for k, t in tags.items()}
    rows = [
        [epoch + 1] + [f"{series[k][epoch]:.4f}" for k in tags]
        for epoch in range(len(series["f1"]))
    ]
    write_csv("eval_3ep.csv", ["epoch"] + list(tags), rows)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    export_ten_epoch_run()
    export_three_epoch_run()
