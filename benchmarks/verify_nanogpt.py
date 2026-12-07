"""Exercise the pinned upstream train.py, including its own batching, evaluation and optimizer."""

import json
import math
import os
import pickle
import runpy
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook


def main():
    root = Path.cwd()
    sys.path.insert(0, str(root))
    torch.set_num_threads(1)
    # This workload explicitly uses nanoGPT's single-process path.
    os.environ.pop("RANK", None)
    snapshots = []
    deltas = []

    def before(optimizer, args, kwargs):
        snapshots.append(
            [(p, p.detach().clone()) for group in optimizer.param_groups for p in group["params"]]
        )

    def after(optimizer, args, kwargs):
        deltas.append(max((p.detach() - old).abs().max().item() for p, old in snapshots[-1]))

    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        rng = np.random.default_rng(1234)
        for split in ("train", "val"):
            rng.integers(0, 32, 192, dtype=np.uint16).tofile(folder / (split + ".bin"))
        with (folder / "meta.pkl").open("wb") as stream:
            pickle.dump({"vocab_size": 32}, stream)
        sys.argv = [
            "train.py",
            f"--dataset={folder}",
            f"--out_dir={folder / 'out'}",
            "--compile=False",
            "--batch_size=2",
            "--block_size=8",
            "--n_layer=1",
            "--n_head=2",
            "--n_embd=16",
            "--gradient_accumulation_steps=1",
            "--max_iters=0",
            "--eval_iters=2",
            "--decay_lr=False",
            "--learning_rate=0.002",
            "--dropout=0.0",
        ]
        with register_optimizer_step_pre_hook(before), register_optimizer_step_post_hook(after):
            state = runpy.run_path(str(root / "train.py"), run_name="__main__")
    loss = state["loss"].detach().item()
    assert len(deltas) == 1 and math.isfinite(loss) and math.isfinite(deltas[0]) and deltas[0] > 0
    assert state["device_type"] == "npu" and state["backend"] == "hccl" and state["iter_num"] == 1
    assert state["ptdtype"] == torch.bfloat16
    metrics = {
        "loss": loss,
        "max_parameter_delta": deltas[0],
        "steps": len(deltas),
        "device_type": state["device_type"],
        "amp_dtype": str(state["ptdtype"]),
        "train_eval_loss": float(state["losses"]["train"]),
        "val_eval_loss": float(state["losses"]["val"]),
    }
    print("NPU_PORT_METRICS " + json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
