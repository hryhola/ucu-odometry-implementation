"""Run directories and provenance for the standalone benchmarks."""

import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

from vo.cli import environment, git_state, save_json


def start_run(name, **settings):
    """Keep previous runs and return the environment fields for the CSV."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path("data/results") / name / stamp
    out.mkdir(parents=True)
    git = git_state()
    (out / "code.diff").write_text(git.pop("diff"))
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        model = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                               capture_output=True, text=True, check=False)
        cpu = model.stdout.strip() or cpu
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    info = dict(**environment(), **git, cpu=cpu, blas=blas.get("name", "unknown"),
                cv_threads=cv2.getNumThreads(), torch_threads=torch.get_num_threads())
    limits = {k: os.environ.get(k) for k in
              ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    save_json(out / "config.json", dict(command=sys.argv, settings=settings,
                                        environment=info, thread_limits=limits))
    return out, info
