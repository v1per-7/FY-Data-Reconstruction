"""Batch-boundary GPU protection. No monitoring files are written."""

import subprocess
import time

import torch

B2_MEMORY_FRACTION = 0.46
STRATEGY_MEMORY_FRACTION = 0.55
SEEDS = [20261026, 20261027, 20261028]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def configure_device(memory_fraction):
    """Apply the device policy at the start of an experiment."""
    torch.set_num_threads(2)
    if DEVICE == "cuda":
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False


class InMemoryThermalGuard:
    """Pause at batch boundaries if the GPU is hot; never writes telemetry."""

    def __init__(self, high=75, resume=65, *, check_seconds=5, wait_seconds=10):
        self.high, self.resume = high, resume
        self.last_check = 0.0
        self.check_seconds = check_seconds
        self.wait_seconds = wait_seconds

    @staticmethod
    def temperature():
        result = subprocess.run(
            [
                "nvidia-smi",
                "--id=0",
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=True,
        )
        return float(result.stdout.strip().splitlines()[0])

    def __call__(self):
        if time.monotonic() - self.last_check < self.check_seconds:
            return
        temperature = self.temperature()
        self.last_check = time.monotonic()
        if temperature >= self.high:
            print(
                f"Thermal pause at {temperature:.0f} C; waiting until <= {self.resume} C",
                flush=True,
            )
            while temperature > self.resume:
                time.sleep(self.wait_seconds)
                temperature = self.temperature()
            self.last_check = time.monotonic()


def _noop():
    pass


guard = (
    InMemoryThermalGuard(70, 60, check_seconds=2, wait_seconds=12) if DEVICE == "cuda" else _noop
)
scale_guard = InMemoryThermalGuard(73, 64) if DEVICE == "cuda" else _noop
