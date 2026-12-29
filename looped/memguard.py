"""Keep an experiment from starving a shared board: it stops itself, and the OOM killer picks it first."""
import os
import sys
import threading
import time


def available_bytes():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024


class Guard(threading.Thread):
    def __init__(self, floor_mib):
        super().__init__(daemon=True)
        self.floor, self.lowest = floor_mib * 2**20, available_bytes()

    def run(self):
        while True:
            now = available_bytes()
            self.lowest = min(self.lowest, now)
            if now < self.floor:
                print(f"STOP: only {now / 2**20:.0f} MiB of memory left on this board", file=sys.stderr, flush=True)
                os._exit(3)
            time.sleep(0.02)


def cap_cuda(floor_mib=300):
    """Make PyTorch raise an out-of-memory error instead of taking the last of the shared CPU/GPU memory."""
    import torch
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, max(0.0, available_bytes() - floor_mib * 2**20) / total))


def start(floor_mib=300):
    with open("/proc/self/oom_score_adj", "w") as f:
        f.write("1000")
    guard = Guard(floor_mib)
    guard.start()
    return guard
