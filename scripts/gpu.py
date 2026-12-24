"""Run a command when the graphics card is free: one job at a time, whoever starts it.

Waits for its turn, then until the card and the computer have enough free memory, so a game or
another program comes first. If the command dies, the next one gets its turn by itself.

Usage: uv run python scripts/gpu.py [--card 6.0] [--ram 8] -- python scripts/some_job.py --its options
"""

import argparse
import ctypes
import subprocess
import sys
import time

from astrolabe.trainset import BIG

LOCK = BIG / "gpu.lock"


def card_free() -> float:
    ask = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    r = subprocess.run(ask, capture_output=True, text=True, check=True)
    return int(r.stdout.split()[0]) / 1024


def ram_free() -> float:
    class S(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in "abcdefg"]

    s = S(size=ctypes.sizeof(S))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.b / 2**30


def main() -> int:
    import msvcrt

    ap = argparse.ArgumentParser()
    ap.add_argument("--card", type=float, default=6.0, help="GB that must be free on the graphics card")
    ap.add_argument("--ram", type=float, default=8.0, help="GB of memory that must be free")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if command[0] == "python":
        command[0] = sys.executable
    with open(LOCK, "a+") as f:
        t = time.time()
        while True:
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(5)
        while card_free() < a.card or ram_free() < a.ram:
            time.sleep(20)
        print(f"[gpu] started after {time.time() - t:.0f} s", flush=True)
        return subprocess.run(command).returncode


if __name__ == "__main__":
    sys.exit(main())
