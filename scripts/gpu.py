"""Run a command when the graphics card is free: one job at a time, first come, first served.

Waits for its turn, then until the card and the computer have enough free memory, so a game or
another program comes first. If the command dies, the next one gets its turn by itself.

Usage: uv run python scripts/gpu.py [--card 6.0] [--ram 8] -- python scripts/some_job.py --its options
"""

import argparse
import ctypes
import os
import subprocess
import sys
import time

from astrolabe.trainset import BIG

LOCK = BIG / "gpu.lock"
QUEUE = BIG / "gpu_queue"  # a ticket per waiting job, named by the time it joined


def card_free() -> float:
    """Free memory in GB. 0 if the card doesn't answer (it fails while the PC goes to sleep), so the job keeps waiting."""
    ask = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    try:
        r = subprocess.run(ask, capture_output=True, text=True, check=True, timeout=60)
        return int(r.stdout.split()[0]) / 1024
    except (subprocess.SubprocessError, OSError, ValueError, IndexError) as e:
        print(f"[gpu] the card gave no answer ({type(e).__name__}); asking again", flush=True)
        return 0.0


def ram_free() -> float:
    class S(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in "abcdefg"]

    s = S(size=ctypes.sizeof(S))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.b / 2**30


def first(ticket) -> bool:
    """Whether no living job joined the queue earlier. Windows won't delete a file its owner has open, so a ticket
    that can be deleted belongs to a job that died."""
    for other in sorted(QUEUE.glob("*.ticket")):
        if other.name >= ticket.name:
            return True
        try:
            other.unlink()
        except FileNotFoundError:
            pass
        except PermissionError:
            return False
    return True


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
    QUEUE.mkdir(exist_ok=True)
    ticket = QUEUE / f"{time.time_ns():020d}_{os.getpid()}.ticket"
    with open(LOCK, "a+") as f:
        t, mine = time.time(), open(ticket, "w")  # kept open while waiting: that is what shows this job is alive
        while True:
            try:
                if not first(ticket):
                    raise OSError
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(5)
        mine.close()
        ticket.unlink(missing_ok=True)
        while card_free() < a.card or ram_free() < a.ram:
            time.sleep(20)
        print(f"[gpu] started after {time.time() - t:.0f} s", flush=True)
        return subprocess.run(command).returncode


if __name__ == "__main__":
    sys.exit(main())
