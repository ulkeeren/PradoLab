"""Control a running recorder.

    python -m pradolab.ctl status --root E:\\tgdata
    python -m pradolab.ctl reload --root E:\\tgdata     # supervisor starts a fresh process, then retires the old one (no gap)
    python -m pradolab.ctl stop   --root E:\\tgdata     # graceful stop of everything (supervisor and recorders)
    python -m pradolab.ctl stop   --root E:\\tgdata --pid 1234   # one recorder only
"""
import argparse
import glob
import json
import os
import time

from .control import control_dir, touch


def alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main():
    p = argparse.ArgumentParser(prog="pradolab.ctl")
    p.add_argument("cmd", choices=["status", "stop", "reload"])
    p.add_argument("--root", required=True)
    p.add_argument("--pid", type=int, help="stop only this recorder process")
    args = p.parse_args()
    d = control_dir(args.root)

    if args.cmd == "status":
        files = sorted(glob.glob(os.path.join(d, "status-*.json")))
        if not files:
            print("no recorder status files")
        for f in files:
            try:
                with open(f, encoding="utf-8") as fh:
                    st = json.load(fh)
            except (OSError, ValueError) as e:  # e.g. zero bytes left by a power cut
                print(f"{os.path.basename(f)}: unreadable ({type(e).__name__}), delete it if its process is gone")
                continue
            age = time.time() - st["updated"]
            state = "running" if age < 30 else "STALE (process gone?)"  # not alive(): it can't open a boot task's process
            print(f'pid {st["pid"]} tag={st["tag"] or "-"} {state}: {st["symbols"]} symbols, '
                  f'{st["shards_connected"]}/{st["shards_total"]} connections, {st["recorded"]:,} trades recorded, '
                  f'{st["reconnects"]} reconnects, {st["gaps"]} gaps, up {(time.time() - st["started"]) / 3600:.1f} h, '
                  f'heartbeat {age:.0f}s ago')
    elif args.cmd == "stop":
        if args.pid:
            touch(os.path.join(d, f"stop-{args.pid}"))
        else:
            touch(os.path.join(d, "supervisor-stop"))
            touch(os.path.join(d, "stop"))
        print("stop requested")
    else:
        touch(os.path.join(d, "reload"))
        print("reload requested (needs a running supervisor)")


if __name__ == "__main__":
    main()
