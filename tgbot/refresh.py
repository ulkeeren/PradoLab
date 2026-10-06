"""Symbol list refresh for a running recorder."""


def plan_refresh(tracked: set, fresh: set, absent: dict, grace: int = 2):
    """Decide what changed. Returns (added, removed, absent).

    A symbol is only treated as removed after it has been missing from `grace` consecutive refreshes,
    so a flaky REST answer cannot make the recorder drop a live symbol.
    """
    added = sorted(fresh - tracked)
    absent = {s: c + 1 for s, c in absent.items() if s in tracked and s not in fresh}
    for s in tracked - fresh:
        absent.setdefault(s, 1)
    removed = sorted(s for s, c in absent.items() if c >= grace)
    for s in removed:
        absent.pop(s)
    return added, removed, absent
