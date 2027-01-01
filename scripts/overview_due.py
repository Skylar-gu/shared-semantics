"""Decide when the experiment overview artifact should be refreshed.

A refresh is due once a tracked source has changed AND at least four hours have
passed since the last publish, so whichever comes later sets the time.

  overview_due.py          print DUE or WAIT, with the changed files
  overview_due.py --wait   block until a refresh is due, then print instructions
  overview_due.py --mark   record a successful publish (uses the DUE snapshot)
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/overview"
STATE, PENDING = OUT / "state.json", OUT / "pending.json"
GAP = 4 * 3600
SOURCES = (
    "README.md",
    "context/*.md",
    "reports/*.md",
    "reports/evidence/**/*.json",
    "reports/evidence/**/*.csv",
    "runs/*/status.json",
    "runs/study-queue/progress.log",
)
TODO = """Refresh the experiment overview artifact now:
1. Read the changed files listed above, and any new report or run they point to.
2. Edit results/overview/index.html: results, status and open questions.
   Change log: only major updates (new results or a redesign, not wording fixes),
   one short phrase each, newest first, times in China time (UTC+8). Keep the look.
   A new experiment goes in the matching group as the next numbered drop-down, with
   Motivation, Methods, Results and Conclusion, and a one-line outcome in its summary.
   Do not renumber old ones. Update that group's one-line answer and its range. Do not bring back
   the "Last updated" note under the title: the owner asked for it to go.
   Write plain prose: no bold-label bullets, card grids, "X, but Y" headings,
   curly quotes or em dashes. Everything stays inside the one .col column.
   Say which runs are unreviewed or unfinished. Never invent or round away a number.
3. Republish it to the slug in results/overview/slug.txt (get_artifact first for
   base_version and shared_live). Never create a second artifact.
4. After the publish succeeds: python3 scripts/overview_due.py --mark
5. Re-arm in the background: python3 scripts/overview_due.py --wait"""


def fingerprint():
    files = {p for s in SOURCES for p in ROOT.glob(s) if p.is_file()}
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(files)
    }


def write(path, data):
    OUT.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=1))
    temp.replace(path)


def check():
    state = json.loads(STATE.read_text()) if STATE.exists() else {"time": 0, "files": {}}
    now, old = fingerprint(), state["files"]
    changed = sorted(k for k in now.keys() | old.keys() if now.get(k) != old.get(k))
    left = max(0, state["time"] + GAP - time.time())
    return now, changed, left


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--wait", action="store_true")
    group.add_argument("--mark", action="store_true")
    args = parser.parse_args()
    if args.mark:
        files = json.loads(PENDING.read_text()) if PENDING.exists() else fingerprint()
        write(STATE, {"time": time.time(), "files": files})
        PENDING.unlink(missing_ok=True)
        print("Marked as published")
        return
    while True:
        try:
            now, changed, left = check()
        except FileNotFoundError:  # a file was replaced while being read
            time.sleep(5)
            continue
        if changed and not left:
            write(PENDING, now)
            print("DUE. Changed since the last publish:", *changed, sep="\n  ")
            print(TODO)
            return
        if not args.wait:
            print(f"WAIT. {len(changed)} changed files, {left / 3600:.2f} h left")
            return
        time.sleep(300)


if __name__ == "__main__":
    main()
