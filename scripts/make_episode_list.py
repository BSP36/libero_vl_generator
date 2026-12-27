#!/usr/bin/env python
"""Write an episode list (jsonl) for build_vl.py from the public LIBERO files. No simulator import.

  # demonstrations of the LIBERO datasets (BDDL + initial state + actions): <hdf5-dir>/<suite>/<task>_demo.hdf5
  make_episode_list.py demos --hdf5-dir datasets --bddl-root LIBERO/libero/libero/bddl_files --suites libero_spatial libero_goal \
      [--demos-per-task 50] --out episodes.jsonl
  # BDDL + initial states only (one frame per episode): <init-root>/<suite>/<task>.pruned_init
  make_episode_list.py inits --init-root LIBERO/libero/libero/init_files --bddl-root LIBERO/libero/libero/bddl_files --suites libero_10 \
      [--states-per-task 5] --out episodes.jsonl

Other sources (your own generated episodes): write the entries yourself, see render/sources.py."""
import argparse, json, sys
from pathlib import Path


def demos(a):
    import h5py
    for suite in a.suites:
        files = sorted((Path(a.hdf5_dir) / suite).glob("*.hdf5"))
        if not files:
            sys.exit(f"no *.hdf5 in {Path(a.hdf5_dir) / suite}")
        for fn in files:
            with h5py.File(fn, "r") as f:
                names = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1]))
                rel = f["data"].attrs.get("bddl_file_name", "")
            bddl = Path(a.bddl_root) / suite / (Path(rel).name if rel else fn.name.replace("_demo.hdf5", ".bddl"))
            if not bddl.exists():
                sys.exit(f"{fn.name}: BDDL file {bddl} not found")
            for d in names[:a.demos_per_task]:
                yield {"bddl": str(bddl.resolve()), "hdf5": str(fn.resolve()), "demo": d, "suite": suite}


def inits(a):
    for suite in a.suites:
        files = sorted((Path(a.init_root) / suite).glob("*.pruned_init"))
        if not files:
            sys.exit(f"no *.pruned_init in {Path(a.init_root) / suite}")
        for fn in files:
            bddl = Path(a.bddl_root) / suite / (fn.stem + ".bddl")
            if not bddl.exists():
                sys.exit(f"{fn.name}: BDDL file {bddl} not found")
            for i in range(a.states_per_task):
                yield {"bddl": str(bddl.resolve()), "init_file": str(fn.resolve()), "index": i, "suite": suite}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demos"); d.add_argument("--hdf5-dir", required=True); d.add_argument("--demos-per-task", type=int, default=50)
    i = sub.add_parser("inits"); i.add_argument("--init-root", required=True); i.add_argument("--states-per-task", type=int, default=5)
    for p in (d, i):
        p.add_argument("--bddl-root", required=True, help="LIBERO bddl_files directory (one sub-directory per suite)")
        p.add_argument("--suites", nargs="+", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = list(demos(a) if a.cmd == "demos" else inits(a))
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{a.out}: {len(rows)} episodes")


if __name__ == "__main__":
    main()
