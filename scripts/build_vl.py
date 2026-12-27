#!/usr/bin/env python
"""Build a vision-language sample set from LIBERO episodes (docs/data_format.md).

  python scripts/build_vl.py --out out/my_set --episodes episodes.jsonl [--stage all|render|generate|gate|repipe] [--workers 4]

render   : per episode of the list (render/sources.py), open-loop replay in a fresh LIBERO environment ->
           frames/<eid>/{fNNNN_agentview.png, fNNNN_wrist.png, *_label.npy, fNNNN.json, fNNNN_simstate.npy, episode.json,
           episode.npz (init_state + fixtures + actions + light per-frame state), fixtures.npz} + replay_check.csv
           (PASS = goal reached within the sequence, capture run bit-identical to a plain run, end-effector deviation from
           the source path <= --max-dev-mm when that option is given and the source has one).
generate : every candidate of every type on every captured frame -> pool.jsonl (review only, canonical format and wording); the
           budgeted selection with the prompt-format mixture and a wording drawn from prompts/<qtype>.json train
           (tasks/select.py, common/prompts.py) -> samples.jsonl; counts.md (type / format / prompt_id / frame kind / coords_view).
repipe   : post-process existing frames: rewrite every agentview / wrist PNG through --image-pipeline (default r128_bilinear:
           256 -> 128 -> 256 PIL BILINEAR, the sharpness of a 128 px policy input; docs/data_format.md) and record it in the frame
           json; frames already in that pipeline are skipped (idempotent). Label maps and boxes are unchanged. render applies
           the same pipeline directly.
gate     : held-out measurement set (tasks/select.select_gate) -> <gate-name>.jsonl, <gate-name>_counts.md. Render the held-out
           episodes into their own --out first, then --stage gate [--gate-config configs/gate_heldout_wording.json] (docs/question_types.md)."""
import argparse, csv, json, random, sys, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
def read_list(p) -> list[str]:
    return [l.split("#")[0].strip() for l in open(p) if l.split("#")[0].strip()]


def _render_one(args):
    entry, out, pipeline, max_dev, require_done = args
    from libero_vl_generator.render.sources import load_episode, episode_id
    from libero_vl_generator.render.sim_replay import capture_episode
    try:
        return capture_episode(load_episode(entry), Path(out), pipeline, max_dev, require_done)["replay_check"]
    except Exception as ex:  # noqa: BLE001
        return {"episode_id": episode_id(entry), "PASS": False, "error": f"{type(ex).__name__}: {str(ex)[:200]}"}


def _with_reason(r: dict) -> dict:
    """A replay that fails without an exception gets a readable reason in `error`."""
    if not r.get("PASS") and not r.get("error"):
        r["error"] = ("the two replays differ" if r.get("capture_identical") is False else "goal not reached" if r.get("done") is False
                      else "deviation from the source path above --max-dev-mm")
    return r


MAX_FAIL_FRAC, MIN_FOR_FAIL_CHECK = 0.3, 100      # stop the render when > 30 % of >= 100 episodes fail (systematic failure)


def render(out: Path, eids, workers, pipeline="r128_bilinear", resume=False, max_fail=MAX_FAIL_FRAC, max_dev=None, require_done=True):
    """Episodes are independent shards (frames/<eid>/episode.json written last): with resume=True finished episodes are
    skipped, so a crash loses at most the episodes in flight. Errors are appended to render_errors.jsonl. The render
    stops early when the fail fraction exceeds MAX_FAIL_FRAC after MIN_FOR_FAIL_CHECK episodes."""
    out.mkdir(parents=True, exist_ok=True)
    from libero_vl_generator.render.sources import episode_id as key
    todo = [e for e in eids if not (resume and (out / "frames" / key(e) / "episode.json").exists())]
    print(f"render: {len(eids)} episodes, {len(eids) - len(todo)} already done, {len(todo)} to do", flush=True)
    rows, fails, t0 = [], 0, time.time()
    if todo:
        from libero_vl_generator.render.sim_replay import check_libero
        check_libero()      # in the parent first: a fresh LIBERO install asks for its paths on the first import, which a worker cannot answer
        with Pool(min(workers, len(todo)), maxtasksperchild=50) as pool:
            for i, r in enumerate(pool.imap_unordered(_render_one, [(e, str(out), pipeline, max_dev, require_done) for e in todo]), 1):
                r = _with_reason(r); rows.append(r); fails += not r["PASS"]
                if not r["PASS"]:
                    with open(out / "render_errors.jsonl", "a") as f:
                        f.write(json.dumps(r) + "\n")
                if i % 50 == 0 or i == len(todo) or not r["PASS"]:
                    el = time.time() - t0
                    print(f"[{i}/{len(todo)}] fail {fails} {r['episode_id']} {'PASS' if r['PASS'] else 'FAIL ' + str(r.get('error', ''))[:120]} "
                          f"{el / 60:.1f} min, eta {el / i * (len(todo) - i) / 60:.0f} min", flush=True)
                if i >= MIN_FOR_FAIL_CHECK and fails / i > max_fail:
                    pool.terminate()
                    sys.exit(f"STOP: {fails}/{i} episodes failed (> {max_fail:.0%}): systematic failure, see render_errors.jsonl")
    # replay_check.csv from every shard (finished episodes) + the errors of this run
    allrows = {}
    for e in map(key, eids):
        p = out / "frames" / e / "episode.json"
        if p.exists():
            allrows[e] = _with_reason(dict(json.load(open(p))["replay_check"]))
    for r in rows:                              # this run's failures win over anything left on disk
        if not r.get("PASS") or r["episode_id"] not in allrows:
            allrows[r["episode_id"]] = r
    keys = ["episode_id", "suite", "task_id", "done", "steps", "n_actions", "dev_mm", "capture_identical", "fixtures_pinned", "PASS", "error"]
    with open(out / "replay_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); [w.writerow({k: allrows[e].get(k, "") for k in keys}) for e in sorted(allrows)]
    if len(eids) <= 60:
        for e in sorted(allrows):
            print(allrows[e])
    print("REPLAY PASS", sum(bool(r["PASS"]) for r in allrows.values()), "/", len(allrows), flush=True)


def repipe(out: Path, pipeline: str):
    """Rewrite the stored PNGs of every frame through the image pipeline (once; the frame json records it)."""
    import numpy as np
    from PIL import Image
    from libero_vl_generator.common import imaging
    done = skipped = 0
    for fj in sorted((out / "frames").glob("*/f[0-9][0-9][0-9][0-9].json")):
        fr = json.load(open(fj)); cur = fr.get("image_pipeline", "native")
        if cur == pipeline:
            skipped += 1; continue
        if cur != "native":
            sys.exit(f"{fj}: stored as {cur}; re-render to change the pipeline")
        for cam in fr["cams"].values():
            p = fj.parent / cam["image"]
            Image.fromarray(imaging.apply(np.asarray(Image.open(p).convert("RGB")), pipeline)).save(p)
        fr["image_pipeline"] = pipeline; json.dump(fr, open(fj, "w")); done += 1
    print(f"repipe {pipeline}: {done} frames rewritten, {skipped} already done")


def iter_frames(out: Path, seed: int, only=None, exclude=()):
    """Yield (episode, [(frame, {qtype: [Candidate]})]) for every replay-PASS episode in sorted episode-id order (seeded
    candidates; one rng over the whole set, so streaming gives the same candidates as loading everything). `only`: the
    episode ids to use (default: every rendered episode under <out>/frames); `exclude`: ids to leave out."""
    if not (out / "frames").is_dir():
        sys.exit(f"{out / 'frames'} does not exist: run the render stage first (--stage render --episodes <list.jsonl>)")
    only = None if only is None else set(only); exclude = set(exclude)
    from libero_vl_generator.tasks import REGISTRY, EGO_TYPES
    from libero_vl_generator.common import profile
    rng = random.Random(seed); two = profile.has_two_view()      # a profile without a two-image format: no wrist-view types
    for epd in sorted((out / "frames").iterdir()):
        if (only is not None and epd.name not in only) or epd.name in exclude:
            continue
        if not (epd / "episode.json").exists():
            print("skip (no episode.json: render failed)", epd.name); continue
        ep = json.load(open(epd / "episode.json"))
        if not ep["replay_check"]["PASS"]:
            print("skip (replay FAIL)", ep["episode_id"]); continue
        fc = []
        for fi in ep["frames"]:
            fr = json.load(open(epd / f"f{fi:04d}.json"))
            ep.setdefault("goal_truth_t0", fr.get("goal_truth"))        # the first frame: what was already true at the start
            fc.append((fr, {t: (m.candidates(fr, ep, rng) if two or t not in EGO_TYPES else []) for t, m in REGISTRY.items()}))
        yield ep, fc


def load_frames(out: Path, seed: int, only=None, exclude=()):
    """[(episode, [(frame, {qtype: [Candidate]})])] for every replay-PASS episode (fixed order, seeded candidates)."""
    return list(iter_frames(out, seed, only, exclude))


EP_KEYS = ("episode_id", "suite", "task_id", "task_name", "demo", "bddl", "instruction")


def _slim(ep: dict, fr: dict) -> tuple[dict, dict]:
    """What record() needs of an episode / frame (keeps memory flat over a large set)."""
    e = {k: ep[k] for k in EP_KEYS}; e["source_extra"] = {"meta": (ep.get("source_extra") or {}).get("meta") or {}}
    return (e,
            {"frame": fr["frame"], "kind": fr["kind"], "image_pipeline": fr.get("image_pipeline", "native"),
             "cams": {k: {"image": v["image"]} for k, v in fr["cams"].items()}})


def generate(out: Path, seed: int, pool_file: bool = True, source: str = "libero_vl", only=None, exclude=()):
    """Streams the episodes (sorted ids): candidates -> per-episode selection (tasks/select.Selector, the same rng sequence
    as select()) -> slim records; then the format assignment over the set. samples.jsonl is sorted by episode id."""
    from libero_vl_generator.tasks.select import Selector, episode_frames, assign_formats, TARGET_SHARE, MINOR_SHARE, FORMAT_SHARE
    from libero_vl_generator.writers.jsonl import record, write
    from libero_vl_generator.qa.tables import counts_md, crosstab_md
    from libero_vl_generator.common import profile
    from libero_vl_generator.tasks import EGO_TYPES
    rng = random.Random(seed); s = Selector(rng); sel = []; pool = []; n_ep = 0; canon = profile.canonical()
    canon2 = next((f for f in profile.PREFIX if profile.two_view(f)), canon)      # wrist-view types need a two-image format
    if not (out / "frames").is_dir():
        sys.exit(f"{out / 'frames'} does not exist: run the render stage first (--stage render --episodes <list.jsonl>)")
    pf = open(out / "pool.jsonl", "w") if pool_file else None
    for ep, fc in iter_frames(out, seed, only, exclude):
        n_ep += 1
        if pf:
            for fr, cs in fc:
                for t, cl in cs.items():
                    for k, c in enumerate(cl):                 # canonical wording
                        r = record(ep, fr, c, canon if profile.two_view(canon) or t not in EGO_TYPES else canon2, k, source=source); pf.write(json.dumps(profile.to_record(r), ensure_ascii=False) + "\n"); pool.append(r) if len(pool) < 300000 else None
        byid = {(fr["frame"], fr["kind"]): (fr, cs) for fr, cs in fc}
        chosen = episode_frames([fr for fr, _ in fc], rng)
        for e2, fr, c in s.episode(ep, [byid[(f["frame"], f["kind"])] for f in chosen]):
            sel.append((*_slim(e2, fr), c))
        if n_ep % 500 == 0:
            print(f"generate: {n_ep} episodes, {len(sel)} selected", flush=True)
    if pf:
        pf.close()
    if not sel:
        sys.exit("generate: no sample (no replay-PASS episode among the selected ones)")
    fmts = assign_formats(sel, rng)
    ids = {}; recs = []
    for (ep, fr, c), f in zip(sel, fmts):
        base = f"{ep['episode_id']}_{fr['frame']}_{c.qtype}"; ids[base] = ids.get(base, -1) + 1
        recs.append(record(ep, fr, c, f, ids[base], source=source, split="train", seed=seed))
    recs.sort(key=lambda r: (r["meta"]["episode_id"], r["meta"]["frame"], r["id"]))      # deterministic, by episode id
    write(out / "samples.jsonl", recs); json.dump(profile.ACTIVE, open(out / "profile.json", "w"), indent=1)
    md = "# counts\n\n" + breakdown_md(recs, "samples.jsonl", {**TARGET_SHARE, **MINOR_SHARE}, FORMAT_SHARE) + "\n" + \
         (counts_md(pool, "pool.jsonl (every candidate on every captured frame, canonical format and wording; review only)") if pool else "")
    (out / "counts.md").write_text(md); print(md)


def breakdown_md(recs, title, target=None, fshare=None) -> str:
    """counts.md tables: type x suite (share vs target, yes:no), type x format, type x prompt_id index, type x frame kind,
    type x coords_view, type x subtype."""
    from libero_vl_generator.qa.tables import counts_md, crosstab_md
    def pidx(r):
        i = r["meta"]["prompt_id"].rsplit(":", 1)[1]
        return ("h" + i[1:].zfill(2)) if i.startswith("h") else i.zfill(2)
    def prow(r):
        return r["meta"]["prompt_id"].rsplit(":", 1)[0]
    rows = [dict(r, prow=prow(r)) for r in recs]
    return counts_md(recs, title, target) + "\n" + \
        crosstab_md(recs, "qtype", lambda r: r["format"], f"type x prompt format ({title})", fshare) + "\n" + \
        crosstab_md(rows, "prow", pidx, f"prompt pool x wording index ({title}; meta.prompt_id = <pool>:<index>, h = heldout)") + "\n" + \
        crosstab_md(recs, "qtype", lambda r: r["meta"]["frame_kind"], f"type x frame kind ({title})") + "\n" + \
        crosstab_md(recs, "qtype", lambda r: r["meta"]["coords_view"], f"type x coords_view ({title})") + "\n" + \
        crosstab_md(recs, "qtype", lambda r: r["meta"].get("subtype") or "-", "type x subtype (task_progress task/atom, relation support/ground, ego exist visible/scene/absent)")


def gate(out: Path, seed: int, name: str, config: str | None = None, only=None, exclude=()):
    """Gate set on held-out episodes. config (json): name, source, prefix, formats, wording ('canonical' | 'heldout'), quota."""
    from libero_vl_generator.tasks.select import select_gate, GATE_QUOTA
    from libero_vl_generator.writers.jsonl import record, write, wording
    from libero_vl_generator.qa.tables import crosstab_md
    from libero_vl_generator.common import profile
    cfg = {"name": name, "source": "libero_vl_gate", "prefix": "gate", "formats": [profile.canonical()], "wording": "canonical", "quota": GATE_QUOTA}
    if config:
        cfg.update(json.load(open(config)))
    name, quota = cfg["name"], cfg["quota"]
    unknown = [f for f in cfg["formats"] if f not in profile.PREFIX]
    if unknown:
        sys.exit(f"gate config: formats {unknown} are not in the output profile {profile.ACTIVE['name']!r} (it has {list(profile.PREFIX)}); "
                 "edit \"formats\" in the gate config or pass the matching --profile")
    eps = load_frames(out, seed, only, exclude); rng = random.Random(seed)
    try:
        sel = select_gate(eps, rng, quota)
    except ValueError as ex:
        sys.exit(f"gate config: {ex}")
    recs = []; ids = {}
    got = Counter(c.qtype for _, _, c in sel)
    if dict(got) != dict(quota):
        print(f"WARNING: too few candidates for the quota {quota}: selected {dict(got)} (a short type passes its rest to ground1)", flush=True)
    for ep, fr, c in sel:
        base = f"{ep['episode_id']}_{fr['frame']}_{c.qtype}"; ids[base] = ids.get(base, -1) + 1
        fixed = wording(c, cfg["wording"], random.Random(f"{seed}|{ep['episode_id']}|{fr['frame']}|{c.qtype}|{ids[base]}"))
        for f in cfg["formats"]:          # one wording per question, shared by every format
            r = record(ep, fr, c, f, ids[base], source=cfg["source"], prefix=cfg["prefix"], fixed=fixed)
            if len(cfg["formats"]) > 1:
                r["id"] += f"_{f}"
            recs.append(r)
    write(out / f"{name}.jsonl", recs); json.dump(profile.ACTIVE, open(out / f"{name}_profile.json", "w"), indent=1)
    tq = {t: q / sum(quota.values()) for t, q in quota.items()}
    md = f"# {name}\n\n" + breakdown_md(recs, f"{name}.jsonl (formats {'/'.join(cfg['formats'])}, {cfg['wording']} wording, held-out episodes)", tq) + "\n" + \
         crosstab_md(recs, "qtype", lambda r: r["meta"]["suite"], "type x suite")
    (out / f"{name}_counts.md").write_text(md); print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory (frames/, samples.jsonl, ...)")
    ap.add_argument("--stage", default="all", choices=["all", "render", "generate", "gate", "repipe"], help="all = render + generate (default)")
    ap.add_argument("--episodes", help="episode list (jsonl; docs/data_format.md, scripts/make_episode_list.py); needed by the render stage; "
                                       "generate / gate use only its episodes when it is given, else every rendered episode in --out")
    ap.add_argument("--exclude-file", help="episode ids to keep out, one per line (e.g. the episodes of a gate set): an error if the list has one, and left out by generate / gate")
    ap.add_argument("--workers", type=int, default=4, help="render processes (default 4)"); ap.add_argument("--seed", type=int, default=0, help="seed of the selection and of the wording draws (default 0)")
    ap.add_argument("--image-pipeline", default="r128_bilinear", choices=["r128_bilinear", "native"],
                    help="stored PNGs: 256->128->256 PIL BILINEAR round-trip (sharpness of a 128 px policy input, default) or the native 256 render")
    ap.add_argument("--resume", action="store_true", help="skip episodes whose frames/<eid>/episode.json exists (sharded, crash-safe)")
    ap.add_argument("--no-pool", action="store_true", help="do not write pool.jsonl (large sets)")
    ap.add_argument("--max-fail-frac", type=float, default=MAX_FAIL_FRAC, help="stop the render above this replay-FAIL fraction (after 100 episodes)")
    ap.add_argument("--max-dev-mm", type=float, default=-1.0, help="replay check: also require the end-effector path to stay within this distance of the source path (when the source has one); default: reported in replay_check.csv, not required")
    ap.add_argument("--allow-not-done", action="store_true", help="replay check: do not require the goal to be reached within the sequence")
    ap.add_argument("--source-name", default="libero_vl", help="value of the `source` field of samples.jsonl")
    ap.add_argument("--profile", help="output profile: a json file or the name of one in configs/profiles/ (prompt formats, box text, record keys; default: xiaomi_robotics)")
    ap.add_argument("--gate-name", default="gate", help="file name of the gate set: <name>.jsonl (default gate; a --gate-config sets its own)")
    ap.add_argument("--gate-config", help="gate definition json (configs/gate_heldout_wording.json)"); a = ap.parse_args()
    out = Path(a.out).resolve()
    if a.profile:
        from libero_vl_generator.common import profile
        print("output profile:", profile.use(a.profile)["name"], flush=True)
    exclude = set(read_list(a.exclude_file)) if a.exclude_file else set(); only = None
    if a.episodes:
        from libero_vl_generator.render.sources import read_episode_list, episode_id
        eids = read_episode_list(a.episodes); only = {episode_id(e) for e in eids}
    if a.stage in ("all", "render"):
        if not a.episodes:
            sys.exit("--episodes <list.jsonl> is needed by the render stage")
        bad = only & exclude
        if bad:
            sys.exit(f"episodes in the exclude list {a.exclude_file}: {sorted(bad)[:10]}")
        render(out, eids, a.workers, a.image_pipeline, a.resume, a.max_fail_frac, None if a.max_dev_mm < 0 else a.max_dev_mm, not a.allow_not_done)
    if a.stage in ("all", "generate"):
        generate(out, a.seed, not a.no_pool, a.source_name, only, exclude)
    if a.stage == "repipe":
        repipe(out, a.image_pipeline)
    if a.stage == "gate":
        gate(out, a.seed, a.gate_name, a.gate_config, only, exclude)


if __name__ == "__main__":
    main()
