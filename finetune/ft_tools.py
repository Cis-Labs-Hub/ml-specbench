"""Small helpers for run_finetune.sh (stdlib only, so they run in either venv).

  project      --step-log F --epochs E --max-hours H   training-time projection from the smoke run's step log;
               prints JSON incl. max_steps (0 = all epochs fit the budget)
  ckpt-ok DIR  exit 0 if a speculators checkpoint dir is complete (safetensors header parses, optimizer zip is
               readable, training_state.json parses)
  latest-ckpt SAVE_PATH   print the highest-numbered complete checkpoint dir (or nothing)
  parity-runs A B         two specbench method dirs (requests.jsonl) -> same per-request acceptance? (vLLM-level
               check that our export of untouched z-lab weights serves exactly like z-lab's repo)
  al DIR...                per-run / per-language acceptance length from specbench requests.jsonl
  summary --results results.json [--method dflash-cis --ref dflash-zlab --mtp mtp]   ship-bar summary JSON
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import struct
import sys
import zipfile


def project(step_log: str, epochs: float, max_hours: float, skip: int = 5) -> dict:
    rows = [l.split("\t") for l in open(step_log).read().splitlines() if l.strip()]
    ts = [float(r[1]) for r in rows]
    mem = max((float(r[2]) for r in rows), default=0.0)
    if len(ts) <= skip + 2:
        raise SystemExit(f"step log too short ({len(ts)} steps)")
    dts = [b - a for a, b in zip(ts[skip:], ts[skip + 1:])]
    step_s = st.median(dts)
    meta = json.load(open(step_log + ".meta.json"))
    per_epoch = meta["batches_per_epoch"] // max(meta.get("grad_accum") or 1, 1)
    total = int(per_epoch * epochs)
    hours = total * step_s / 3600
    max_steps = 0 if hours <= max_hours else int(max_hours * 3600 / step_s + 1e-6)
    return {"step_s_median": round(step_s, 3), "step_s_mean": round(st.mean(dts), 3), "steps_per_epoch": per_epoch,
            "epochs": epochs, "total_steps": total, "projected_hours": round(hours, 2), "max_hours": max_hours,
            "max_steps": max_steps, "epochs_covered": round((max_steps or total) / max(per_epoch, 1), 2),
            "peak_alloc_gib": mem, "n_steps_measured": len(dts)}


def _safetensors_ok(p: str) -> bool:
    try:
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        size = os.path.getsize(p)
        end = max((v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__"), default=0)
        return 8 + n + end == size
    except Exception:
        return False


def ckpt_ok(d: str) -> bool:
    try:
        ok = _safetensors_ok(os.path.join(d, "model.safetensors"))
        opt = os.path.join(d, "optimizer_state_dict.pt")
        ok = ok and zipfile.is_zipfile(opt) and zipfile.ZipFile(opt).testzip() is None
        json.load(open(os.path.join(d, "training_state.json")))
        json.load(open(os.path.join(d, "config.json")))
        return bool(ok)
    except Exception:
        return False


def latest_ckpt(save: str) -> str | None:
    if not os.path.isdir(save):
        return None
    nums = sorted((int(d) for d in os.listdir(save) if d.isdigit() and not os.path.islink(os.path.join(save, d))),
                  reverse=True)
    for n in nums:
        d = os.path.join(save, str(n))
        if ckpt_ok(d):
            return d
    return None


def _reqs(d: str) -> dict:
    out = {}
    for l in open(os.path.join(d, "requests.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        out[(r["id"], r["conc"])] = r
    return out


def _al(rs) -> float | None:
    steps = acc = 0
    for r in rs:
        h = (r.get("spec") or {}).get("acceptance_histogram") or (r.get("spec") or {}).get("histogram") or []
        steps += sum(h)
        acc += sum(j * c for j, c in enumerate(h))
    return 1 + acc / steps if steps else None


def parity_runs(a: str, b: str, tol: float = 0.02) -> dict:
    ra, rb = _reqs(a), _reqs(b)
    keys = sorted(set(ra) & set(rb))
    same_hist = sum(1 for k in keys if (ra[k].get("spec") or {}).get("acceptance_histogram") ==
                    (rb[k].get("spec") or {}).get("acceptance_histogram"))
    same_out = sum(1 for k in keys if ra[k]["token_ids"] == rb[k]["token_ids"])
    by_lang = {}
    for l in sorted({ra[k]["lang"] for k in keys}):
        ka = [ra[k] for k in keys if ra[k]["lang"] == l]
        kb = [rb[k] for k in keys if rb[k]["lang"] == l]
        by_lang[l] = (_al(ka), _al(kb))
    al_a, al_b = _al([ra[k] for k in keys]), _al([rb[k] for k in keys])
    ok = bool(keys) and al_a is not None and al_b is not None and abs(al_a - al_b) <= tol and \
        all(x is not None and y is not None and abs(x - y) <= max(tol, 0.05) for x, y in by_lang.values())
    return {"n": len(keys), "al_a": al_a, "al_b": al_b, "by_lang": by_lang, "same_histogram_share":
            same_hist / max(len(keys), 1), "same_output_share": same_out / max(len(keys), 1), "ok": ok}


def summary(results: str, method: str, ref: str, mtp: str) -> dict:
    r = json.load(open(results))
    rows = {(x["method"], x["lang"]): x for x in r["rows"]}
    langs = r["langs"]
    out = {"method": method, "ref": ref, "per_lang": {}}
    for l in langs:
        g = lambda m, k: (rows.get((m, l)) or {}).get(k)  # noqa: E731
        out["per_lang"][l] = {"al": g(method, "al"), "al_ref": g(ref, "al"), "al_mtp": g(mtp, "al"),
                              "tok_s_c8": g(method, "tok_s_c8"), "tok_s_c8_ref": g(ref, "tok_s_c8"),
                              "tok_s_c8_mtp": g(mtp, "tok_s_c8")}
    s, sr = r["summary"].get(method, {}), r["summary"].get(ref, {})
    pl = out["per_lang"]
    wins_c8 = [l for l in langs if pl[l]["tok_s_c8"] and pl[l]["tok_s_c8_mtp"] and pl[l]["tok_s_c8"] > pl[l]["tok_s_c8_mtp"]]
    out.update({
        "al_en": s.get("al_en"), "al_non_en": s.get("al_non_en"), "ref_al_en": sr.get("al_en"),
        "ref_al_non_en": sr.get("al_non_en"), "mtp_al_non_en": r["summary"].get(mtp, {}).get("al_non_en"),
        "wins_vs_mtp_c8_tok_s": len(wins_c8), "wins_vs_mtp_c8_langs": wins_c8,
        "wins_vs_mtp_al": s.get("beats_mtp_al"), "ref_wins_vs_mtp_c8_tok_s": sr.get("beats_mtp_speedup_c8"),
    })
    if s.get("al_en") and sr.get("al_en") and s.get("al_non_en") and sr.get("al_non_en"):
        gap = sr["al_en"] - sr["al_non_en"]
        out["non_en_gap_recovered"] = (s["al_non_en"] - sr["al_non_en"]) / gap if gap > 0 else None
        out["en_change"] = s["al_en"] / sr["al_en"] - 1
    out["ship_bar"] = {
        "english_al_ge_3.7": (s.get("al_en") or 0) >= 3.7,
        "beats_mtp_c8_in_most_langs": len(wins_c8) >= 11,
        "non_en_al_up": (s.get("al_non_en") or 0) > (sr.get("al_non_en") or 0),
    }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("project")
    p.add_argument("--step-log", required=True)
    p.add_argument("--epochs", type=float, required=True)
    p.add_argument("--max-hours", type=float, required=True)
    p.add_argument("--skip", type=int, default=5)
    p = sub.add_parser("ckpt-ok")
    p.add_argument("dir")
    p = sub.add_parser("latest-ckpt")
    p.add_argument("save")
    p = sub.add_parser("parity-runs")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--tol", type=float, default=0.02)
    p = sub.add_parser("al")
    p.add_argument("dirs", nargs="+")
    p = sub.add_parser("summary")
    p.add_argument("--results", required=True)
    p.add_argument("--method", default="dflash-cis")
    p.add_argument("--ref", default="dflash-zlab")
    p.add_argument("--mtp", default="mtp")
    p.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.cmd == "project":
        print(json.dumps(project(a.step_log, a.epochs, a.max_hours, a.skip)))
        return 0
    if a.cmd == "ckpt-ok":
        return 0 if ckpt_ok(a.dir) else 1
    if a.cmd == "latest-ckpt":
        d = latest_ckpt(a.save)
        if d:
            print(d)
        return 0 if d else 1
    if a.cmd == "parity-runs":
        rep = parity_runs(a.a, a.b, a.tol)
        print(json.dumps(rep, indent=1))
        return 0 if rep["ok"] else 1
    if a.cmd == "al":
        out = {}
        for d in a.dirs:
            rs = list(_reqs(d).values())
            out[d] = {"al": _al(rs), "n": len(rs),
                      "by_lang": {l: _al([r for r in rs if r["lang"] == l]) for l in sorted({r["lang"] for r in rs})}}
        print(json.dumps(out, indent=1))
        return 0
    rep = summary(a.results, a.method, a.ref, a.mtp)
    txt = json.dumps(rep, indent=1)
    if a.out:
        open(a.out, "w").write(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
