"""Gated CSV export for the 2026-12-08 CPU experiments.

Only writes one of
    outputs/sub_today_cand1_multifamily_<tag>.csv   (Experiment B, gate +0.0003)
    outputs/sub_today_cand2_gating_<tag>.csv       (Experiment A, gate +0.0002)
and only when the nested 2-fold CV clears the margin with both folds positive.
Test inference is always family-decoupled: mean over each model family's folds,
then the fusion weights and the threshold.
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np

from today_lib import ANCHOR, OUTD, ROOT, log, now, set_below_normal

GC = {k: ROOT / f"outputs/test_prob_cache/v2_global1024_seg_f{k}" for k in range(5)}
TC = {k: ROOT / f"outputs/test_prob_cache/v2_trufor1to1_f{k}" for k in range(2)}
HET = {
    "cn": [ROOT / "outputs/test_prob_cache/convnext_mean"],
    "sf": [ROOT / "outputs/test_prob_cache/segformer_mean"],
}
REF = {
    "g5_t2_w040_thr041": ROOT / "outputs/sub_v2_decoupled_g5_t2_w040_thr041.csv",
    "folds0to1_calibrated": ROOT / "outputs/sub_v2_folds0to1_fusion_calibrated.csv",
}


def load_means(rid, need_het=()):
    g = None
    for k in range(5):
        a = np.load(GC[k] / f"{rid}.npy").astype(np.float32)
        g = a if g is None else g + a
    g /= np.float32(5.0)
    t = None
    for k in range(2):
        a = np.load(TC[k] / f"{rid}.npy").astype(np.float32)
        t = a if t is None else t + a
    t /= np.float32(2.0)
    het = {}
    for key in need_het:
        h = None
        for d in HET[key]:
            a = np.load(d / f"{rid}.npy").astype(np.float32)
            h = a if h is None else h + a
        het[key] = h / np.float32(len(HET[key]))
    return g, t, het


def fuse(cfg, g, t, het):
    """Return a boolean prediction mask for one image."""
    form = cfg["form"]
    p = cfg["params"]
    if form == "lin":
        w = np.float32(p["w"])
        q = w * t + (np.float32(1.0) - w) * g
        return q > np.float32(cfg["thr"])
    if form == "or_gate":
        return (g >= np.float32(p["thr_g"])) | ((g >= np.float32(p["thr_gate"])) &
                                                (t >= np.float32(p["thr_t"])))
    if form == "soft":
        w = np.float32(p["w"])
        gate = np.clip((g - np.float32(p["g0"])) / np.float32(p["g1"] - p["g0"]), 0.0, 1.0)
        q = (np.float32(1.0) - w) * g + w * t * gate
        return q > np.float32(cfg["thr"])
    if form == "logit":
        w = np.float32(p["w"])
        gc = np.clip(g, 1e-4, np.float32(1.0) - 1e-4)
        tc = np.clip(t, 1e-4, np.float32(1.0) - 1e-4)
        x = (np.float32(1.0) - w) * np.log(gc / (np.float32(1.0) - gc)) + \
            w * np.log(tc / (np.float32(1.0) - tc))
        q = (np.float32(1.0) / (np.float32(1.0) + np.exp(-x))).astype(np.float32)
        return q > np.float32(cfg["thr"])
    if form == "mix":
        wt, w1, w2 = np.float32(p["wt"]), np.float32(p["w1"]), np.float32(p["w2"])
        base = wt * t + (np.float32(1.0) - wt) * g
        q = (np.float32(1.0) - w1 - w2) * base
        if w1 > 0:
            q = q + w1 * het["cn"]
        if w2 > 0:
            q = q + w2 * het["sf"]
        return q > np.float32(cfg["thr"])
    if form == "nlogit":
        wt, w1, w2 = np.float32(p["wt"]), np.float32(p["w1"]), np.float32(p["w2"])
        def lg9(x):
            xc = np.clip(x, 1e-4, np.float32(1.0) - 1e-4)
            return np.log(xc / (np.float32(1.0) - xc))
        x = (np.float32(1.0) - w1 - w2) * (wt * lg9(t) + (np.float32(1.0) - wt) * lg9(g))
        if w1 > 0:
            x = x + w1 * lg9(het["cn"])
        if w2 > 0:
            x = x + w2 * lg9(het["sf"])
        q = (np.float32(1.0) / (np.float32(1.0) + np.exp(-x))).astype(np.float32)
        return q > np.float32(cfg["thr"])
    if form == "nsoft":
        wt, w1, w2 = np.float32(p["wt"]), np.float32(p["w1"]), np.float32(p["w2"])
        gate = np.clip((g - np.float32(p["g0"])) / np.float32(p["g1"] - p["g0"]), 0.0, 1.0)
        wb = np.float32(1.0) - w1 - w2
        het_arr = None
        if w1 > 0:
            het_arr = het["cn"]
        if w2 > 0:
            het_arr = het["sf"] if het_arr is None else (het_arr + het["sf"]) * np.float32(0.5)
        q = wb * ((np.float32(1.0) - wt) * g) + (wb * wt) * t * gate
        if het_arr is not None:
            q = q + (w1 + w2) * het_arr * gate
        return q > np.float32(cfg["thr"])
    raise ValueError(form)


def decode(rle, h, w):
    out = np.zeros(h * w, np.uint8)
    s = str(rle).strip()
    if s:
        tk = s.split()
        st = np.asarray(tk[0::2], np.int64) - 1
        ln = np.asarray(tk[1::2], np.int64)
        assert (st >= 0).all() and (ln > 0).all() and (st + ln <= h * w).all()
        for a, b in zip(st.tolist(), (st + ln).tolist()):
            out[a:b] = 1
    return out.reshape((h, w), order="F")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", default="", help="comma list: cand1,cand2")
    args = ap.parse_args()
    set_below_normal()
    import pandas as pd
    from metrics_and_loss import rle_encode

    test = pd.read_csv(ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str})
    test["ID"] = test["ID"].str.zfill(6)
    tids = test.ID.tolist()
    hwT = {str(r.ID): (int(r.height), int(r.width)) for r in test.itertuples(index=False)}
    refs = {k: pd.read_csv(p, dtype={"ID": str}, keep_default_na=False)
            for k, p in REF.items()}
    refm = {k: {r.ID: r.Predicted for r in df.itertuples(index=False)} for k, df in refs.items()}

    exports = {}
    forced = set(x for x in args.force.split(",") if x)

    # ---------- candidate 2 (Experiment A) ----------
    ra = json.loads((OUTD / "expA_report.json").read_text(encoding="utf-8"))
    gate2 = ra["candidate2_gate"]
    if (gate2["passes"] or "cand2" in forced) and not gate2.get("exported_done"):
        fam = gate2["family"]
        e = ra["families"][fam]
        b = e["best"]
        mp = b["map_params"]
        form = {"linear_fine": "lin", "soft_gate": "soft", "logit": "logit"}.get(fam)
        if form is None:
            log("[export] cand2 family is or_gate -> handled separately")
            form = "or_gate"
        if form == "or_gate":
            cfg = {"form": "or_gate", "thr": None,
                   "params": {"thr_g": b["thr_g"], "thr_gate": b["thr_gate"],
                              "thr_t": b["thr_t"]}}
            tag = f"or_g{b['thr_g']:.2f}_gate{b['thr_gate']:.3f}_t{b['thr_t']:.2f}"
        else:
            params = {k: v for k, v in mp.items() if k != "kind"}
            cfg = {"form": form, "thr": float(b["thr"]), "params": params}
            bits = [fam]
            if "w" in params:
                bits.append(f"w{int(round(float(params['w']) * 100)):03d}")
            if "g0" in params:
                bits.append(f"g{int(round(float(params['g0']) * 100)):02d}"
                            f"_{int(round(float(params['g1']) * 100)):02d}")
            bits.append(f"thr{int(round(float(b['thr']) * 1000)):04d}")
            tag = "_".join(bits)
        exports["cand2"] = (cfg, f"sub_today_cand2_gating_{tag}.csv", ra["families"][fam])

    # ---------- candidate 1 (Experiment B) ----------
    rb_path = OUTD / "expB_report.json"
    if rb_path.exists():
        rb = json.loads(rb_path.read_text(encoding="utf-8"))
        gate1 = rb["gate"]
        if gate1["passes"] or "cand1" in forced:
            b = rb["best"]
            spec = b["spec"]
            form = {"lin": "lin", "mix": "mix", "ext": None,
                    "nlogit": "nlogit", "nsoft": "nsoft"}[spec["kind"]]
            params = {k: v for k, v in spec.items() if k not in ("kind", "tag")}
            cfg = {"form": form, "thr": float(b["thr"]), "params": params}
            tag = str(b["tag"]).replace("+", "_").replace(".", "").replace(" ", "")
            exports["cand1"] = (cfg, f"sub_today_cand1_multifamily_{tag}.csv",
                                {"best": b, "nested": rb["nested"], "gate": gate1})

    if not exports:
        log("[export] no candidate clears its gate - nothing written")
        (OUTD / "export_result.json").write_text(json.dumps({"exported": []}, indent=2),
                                                encoding="utf-8")
        return

    results = []
    for name, (cfg, fname, evidence) in exports.items():
        need_het = (["cn"] if cfg.get("params", {}).get("w1", 0) > 0 else []) + \
                   (["sf"] if cfg.get("params", {}).get("w2", 0) > 0 else [])
        out_csv = ROOT / "outputs" / fname
        rows = []
        for i, rid in enumerate(tids, 1):
            g, t, het = load_means(rid, need_het)
            m = fuse(cfg, g, t, het)
            rows.append((rid, rle_encode(m.astype(np.uint8))))
            if i % 100 == 0:
                log(f"  {name} csv {i}/500")
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f, lineterminator="\n")
            wr.writerow(["ID", "Predicted"])
            wr.writerows(rows)

        df = pd.read_csv(out_csv, dtype={"ID": str}, keep_default_na=False)
        empty = 0
        areas, dices = [], {k: [] for k in REF}
        ious = {k: [] for k in REF}
        for r in df.itertuples(index=False):
            h, w = hwT[str(r.ID)]
            m = decode(r.Predicted, h, w)
            ms = int(m.sum())
            empty += int(ms == 0)
            areas.append(float(m.mean()))
            for k in REF:
                mr = decode(refm[k][str(r.ID)], h, w)
                rs = int(mr.sum())
                it = int((m & mr).sum())
                dices[k].append(1.0 if ms + rs == 0 else 2.0 * it / (ms + rs))
                ious[k].append(1.0 if ms + rs - it == 0 else it / (ms + rs - it))
        raw = out_csv.read_bytes()
        val = {"file": fname, "candidate": name, "bytes": len(raw),
               "MB": round(len(raw) / 1e6, 3),
               "physical_lines": raw.count(b"\n") + (0 if raw.endswith(b"\n") else 1),
               "rows": len(df), "empty_images": int(empty),
               "mean_mask_area": float(np.mean(areas)),
               "mean_dice_vs_ref": {k: float(np.mean(v)) for k, v in dices.items()},
               "mean_iou_vs_ref": {k: float(np.mean(v)) for k, v in ious.items()},
               "id_order_ok": df.ID.tolist() == tids,
               "config": cfg, "evidence": evidence}
        assert val["physical_lines"] == 501 and val["rows"] == 500 and val["id_order_ok"]
        log(f"[export] {json.dumps(val)}")
        results.append(val)

    (OUTD / "export_result.json").write_text(
        json.dumps({"exported": results, "generated": now()}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()