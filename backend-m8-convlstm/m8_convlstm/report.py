"""Turn the cross-validation results into plain tables (pooled over folds, mean over seeds)."""
from __future__ import annotations

import numpy as np

from m8_convlstm.data import HORIZON_NAMES
from m8_convlstm.labels import LEVEL_NAMES
from m8_convlstm.metrics import scores


def _methods(results: dict) -> list[str]:
    return list(results["folds"][0]["result"].keys())


def pooled_confusion(results: dict, method: str, horizon: str) -> np.ndarray:
    return sum(f["result"][method]["confusion"][horizon] for f in results["folds"])


def group(methods: list[str]) -> dict[str, list[str]]:
    """{'convlstm': ['convlstm_s0', ...], 'majority': ['majority']}"""
    out: dict[str, list[str]] = {}
    for m in methods:
        out.setdefault(m.split("_s")[0] if "_s" in m else m, []).append(m)
    return out


def accuracy_table(results: dict) -> str:
    lines = ["Pooled over all test videos (each video is tested once). Macro-F1 averages the F1 of the classes",
             "that occur; recall per class = share of that class found. 'n' = test windows with a known label.", ""]
    for name, members in group(_methods(results)).items():
        lines.append(f"[{name}]" + (f"  ({len(members)} seeds, mean of seeds)" if len(members) > 1 else ""))
        for h in HORIZON_NAMES:
            per_seed = [scores(pooled_confusion(results, m, h)) for m in members]
            f1 = [s["macro_f1"] for s in per_seed if s["macro_f1"] is not None]
            recall = {c: [s["per_class"][c]["recall"] for s in per_seed if s["per_class"][c]["recall"] is not None]
                      for c in range(3)}
            spread = f" (std {np.std(f1):.3f})" if len(f1) > 1 else ""
            parts = [f"{LEVEL_NAMES[c]} {np.mean(r):.2f}" if r else f"{LEVEL_NAMES[c]} n/a" for c, r in recall.items()]
            lines.append(f"  {h:5} macro-F1 {np.mean(f1):.3f}{spread}   recall: " + ", ".join(parts)
                         + f"   n={per_seed[0]['n']}")
        lines.append("")
    return "\n".join(lines)


def confusion_text(results: dict, method: str, horizon: str) -> str:
    m = pooled_confusion(results, method, horizon)
    names = [LEVEL_NAMES[i] for i in range(3)]
    rows = ["true \\ predicted  " + "  ".join(f"{n:>9}" for n in names)]
    rows += [f"{names[i]:>16}  " + "  ".join(f"{m[i, j]:9d}" for j in range(3)) for i in range(3)]
    return "\n".join(rows)


def early_table(results: dict) -> str:
    lines = ["Early warning, pooled over all test videos. 'caught' = an alarm was raised within 10 s before the onset;",
             "lead = seconds between the earliest such alarm and the onset (median over caught onsets);",
             "false alarm episodes are runs of alarms with no event in the next 10 s, per minute of test video.", ""]
    for name, members in group(_methods(results)).items():
        if name in ("majority", "persistence_reference"):
            continue
        lines.append(f"[{name}]" + (f"  (seed {members[0].split('_s')[1]} shown first; all seeds averaged)" if len(members) > 1 else ""))
        keys = results["folds"][0]["result"][members[0]]["early"].keys()
        for key in keys:
            tot_on, caught, leads, fa, minutes, delays = [], [], [], [], [], []
            for m in members:
                rows = [r for f in results["folds"] for r in f["result"][m]["early"][key]]
                tot_on.append(sum(r["onsets"] for r in rows))
                caught.append(sum(r["caught"] for r in rows))
                leads.append([x for r in rows for x in r["lead_times_s"]])
                delays.append([d for r in rows for d in r["delays_after_onset_s"]])
                fa.append(sum(r["false_alarm_episodes"] for r in rows))
                minutes.append(sum(r["minutes"] for r in rows))
            med = [float(np.median(l)) if l else float("nan") for l in leads]
            if tot_on[0] == 0:
                continue
            seen = [d for d in delays[0] if d is not None]
            delay_text = (f"alarm after onset in {len(seen)}/{len(delays[0])}, median delay {np.median(seen):.1f} s"
                          if seen else "no alarm within 10 s after onset")
            lines.append(f"  {key:16} onsets {tot_on[0]:3d}  caught {np.mean(caught):5.1f}  "
                         f"median lead {np.nanmean(med):4.1f} s  false alarm episodes/min {np.mean(fa) / minutes[0]:.2f}  | {delay_text}")
        lines.append("")
    return "\n".join(lines)
