"""Does a LONGER memory (5 s or 10 s of history instead of 1.6 s) and more training data help early prediction?

    python scripts/longmemory_experiment.py --windows 25 50

Training data: PSCS-I Train videos + all MED videos (panic labels). Scoring: PSCS-I Validation and Test videos
(never used for training). Same report as scripts/pscs_experiment.py (macro-F1 per horizon, onsets, alarms, false alarms).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend-m8-convlstm")); sys.path.insert(0, str(ROOT / "backend-m8-convlstm" / "scripts"))
sys.path.append(str(ROOT / "icbps-backend-m1-m2"))
import torch

from cross_test import med_videos  # noqa: E402
from m8_convlstm.data import WindowSet, channel_statistics  # noqa: E402
from m8_convlstm.train import baseline_predict, fit, majority_predictions, persistence_predictions, predict, save_model  # noqa: E402
from pscs_experiment import MODELS, load_all, report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="+", default=[25, 50])
    ap.add_argument("--hidden", type=int, nargs="+", default=[32, 32])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    hidden = tuple(a.hidden)
    data = load_all()
    train_v = [v for v, s, _ in data if s == "Train"] + list(med_videos())
    out = [f"Long-memory experiment, hidden {hidden}, epochs {a.epochs}: training = PSCS-I Train ({sum(s == 'Train' for _, s, _ in data)}) + MED ({len(med_videos())}) videos",
           "scoring on PSCS-I Validation and Test only (SIMULATED footage; Safe/Dangerous labels)"]
    mean, std = channel_statistics(train_v)
    for window in a.windows:
        out.append(f"\n===== memory {window} steps = {window / 5:.1f} s =====")
        train = WindowSet(train_v, window=window)
        lstm = fit("convlstm", train, a.epochs, 0, mean, std, lambda m: print(m, flush=True), fraction=0.4, hidden=hidden)
        save_model(lstm, mean, std, hidden, MODELS / f"long{window}_h{'-'.join(map(str, hidden))}.pt")
        logistic = fit("baseline", train, 100, 0, mean, std, lambda m: None)
        for split in ("Validation", "Test"):
            sel = [(v, k) for v, s, k in data if s == split]
            videos, kinds = [v for v, _ in sel], [k for _, k in sel]
            w = WindowSet(videos, window=window)
            preds = {"majority": majority_predictions(train, w), "persistence_reference": persistence_predictions(w),
                     "baseline": baseline_predict(logistic, w), "convlstm": predict(lstm, w, mean, std, "convlstm")}
            report(f"{split} (memory {window} steps)", videos, kinds, preds, w, out)
        (ROOT / "evidence" / "M8_longmemory_results.txt").write_text("\n".join(out), encoding="utf-8")
        print("\n".join(out[-30:]), flush=True)


if __name__ == "__main__":
    main()
