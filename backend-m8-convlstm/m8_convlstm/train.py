"""Train and test the ConvLSTM and the baselines with cross-validation over whole videos."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from m8_convlstm.data import (HORIZON_NAMES, HORIZONS, WindowSet, channel_statistics, standardise)
from m8_convlstm.metrics import confusion, early_warning, scores
from m8_convlstm.model import CrowdConvLSTM, LogisticBaseline, summary_features


def class_weights(targets: np.ndarray, n_classes: int = 3) -> torch.Tensor:
    """Rarer classes get larger weights (computed on training targets only)."""
    valid = targets[targets >= 0]
    counts = np.bincount(valid, minlength=n_classes).astype(np.float64)
    weights = np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)
    return torch.tensor(weights, dtype=torch.float32)


def loss_fn(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Cross-entropy summed over the horizon heads; target -1 is ignored."""
    ce = nn.CrossEntropyLoss(weight=weight, ignore_index=-1)
    return sum(ce(logits[:, j], target[:, j]) for j in range(logits.shape[1]))


def batches(n: int, size: int, rng: np.random.Generator | None):
    order = rng.permutation(n) if rng is not None else np.arange(n)
    for start in range(0, n, size):
        yield order[start:start + size]


def predict(model, windows: WindowSet, mean, std, kind: str, batch: int = 256) -> np.ndarray:
    """Predicted level per window and horizon: (n_windows, n_heads)."""
    model.eval()
    out = []
    with torch.no_grad():
        for idx in batches(len(windows), batch, None):
            raw = torch.from_numpy(windows.inputs(idx))
            if kind == "convlstm":
                logits = model(torch.from_numpy(standardise(raw.numpy(), mean, std)))
            else:
                logits = model(summary_features(raw))
            out.append(logits.argmax(dim=2).numpy())
    return np.concatenate(out)


def fit(kind: str, train: WindowSet, epochs: int, seed: int, mean, std, log=print, fraction: float = 1.0,
        hidden: tuple[int, ...] = (16, 16)):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    weight = class_weights(train.target)
    target_all = torch.from_numpy(train.target)
    if kind == "convlstm":
        model = CrowdConvLSTM(hidden=hidden, n_heads=len(train.horizons))
        optimiser = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
        size = 64
    else:
        # the baseline needs scaled summary features: fit the scaling on the training windows
        feats = torch.cat([summary_features(torch.from_numpy(train.inputs(i)))
                           for i in batches(len(train), 512, None)])
        f_mean, f_std = feats.mean(0), feats.std(0).clamp_min(1e-8)
        model = LogisticBaseline(n_heads=len(train.horizons))
        model.scale = (f_mean, f_std)
        optimiser = torch.optim.Adam(model.parameters(), lr=5e-2)
        size = 512
    for epoch in range(epochs):
        model.train()
        total = 0.0
        subset = rng.permutation(len(train))[: max(1, int(len(train) * fraction))]  # each epoch uses a random share
        for idx in (subset[i:i + size] for i in range(0, len(subset), size)):
            raw = torch.from_numpy(train.inputs(idx))
            if kind == "convlstm":
                logits = model(torch.from_numpy(standardise(raw.numpy(), mean, std)))
            else:
                logits = model((summary_features(raw) - model.scale[0]) / model.scale[1])
            loss = loss_fn(logits, target_all[idx], weight)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * len(idx)
        if epoch % 5 == 0 or epoch == epochs - 1:
            log(f"    {kind} epoch {epoch + 1}/{epochs} loss {total / len(subset):.4f}")
    return model


def baseline_predict(model, windows: WindowSet) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for idx in batches(len(windows), 512, None):
            feats = (summary_features(torch.from_numpy(windows.inputs(idx))) - model.scale[0]) / model.scale[1]
            out.append(model(feats).argmax(dim=2).numpy())
    return np.concatenate(out)


def evaluate_fold(test_videos, preds: dict[str, np.ndarray], windows: WindowSet) -> dict:
    """Confusion matrices per method and horizon, plus early-warning numbers per video."""
    result = {}
    for method, pred in preds.items():
        result[method] = {"confusion": {}, "early": {}}
        for j, name in enumerate(HORIZON_NAMES):
            result[method]["confusion"][name] = confusion(windows.target[:, j], pred[:, j])
        for j, h in enumerate(HORIZONS):
            for level in (1, 2):
                rows = []
                for k, video in enumerate(test_videos):
                    mine = windows.owner == k
                    rows.append(early_warning(video.y, windows.end[mine], pred[mine, j] >= level, h, level))
                result[method]["early"][f"{HORIZON_NAMES[j]}|level>={level}"] = rows
    return result


def persistence_predictions(windows: WindowSet) -> np.ndarray:
    """Reference only: predict that the future equals the TRUE current level (uses the true answer)."""
    now = windows.target[:, 0]
    return np.repeat(np.where(now >= 0, now, 0)[:, None], len(windows.horizons), axis=1)


def majority_predictions(train: WindowSet, test: WindowSet) -> np.ndarray:
    valid = train.target[train.target >= 0]
    majority = int(np.bincount(valid, minlength=3).argmax())
    return np.full((len(test), len(test.horizons)), majority)


def run_cv(videos, folds, epochs: int = 20, seeds=(0,), log=print, hidden: tuple[int, ...] = (16, 16)) -> dict:
    """Train every method on each fold's training videos and test on its held-out videos."""
    by_number = {v.number: v for v in videos}
    all_results = []
    for f, test_numbers in enumerate(folds):
        started = time.time()
        train_videos = [v for n, v in by_number.items() if n not in test_numbers]
        test_videos = [by_number[n] for n in test_numbers if n in by_number]
        train, test = WindowSet(train_videos), WindowSet(test_videos)
        mean, std = channel_statistics(train_videos)
        log(f"fold {f + 1}/{len(folds)}: test videos {test_numbers}, {len(train)} train / {len(test)} test windows")
        preds = {"majority": majority_predictions(train, test), "persistence_reference": persistence_predictions(test)}
        for seed in seeds:
            logistic = fit("baseline", train, 150, seed, mean, std, log)
            preds[f"baseline_s{seed}"] = baseline_predict(logistic, test)
            lstm = fit("convlstm", train, epochs, seed, mean, std, log, fraction=0.5, hidden=hidden)
            preds[f"convlstm_s{seed}"] = predict(lstm, test, mean, std, "convlstm")
        res = evaluate_fold(test_videos, preds, test)
        all_results.append({"fold": f, "test_videos": test_numbers, "result": res})
        log(f"  fold done in {time.time() - started:.0f} s")
    return {"folds": all_results, "epochs": epochs, "seeds": list(seeds)}


def save_model(model, mean, std, hidden, path) -> None:
    """Save weights together with the scaling that must be reused at prediction time."""
    torch.save({"state": model.state_dict(), "mean": torch.from_numpy(mean), "std": torch.from_numpy(std),
                "hidden": tuple(hidden), "n_heads": model.n_heads}, path)


def load_model(path):
    """Returns (model in eval mode, mean, std)."""
    saved = torch.load(path, weights_only=True)
    model = CrowdConvLSTM(hidden=tuple(saved["hidden"]), n_heads=saved["n_heads"])
    model.load_state_dict(saved["state"])
    model.eval()
    return model, saved["mean"].numpy(), saved["std"].numpy()


def predict_probabilities(model, x: np.ndarray, mean, std, window: int = 8, batch: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities for every window of one video's features x (T, 3, H, W).

    Returns (ends, probabilities (n_windows, n_heads, n_classes)); ends[i] is the last step of window i.
    """
    ends = np.arange(window - 1, len(x))
    out = []
    with torch.no_grad():
        for start in range(0, len(ends), batch):
            idx = ends[start:start + batch]
            raw = np.stack([x[e - window + 1: e + 1] for e in idx])
            out.append(torch.softmax(model(torch.from_numpy(standardise(raw, mean, std))), dim=2).numpy())
    return ends, np.concatenate(out) if out else np.zeros((0, model.n_heads, model.n_classes))
