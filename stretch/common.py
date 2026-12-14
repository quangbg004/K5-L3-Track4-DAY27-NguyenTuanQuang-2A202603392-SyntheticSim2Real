"""Reproduce CP5 using the same training split, DR seed and budget."""
from pathlib import Path

import numpy as np

from lib.io import load_pack
from lib.model import train_detector_head
from run import ALPHAS, MAX_DAY_DROP
from starter import audit, curation, label_trust, mixing, sim_adapt


def dataset():
    return load_pack(Path(__file__).resolve().parents[1] / "data/my_data")


def split(pack):
    real = pack.real
    val = real["honest_val_mask"].astype(bool)
    x, y = real["emb"], real["label"]
    return x[~val], y[~val], x[val], y[val], real["slice_id"][val]


def pool(pack, iou=0.60, score=0.55):
    g, s = pack.gen, pack.sim
    trust, _ = label_trust.filter_label_trust(g, iou, score)
    mask, _ = curation.dedup_and_decontaminate(g["emb"], trust, split(pack)[2])
    x, y, _ = sim_adapt.sanitize_sim_pool(s["emb"], s["label"])
    stats = sim_adapt.estimate_real_gap(x, pack.real["unlabeled_night_rain_emb"])
    adapted = sim_adapt.apply_targeted_dr(x, stats, seed=12)
    return np.vstack((g["emb"][mask], adapted)), np.concatenate((g["label"][mask], y))


def sweep(pack, sx, sy):
    x, y, vx, vy, slices = split(pack)
    rows = []
    for alpha in ALPHAS:
        args = mixing.make_same_budget_mix(x, y, sx, sy, alpha)
        assert np.isclose(args[2].sum(), len(y))
        p = train_detector_head(*args).predict_proba(vx)
        metrics = audit.slice_metrics(vy, p, slices)["per_slice"]
        rows.append(dict(alpha=alpha, night_rain_recall=metrics["night_rain"]["recall"],
                         day_clear_f1=metrics["day_clear"]["f1"],
                         day_clear_recall=metrics["day_clear"]["recall"],
                         probabilities=p))
    choice = mixing.select_mix_ratio(rows, MAX_DAY_DROP)
    selected = next(row for row in rows if row["alpha"] == choice["selected_alpha"])
    cal = mixing.calibrate_decision_threshold(vy, selected["probabilities"], slices)
    return rows, choice["selected_alpha"], cal
