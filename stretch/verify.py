"""Independent checks and controls for the report, run with python -m stretch.verify."""
import json
from pathlib import Path

import numpy as np

from lib.model import train_detector_head
from starter.mixing import make_same_budget_mix
from stretch.common import dataset, pool, split


def main():
    pack = dataset()
    x, y, vx, vy, slices = split(pack)
    r, g = pack.real, pack.gen
    train = ~r["honest_val_mask"].astype(bool)
    rare = int(np.count_nonzero(r["slice_id"][train] == 3))
    other = len(y) - rare
    ess = (other + 15 * rare) ** 2 / (other + 225 * rare)
    results = Path(__file__).resolve().parents[1] / "results"
    cp3 = json.loads((results / "cp3_curation.json").read_text(encoding="utf8"))
    assert abs(ess - cp3["oversample_15x_ess"]) < 1e-6
    print("Train, night rain, ESS", len(y), rare, ess)

    candidate = json.loads((results / "candidate_v2.json").read_text(encoding="utf8"))
    logits = vx @ np.array(candidate["weights"]) + candidate["bias"]
    predictions = {
        "candidate": 1 / (1 + np.exp(-logits)) >= candidate["calibrated_threshold"]
    }
    for name, alpha, sx, sy in (("gen only", 0.30, g["emb"], g["label"]),
                                 ("high alpha", 0.85, *pool(pack))):
        head = train_detector_head(*make_same_budget_mix(x, y, sx, sy, alpha))
        predictions[name] = head.predict(vx).astype(bool)

    for name, pred in predictions.items():
        for code, group in [(0, "day_clear"), (3, "night_rain")]:
            mask = slices == code
            tp = int(np.sum(mask & pred & (vy == 1)))
            fp = int(np.sum(mask & pred & (vy == 0)))
            fn = int(np.sum(mask & ~pred & (vy == 1)))
            recall = tp / max(1, tp + fn)
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            print(name, group, "TP/FP/FN", tp, fp, fn, "Recall/F1", recall, f1)
            if name == "candidate":
                expected = candidate["val_per_slice"][group]
                assert abs(recall - expected["recall"]) < 1e-6
                assert abs(f1 - expected["f1"]) < 1e-6


if __name__ == "__main__":
    main()
