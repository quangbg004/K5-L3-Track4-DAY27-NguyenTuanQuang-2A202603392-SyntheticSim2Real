"""Run from the repository root with python -m stretch.tune_trust."""
from starter.label_trust import filter_label_trust, audit_filter_quality
from stretch.common import dataset, pool, sweep


def tune(g):
    # Among equally good audit results, prefer higher precision then greater yield.
    candidates = []
    for i in range(10, 91, 5):
        for j in range(10, 91, 5):
            keep, report = filter_label_trust(g, i / 100, j / 100)
            q = audit_filter_quality(keep, g["audit_mask"], g["audit_is_clean"])
            precision = q["clean_precision_kept"]
            if precision >= 0.98:
                candidates.append((q["kept_in_audit"], precision, report["kept"], i, j))
    if not candidates:
        raise ValueError("No thresholds meet the audit precision constraint")
    _, _, _, i, j = max(candidates)
    return i / 100, j / 100


def main():
    pack = dataset()
    g = pack.gen
    recalls = []
    for thresholds in [(0.60, 0.55), tune(g)]:
        keep, report = filter_label_trust(g, *thresholds)
        quality = audit_filter_quality(keep, g["audit_mask"], g["audit_is_clean"])
        x, y = pool(pack, *thresholds)
        _, alpha, cal = sweep(pack, x, y)
        recalls.append(cal["night_rain_recall"])
        print(thresholds, report["kept"], quality, len(y), alpha, cal)
    print(f"Recall change (percentage points): {100 * (recalls[1] - recalls[0]):+.2f}")


if __name__ == "__main__":
    main()
