"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    errs = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if int(np.sum(m)) > 0:
            errs.append(m.sum() / n * abs(float(np.mean(y[m])) - float(np.mean(p[m]))))
    return float(sum(errs))


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not 0 <= alpha <= 0.95:
        raise ValueError("alpha phải thuộc [0, 0.95]")
    budget = len(real_y)
    if alpha == 0 or not len(synth_y):
        return real_X.copy(), real_y.copy(), np.ones(budget)
    weights = np.concatenate((np.full(budget, 1 - alpha),
                              np.full(len(synth_y), alpha * budget / len(synth_y))))
    return np.vstack((real_X, synth_X)), np.concatenate((real_y, synth_y)), weights


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    def guard(row):
        return row.get("day_clear_f1", row["day_clear_recall"])

    base = min(sweep_rows, key=lambda row: row["alpha"])
    floor = guard(base) - max_day_drop
    eligible, rejected = [], []
    for row in sweep_rows:
        valid = (guard(row) + 1e-12 >= floor and
                 row["day_clear_recall"] + 1e-12 >= base["day_clear_recall"] - max_day_drop)
        (eligible if valid else rejected).append(row)
    peak = max(r["night_rain_recall"] for r in eligible)
    best = min((r for r in eligible if peak - r["night_rain_recall"] <= 1e-9),
               key=lambda r: r["alpha"])
    return dict(selected_alpha=best["alpha"], baseline_day_clear_f1=guard(base),
                min_allowed_day_clear_f1=floor, selected_day_clear_f1=guard(best),
                selected_night_rain_recall=best["night_rain_recall"],
                selected_day_clear_recall=best["day_clear_recall"],
                eligible_alphas=[r["alpha"] for r in eligible],
                rejected_alphas=[r["alpha"] for r in rejected])


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    from starter.audit import _binary_prf

    negative = (slice_ids == 0) & (y_true == 0)
    night = slice_ids == 3
    rows = []
    for i in range(3, 18):
        pred = y_prob >= i / 20
        fpr = float(pred[negative].mean()) if negative.any() else 0.0
        metrics = _binary_prf(y_true[night], pred[night])
        rows.append(dict(threshold=i / 20, day_clear_fpr=fpr,
                         night_rain_f1=metrics["f1"], night_rain_recall=metrics["recall"]))
    limit = max(max_day_fpr, min(r["day_clear_fpr"] for r in rows))
    valid = [r for r in rows if r["day_clear_fpr"] <= limit]
    peak = max(r["night_rain_f1"] for r in valid)
    return min((r for r in valid if peak - r["night_rain_f1"] <= 1e-9),
               key=lambda r: abs(round(20 * r["threshold"]) - 10))


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import DetectorHead, train_detector_head
    from starter import audit, curation, label_trust, sim_adapt

    trusted, _ = label_trust.filter_label_trust(gen_pack)
    keep, _ = curation.dedup_and_decontaminate(gen_pack["emb"], trusted, real_val_X)
    gx, gy = gen_pack["emb"][keep], gen_pack["label"][keep]
    sx, sy, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels)
    if len(sy) and len(real_unlabeled_nr):
        gap = sim_adapt.estimate_real_gap(sx, real_unlabeled_nr)
        # Average over several dropout patterns without increasing the training budget.
        sx = np.vstack([sim_adapt.apply_targeted_dr(sx, gap, seed=i) for i in range(3)])
        sy = np.tile(sy, 3)

    day, night = real_val_slices == 0, real_val_slices == 3
    base = train_detector_head(real_train_X, real_train_y)
    baseline = audit._binary_prf(real_val_y[day], base.predict(real_val_X[day]))["f1"]
    best_score = -np.inf
    best = None
    sources = [(gx, gy), (sx, sy), (np.vstack((gx, sx)), np.concatenate((gy, sy)))]
    models = [base]
    for x, y in sources:
        if not len(y):
            continue
        # Limit the influence of a small minority class on individual weights.
        counts = np.bincount(y.astype(int), minlength=2)
        balance = np.sqrt(len(y) / np.maximum(1, 2 * counts[y.astype(int)]))
        for alpha in (0.15, 0.30, 0.45, 0.60, 0.75):
            xm, ym, weights = make_same_budget_mix(real_train_X, real_train_y, x, y, alpha)
            weights[-len(y):] *= balance / balance.mean()
            # Test extra weight on real night-rain examples at fixed real budget.
            for factor in (1, 3, 8):
                real_weights = np.where(real_train_slices == 3, factor, 1.0)
                weights[:len(real_weights)] = (1 - alpha) * real_weights / real_weights.mean()
                head = train_detector_head(xm, ym, weights)
                models.append(head)

    for model in models:
        # Prefer thresholds near 0.5 when the difference in validation F1 is small.
        probs = model.predict_proba(real_val_X)
        for t in np.arange(10, 31) / 40:
            pred = probs >= t
            dc = audit._binary_prf(real_val_y[day], pred[day])["f1"]
            nr = audit._binary_prf(real_val_y[night], pred[night])["f1"]
            score = nr + 0.3 * dc - 10 * max(0, baseline - dc - 0.02) - 0.08 * abs(t - 0.5)
            if score > best_score:
                best_score = score
                best = model, t

    # Temperature scaling changes confidence while preserving the selected decision boundary.
    model, threshold = best

    def log_loss(temp):
        logits = (real_val_X @ model.w + model.b) / temp
        return np.sum(np.logaddexp(0, logits) - real_val_y * logits)

    temperature = min((1.0, 0.65, 0.8, 1.25, 1.5), key=log_loss)
    scaled = DetectorHead(model.w / temperature, model.b / temperature)
    odds = threshold / (1 - threshold)
    return dict(w=scaled.w, b=float(scaled.b), threshold=float(1 / (1 + odds ** (-1 / temperature))))
