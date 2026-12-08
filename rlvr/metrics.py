"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_finite_real(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, and k must be ints")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Must satisfy 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, and families must be non-empty dicts with identical keys")

    by_family: dict[str, list[str]] = {}
    deltas: dict[str, float] = {}
    for item_id in a:
        if not _is_nonempty_str(item_id):
            raise ValueError("All IDs must be non-empty strings")
        va, vb, fam = a[item_id], b[item_id], families[item_id]
        if not (_is_finite_real(va) and _is_finite_real(vb)):
            raise ValueError("Values in a and b must be finite real numbers")
        if not _is_nonempty_str(fam):
            raise ValueError("All family names must be non-empty strings")
        deltas[item_id] = float(va) - float(vb)
        by_family.setdefault(fam, []).append(item_id)

    family_deltas = [
        [deltas[item_id] for item_id in sorted(by_family[fam])]
        for fam in sorted(by_family)
    ]
    total_n = len(deltas)
    point_estimate = sum(deltas.values()) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for group in family_deltas:
            m = len(group)
            for _ in range(m):
                total += group[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return point_estimate, boot_means[lo_idx], boot_means[hi_idx]


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if isinstance(k_list, (str, bytes, dict)):
        raise ValueError("k_list must be a sequence of unique positive ints")
    try:
        ks = list(k_list)
    except TypeError as exc:
        raise ValueError("k_list must be an iterable of unique positive ints") from exc
    if not all(_is_int(k) and k >= 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list must contain unique positive ints")

    if not isinstance(rows, list):
        raise ValueError("rows must be a list of dicts")
    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = {}
    pair_family: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = {}
    pair_normal: dict[tuple[str, str], list[int]] = {}
    pair_greedy_count: dict[tuple[str, str], int] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        item_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(item_id)):
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bool")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_int(length) or length < 0:
            raise ValueError("length must be a non-negative int")

        pair = (ckpt, item_id)
        if pair in pair_family:
            if pair_family[pair] != fam:
                raise ValueError(f"Conflicting family for {pair}")
        else:
            pair_family[pair] = fam
            pair_samples[pair] = set()
            pair_normal[pair] = []
            pair_greedy_count[pair] = 0

        if sample_idx in pair_samples[pair]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for {pair}")
        pair_samples[pair].add(sample_idx)

        if greedy:
            pair_greedy_count[pair] += 1
        else:
            pair_normal[pair].append(correct)

        by_ckpt.setdefault(ckpt, []).append(row)

    for pair in pair_family:
        if pair_greedy_count[pair] != 1:
            raise ValueError(f"Expected exactly 1 greedy sample for {pair}, got {pair_greedy_count[pair]}")
        n_normal = len(pair_normal[pair])
        if n_normal < 1:
            raise ValueError(f"Expected at least 1 non-greedy sample for {pair}")
        for k in ks:
            if k > n_normal:
                raise ValueError(f"k={k} exceeds number of non-greedy samples {n_normal} for {pair}")

    def _agg(ckpt: str, subset_rows: list[dict], subset_ids: list[str]) -> dict:
        out: dict[str, float] = {}
        for k in ks:
            out[f"pass_at_{k}"] = sum(
                pass_at_k(len(pair_normal[(ckpt, item_id)]), sum(pair_normal[(ckpt, item_id)]), k)
                for item_id in subset_ids
            ) / len(subset_ids)
        greedy_rows = [r for r in subset_rows if r["greedy"]]
        out["greedy_accuracy"] = sum(r["correct"] for r in greedy_rows) / len(greedy_rows)
        total = len(subset_rows)
        out["format_rate"] = sum(1 for r in subset_rows if r["formatted"]) / total
        out["truncation_rate"] = sum(1 for r in subset_rows if r["truncated"]) / total
        out["mean_length"] = sum(r["length"] for r in subset_rows) / total
        return out

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt):
        ckpt_rows = by_ckpt[ckpt]
        ckpt_ids = sorted({r["id"] for r in ckpt_rows})
        summary = _agg(ckpt, ckpt_rows, ckpt_ids)
        fam_rows: dict[str, list[dict]] = {}
        for r in ckpt_rows:
            fam_rows.setdefault(r["family"], []).append(r)
        summary["by_family"] = {
            fam: _agg(ckpt, fam_rows[fam], sorted({r["id"] for r in fam_rows[fam]}))
            for fam in sorted(fam_rows)
        }
        result[ckpt] = summary
    return result
