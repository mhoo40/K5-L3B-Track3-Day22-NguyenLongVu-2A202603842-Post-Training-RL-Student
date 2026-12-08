"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from rlvr.prompting import prompt_hash

_VALID_SPLITS = {"train_pool", "dev", "heldout"}
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_passrates(passrates: list[dict]) -> list[tuple[str, str, int]]:
    if isinstance(passrates, (str, bytes, dict)):
        raise ValueError("passrates must be a sequence of dicts")
    try:
        items = list(passrates)
    except TypeError as exc:
        raise ValueError("passrates must be an iterable of dicts") from exc

    seen_ids: set[str] = set()
    validated: list[tuple[str, str, int]] = []
    for row in items:
        if not isinstance(row, dict):
            raise ValueError("Each passrate row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(row_id):
            raise ValueError("Each row must have a non-empty str id")
        if not _is_nonempty_str(family):
            raise ValueError("Each row must have a non-empty str family")
        if not _is_int(c) or not (0 <= c <= 8):
            raise ValueError("Each row must have an int c in [0, 8]")
        if "n" in row:
            row_n = row["n"]
            if not _is_int(row_n) or row_n != 8:
                raise ValueError("Optional field 'n' must be int 8")
        if row_id in seen_ids:
            raise ValueError(f"Duplicate id in passrates: {row_id!r}")
        seen_ids.add(row_id)
        validated.append((row_id, family, c))
    return validated


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr must be a str")

    n = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and expr[pos].isspace():
            pos += 1

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while True:
            skip_ws()
            if pos < n and expr[pos] in "+-":
                op = expr[pos]
                pos += 1
                right = parse_term()
                if op == "+" and right < left:
                    left, right = right, left
                left = f"({left}{op}{right})"
            else:
                break
        return left

    def parse_term() -> str:
        nonlocal pos
        left = parse_factor()
        while True:
            skip_ws()
            if pos < n and expr[pos] == "*":
                pos += 1
                right = parse_factor()
                if right < left:
                    left, right = right, left
                left = f"({left}*{right})"
            else:
                break
        return left

    def parse_factor() -> str:
        nonlocal pos
        skip_ws()
        if pos >= n:
            raise ValueError("Unexpected end of expression")

        ch = expr[pos]
        if ch == "(":
            pos += 1
            val = parse_expr()
            skip_ws()
            if pos >= n or expr[pos] != ")":
                raise ValueError("Missing closing parenthesis")
            pos += 1
            return val

        start = pos
        if ch == "-":
            pos += 1
            if pos >= n or not ("0" <= expr[pos] <= "9"):
                raise ValueError("Unary minus must immediately precede an ASCII digit")

        digit_start = pos
        while pos < n and "0" <= expr[pos] <= "9":
            pos += 1
        if pos == digit_start:
            raise ValueError(f"Unexpected character {ch!r} at position {start}")

        return str(int(expr[start:pos]))

    result = parse_expr()
    skip_ws()
    if pos != n:
        raise ValueError(f"Unexpected trailing character {expr[pos]!r} at position {pos}")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if isinstance(rows, (str, bytes, dict)):
        raise ValueError("rows must be a sequence of dicts")
    try:
        row_list = list(rows)
    except TypeError as exc:
        raise ValueError("rows must be an iterable of dicts") from exc

    if isinstance(heldout_families, (str, bytes, dict)):
        raise ValueError("heldout_families must be an iterable of non-empty strings")
    try:
        heldout_list = list(heldout_families)
    except TypeError as exc:
        raise ValueError("heldout_families must be an iterable of non-empty strings") from exc
    if not all(_is_nonempty_str(fam) for fam in heldout_list):
        raise ValueError("All heldout_families entries must be non-empty strings")
    heldout_set = set(heldout_list)

    prepared: list[tuple[tuple[str, int, str], str, str, str, str, dict]] = []
    for row in row_list:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")

        if not _is_nonempty_str(row_id):
            raise ValueError("Row id must be a non-empty str")
        if not _is_nonempty_str(family):
            raise ValueError("Row family must be a non-empty str")
        if not isinstance(expr, str):
            raise ValueError("Row expr must be a str")
        if (
            not isinstance(prompt, list)
            or len(prompt) == 0
            or not all(
                isinstance(msg, dict)
                and _is_nonempty_str(msg.get("role"))
                and isinstance(msg.get("content"), str)
                for msg in prompt
            )
        ):
            raise ValueError("Row prompt must be a non-empty list of message dicts")
        if not isinstance(split, str) or split not in _VALID_SPLITS:
            raise ValueError(f"Invalid split: {split!r}")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if split not in {"train_pool", "dev"}:
                raise ValueError(f"Non-heldout family {family!r} cannot have split {split!r}")
            target_split = split

        fp = expr_fingerprint(expr)
        try:
            p_hash = prompt_hash(prompt)
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("Row must be JSON-serializable") from exc

        sort_key = (row_id, _SPLIT_PRIORITY[target_split], canonical_row)
        prepared.append((sort_key, row_id, p_hash, fp, target_split, row))

    prepared.sort(key=lambda item: item[0])

    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()
    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}

    for _, row_id, p_hash, fp, target_split, row in prepared:
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        result[target_split].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p must be a finite real number in [0, 1]")
    p_val = float(p)
    if not math.isfinite(p_val) or not (0.0 <= p_val <= 1.0):
        raise ValueError("p must be finite and in [0, 1]")
    if not _is_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    if G == 1 or p_val == 0.0 or p_val == 1.0:
        return 1.0
    return float((p_val ** G) + ((1.0 - p_val) ** G))


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if not _is_int(n) or n < 0:
        raise ValueError("n must be a non-negative int")
    if not _is_int(lo) or not _is_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must be ints satisfying 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be a bool")

    validated = _validate_passrates(passrates)
    eligible = [item for item in validated if lo <= item[2] <= hi]
    if len(eligible) < n:
        raise ValueError(f"Not enough eligible rows: need {n}, got {len(eligible)}")
    if n == 0:
        return []

    eligible.sort(key=lambda item: (abs(item[2] - 4), item[0]))
    if not per_family:
        return [item[0] for item in eligible[:n]]

    by_family: dict[str, deque[str]] = {}
    for row_id, family, _ in eligible:
        by_family.setdefault(family, deque()).append(row_id)

    selected: list[str] = []
    family_names = sorted(by_family)
    while len(selected) < n:
        for family in family_names:
            queue = by_family[family]
            if queue:
                selected.append(queue.popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    if not _is_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    validated = _validate_passrates(passrates)
    c_by_id = {row_id: c for row_id, _, c in validated}

    if isinstance(ids, (str, bytes, dict)):
        raise ValueError("ids must be a sequence of strings")
    try:
        id_list = list(ids)
    except TypeError as exc:
        raise ValueError("ids must be an iterable of strings") from exc

    seen_req: set[str] = set()
    for item_id in id_list:
        if not _is_nonempty_str(item_id):
            raise ValueError("Each id in ids must be a non-empty str")
        if item_id in seen_req:
            raise ValueError(f"Duplicate id in ids: {item_id!r}")
        if item_id not in c_by_id:
            raise ValueError(f"Missing id in passrates: {item_id!r}")
        seen_req.add(item_id)

    if not id_list:
        return 0.0
    total = sum(zero_std_prob(c_by_id[item_id] / 8.0, G) for item_id in id_list)
    return total / len(id_list)
