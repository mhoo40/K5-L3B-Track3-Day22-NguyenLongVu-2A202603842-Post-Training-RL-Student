"""Online Dynamic Sampling of DAPO as a pure-Python batch planner.

`gpu/dynamic_sampling.py` gọi đúng lớp này bên trong GRPOTrainer: mỗi vòng sinh, trainer đưa
reward từng nhóm vào `offer`, hỏi `done` để biết có cần sinh thêm prompt mới không, rồi lấy
`take` để ghép batch huấn luyện. Lớp không biết gì về tensor hay model, nên chấm được trên CPU.
"""


import math


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def is_signal_group(rewards: list[float], tol: float = 1e-6) -> bool:
    """Trả True nếu nhóm có tín hiệu học (signal group), xem slide 57 và 62.

    rewards là list số hữu hạn, dài ít nhất 2; tol hữu hạn và không âm.
    Không nhận bool. Ngoài miền gây ValueError. Nhóm có tín hiệu khi
    max(rewards) - min(rewards) > tol, tức advantage theo nhóm không
    đồng loạt bằng 0. Ví dụ [1, 0, 0, 1] cho True, [1, 1, 1, 1] cho False.
    """
    # Pseudo-code
    # 1. Kiểm tra rewards (list số thực hữu hạn, >= 2 phần tử, không bool) và tol -> ValueError.
    # 2. return max(rewards) - min(rewards) > tol
    if not isinstance(rewards, list) or len(rewards) < 2:
        raise ValueError("rewards must be a list of at least 2 finite numbers")
    vals: list[float] = []
    for r in rewards:
        if not _is_finite_real(r):
            raise ValueError("Each reward must be a finite real number")
        vals.append(float(r))
    if not _is_finite_real(tol) or float(tol) < 0.0:
        raise ValueError("tol must be a finite non-negative number")
    return (max(vals) - min(vals)) > float(tol)


class DynamicSampler:
    """Gom nhóm có tín hiệu cho đến khi đủ `need` nhóm hoặc hết `max_rounds` vòng sinh.

    need và max_rounds là int dương (không nhận bool); tol hữu hạn, không âm như ở
    is_signal_group. Ngoài miền gây ValueError.
    Thuộc tính công khai:
      need              số nhóm cần cho một batch huấn luyện
      rounds            số lần `offer` đã được gọi
      groups_generated  tổng số nhóm đã nhận qua mọi vòng
    Một vòng là một lần trainer sinh completion cho một loạt prompt.
    """

    def __init__(self, need: int, max_rounds: int = 3, tol: float = 1e-6):
        # Pseudo-code
        # 1. Kiểm tra need, max_rounds, tol -> ValueError.
        # 2. Lưu need, max_rounds, tol; rounds = 0; groups_generated = 0
        # 3. kept = [] (nhóm có tín hiệu), spare = [] (nhóm zero-std để bù)
        if not _is_int(need) or need < 1:
            raise ValueError("need must be a positive int")
        if not _is_int(max_rounds) or max_rounds < 1:
            raise ValueError("max_rounds must be a positive int")
        if not _is_finite_real(tol) or float(tol) < 0.0:
            raise ValueError("tol must be a finite non-negative number")
        self.need = need
        self._max_rounds = max_rounds
        self._tol = float(tol)
        self.rounds = 0
        self.groups_generated = 0
        self._kept: list[int] = []
        self._spare: list[int] = []

    def offer(self, group_rewards: list[list[float]]) -> list[int]:
        """Nhận reward của các nhóm trong một vòng, trả chỉ số toàn cục của nhóm được giữ.

        Chỉ số toàn cục đánh liên tiếp qua các vòng: vòng đầu 0..k-1, vòng sau tiếp
        từ k. Nhóm có tín hiệu được giữ theo thứ tự đến cho tới khi đủ need; nhóm
        zero-std được nhớ làm dự phòng. Gọi sau khi `done()` đã True gây
        RuntimeError. Danh sách rỗng là một vòng hợp lệ không có nhóm nào.
        """
        # Pseudo-code
        # 1. Đã done() -> RuntimeError.
        # 2. Với mỗi nhóm trong group_rewards, chỉ số toàn cục = groups_generated + vị trí:
        #        is_signal_group(nhóm) và len(kept) < need -> thêm vào kept và vào kết quả
        #        không có tín hiệu -> thêm vào spare
        # 3. rounds += 1; groups_generated += len(group_rewards)
        # 4. return các chỉ số được giữ trong vòng này
        if self.done():
            raise RuntimeError("Cannot call offer() after DynamicSampler is done")
        if not isinstance(group_rewards, list):
            raise ValueError("group_rewards must be a list of reward lists")
        signals = [is_signal_group(group, self._tol) for group in group_rewards]
        kept_this_round: list[int] = []
        base = self.groups_generated
        for offset, has_signal in enumerate(signals):
            gid = base + offset
            if has_signal:
                if len(self._kept) < self.need:
                    self._kept.append(gid)
                    kept_this_round.append(gid)
            else:
                self._spare.append(gid)
        self.rounds += 1
        self.groups_generated += len(group_rewards)
        return kept_this_round

    def done(self) -> bool:
        """True khi đã giữ đủ need nhóm có tín hiệu hoặc đã dùng hết max_rounds vòng."""
        # return đủ need nhóm trong kept hoặc rounds >= max_rounds
        return len(self._kept) >= self.need or self.rounds >= self._max_rounds

    def missing(self) -> int:
        """Số nhóm có tín hiệu còn thiếu để đủ need (không âm)."""
        # return need - len(kept)
        return self.need - len(self._kept)

    def take(self) -> dict:
        """Trả kế hoạch ghép batch, chỉ gọi được khi done() là True (nếu không: RuntimeError).

        Kết quả là dict mới:
          kept     chỉ số toàn cục của tối đa need nhóm có tín hiệu, theo thứ tự đến
          filled   chỉ số nhóm zero-std bù vào cho đủ need, theo thứ tự đến;
                   rỗng khi kept đã đủ. Nếu tổng nhóm đã thấy vẫn chưa đủ need,
                   trả ít hơn need và để trainer báo lỗi.
          rounds, groups_generated, need   như thuộc tính
          signal_rate  len(kept) / need
        Ví dụ need=2, vòng 1 [[1,1],[0,1]], vòng 2 [[0,0],[1,0]] cho kept [1, 3],
        filled [], rounds 2, groups_generated 4.
        """
        # Pseudo-code
        # 1. Chưa done() -> RuntimeError.
        # 2. filled = spare[: need - len(kept)]
        # 3. return dict mới: kept, filled, rounds, groups_generated, need,
        #    signal_rate = len(kept) / need
        if not self.done():
            raise RuntimeError("Cannot call take() before DynamicSampler is done")
        filled = self._spare[: self.need - len(self._kept)]
        return {
            "kept": list(self._kept),
            "filled": list(filled),
            "rounds": self.rounds,
            "groups_generated": self.groups_generated,
            "need": self.need,
            "signal_rate": len(self._kept) / self.need,
        }
