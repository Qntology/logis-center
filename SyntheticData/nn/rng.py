"""
결정론적 서브스트림 PRNG (Sub-stream PRNG Isolation)
===================================================

기획서 §1「보강 원칙」첫째 불변식: 마스터 시드를 SplitMix64 로 초기화한 뒤
XorShift64Star 를 구동할 때 단일 전역 난수열을 순차 소비하지 않고
(master_seed, bundle_id, doc_id, layer_tag) 튜플을 해싱하여
진실 엔티티 스트림과 문서별 방해 요소 스트림을 완전히 격리한다.

이 구조 덕분에 특정 HTML 문서에 쿠폰 레이어 팝업을 추가하거나 스캔 이미지에
고무도장을 덧찍어도 하류 문서의 ISO 6346 컨테이너 번호·발주번호 발급 시퀀스가
1비트도 밀리지 않는다. --check 로 그 불변식을 실제로 증명한다(rng_tests).

Rust 스펙(ledger_graph.rs::XorShift64Star) 과 비트 단위로 동일한 출력을 낸다.
"""
from __future__ import annotations

M64 = 0xFFFFFFFF_FFFFFFFF
GOLDEN = 0x9E37_79B9_7F4A_7C15
SPLIT_A = 0xBF58_476D_1CE4_E5B9
SPLIT_B = 0x94D0_49BB_1331_11EB
XS_MULT = 0x2545_F491_4F6C_DD1D


class XorShift64Star:
    """(master_seed, bundle_id, doc_id, layer) 로 시딩된 격리 난수열."""

    __slots__ = ("state",)

    def __init__(self, state: int):
        self.state = state & M64 or 1

    # ── 도메인 분리 초기화 ────────────────────────────────────────────────
    @classmethod
    def from_substream(cls, master_seed: int, bundle_id: str, doc_id: str, layer: str) -> "XorShift64Star":
        h = (int(master_seed) ^ GOLDEN) & M64
        stream = (
            bundle_id.encode("utf-8") + b"\xff"
            + doc_id.encode("utf-8") + b"\xfe"
            + layer.encode("utf-8")
        )
        for byte in stream:
            h ^= byte
            h = (h * SPLIT_A) & M64
            h ^= h >> 30
        z = (h + GOLDEN) & M64
        z = ((z ^ (z >> 30)) * SPLIT_A) & M64
        z = ((z ^ (z >> 27)) * SPLIT_B) & M64
        return cls((z ^ (z >> 31)) & M64)

    # ── 코어 ────────────────────────────────────────────────────────────
    def next_u64(self) -> int:
        x = self.state
        x ^= x >> 12
        x = (x ^ ((x << 25) & M64)) & M64
        x ^= x >> 27
        self.state = x
        return (x * XS_MULT) & M64

    # ── 편의 추출기 (모두 next_u64 만 소비한다 → 스트림이 단일 순서로 고정) ──
    def next_u32(self) -> int:
        return self.next_u64() >> 32

    def next_float(self) -> float:
        """[0, 1) — 상위 53비트."""
        return (self.next_u64() >> 11) / float(1 << 53)

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.next_float()

    def randint(self, lo: int, hi: int) -> int:
        """범위 [lo, hi] 모듈러 편향 제거(rejection)."""
        if hi < lo:
            raise ValueError(f"hi({hi}) < lo({lo})")
        span = hi - lo + 1
        if span <= 1:
            return lo
        threshold = ((1 << 64) - span) % span
        while True:
            r = self.next_u64()
            if r >= threshold:
                return lo + (r % span)

    def choice(self, seq):
        return seq[self.randint(0, len(seq) - 1)]

    def sample(self, seq, k: int) -> list:
        """Floyd 의 알고리즘 — 시드 소비 횟수가 k 에만 의존해 모집합 크기가 바뀌어도
        앞부분 추출값이 밀리지 않는다(서브스트림 격리 불변식과 같은 이유)."""
        pool = list(seq)
        n = len(pool)
        if k > n:
            raise ValueError("sample larger than population")
        chosen: set[int] = set()
        for j in range(n - k, n):
            t = self.randint(0, n - 1)
            chosen.add(t if t not in chosen else j)
        return [pool[i] for i in sorted(chosen)]

    def shuffle(self, seq: list) -> list:
        for i in range(len(seq) - 1, 0, -1):
            j = self.randint(0, i)
            seq[i], seq[j] = seq[j], seq[i]
        return seq

    def bool(self, p_true: float = 0.5) -> bool:
        return self.next_float() < p_true

    def bits(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            out += self.next_u64().to_bytes(8, "big")
        return bytes(out[:n])


def splitmix64(seed: int) -> int:
    """단일 값에서 잘 혼합된 u64 를 만든다(전용 스트림용)."""
    z = (int(seed) + GOLDEN) & M64
    z = ((z ^ (z >> 30)) * SPLIT_A) & M64
    z = ((z ^ (z >> 27)) * SPLIT_B) & M64
    return (z ^ (z >> 31)) & M64
