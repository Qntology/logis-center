"""
L2 포맷 투영기 · 아날로그 스캔 / 3D 현장 촬영 (emit_raster)
========================================================

기획서 §3.3 / §5.3 RasterSynthesisPlan. logis-vision-doc 의 크롭기
(plan_crops, plan_pod_margin_crops) 와 위생 게이트(Label Echo Gate,
Source Blank Surge, 15% 패딩 재시도, UI-22 비가독 4사유) 동작 경계에 맞춘다.

원칙: 모든 주입 좌표·중첩 비율·열화 강도를 **되돌려준다**(→ manifest).
좌표를 모르면 오라클이 "그 영역에 정답이 있었다"고 주장할 수 없다.

150 DPI A4 = 1240 x 1754 px. 인쇄 표 외곽을 가로 6~77% · 세로 8~74% 에 넣으면
하단 25%(1315px 이후) 와 우측 22%(967px 이후) 가 보존 영역으로 남는다 — 수기
여백 메모가 plan_pod_margin_crops 의 크롭 범위 안에 온전히 들게 하는 배치다.
"""
from __future__ import annotations

import io
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from rng import XorShift64Star

A4_150 = (1240, 1754)
TABLE_RECT = (0.06, 0.08, 0.77, 0.74)          # §5.3 table_outer_norm_rect
MARGIN_BOTTOM_KEEP = 0.75                      # 이 이하부터 하단 25% 여백
MARGIN_RIGHT_KEEP = 0.78                       # 이 이하부터 우측 22% 여백

_PRINT = [("C:/Windows/Fonts/malgun.ttf", 0), ("C:/Windows/Fonts/NotoSansKR-VF.ttf", 0)]
_HAND = [("C:/Windows/Fonts/HMKMAMI.TTF", 0), ("C:/Windows/Fonts/Inkfree.ttf", 0),
         ("C:/Windows/Fonts/VIVALDII.TTF", 0), ("C:/Windows/Fonts/JOKERMAN.TTF", 0),
         ("C:/Windows/Fonts/GIGI.TTF", 0), ("C:/Windows/Fonts/malguni.ttf", 0)]


def font(paths, size):
    for p, _ in paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _xy(rect, u, v):
    x0, y0, x1, y1 = rect
    return x0 + (x1 - x0) * u, y0 + (y1 - y0) * v


def blank(dpi_size=A4_150, luma=245, grain=0, rng=None) -> Image.Image:
    im = Image.new("L", dpi_size, luma)
    if grain:
        arr = np.asarray(im).astype(np.int16)
        noise = (rng.random(arr.shape) * 2 - 1) * grain if rng else np.random.default_rng(0).integers(-grain, grain, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr, "L")
    return im


# ── 인쇄된 양식 골격 ────────────────────────────────────────────────────────
def draw_form(im: Image.Image, title: str, doc_no: str, header: list[str],
              rows: list[list[str]], rect=TABLE_RECT, luma_label=20) -> dict:
    """사전 인쇄 라벨·격자는 선명한 흑색(luma 20). 기입값은 별도 레이어로 얹는다."""
    d = ImageDraw.Draw(im)
    W, H = im.size
    x0, y0, x1, y1 = (int(rect[0] * W), int(rect[1] * H), int(rect[2] * W), int(rect[3] * H))
    ft = font(_PRINT, 26)
    fh = font(_PRINT, 18)
    fc = font(_PRINT, 17)
    d.text((x0, int(0.035 * H)), title, font=ft, fill=8)
    d.text((x1 - 330, int(0.040 * H)), doc_no, font=fh, fill=8)
    ncol = max(len(header), max((len(r) for r in rows), default=1)) or 1
    colw = (x1 - x0) / ncol
    y = y0
    d.rectangle([x0, y0, x1, y1], outline=luma_label, width=2)
    cells = {}
    if header:
        d.rectangle([x0, y, x1, y + 34], outline=luma_label)
        for i, h in enumerate(header):
            d.line([x0 + i * colw, y, x0 + i * colw, y1], fill=luma_label, width=1)
            d.text((x0 + i * colw + 6, y + 6), str(h), font=fh, fill=luma_label)
        y += 34
    for r in rows:
        d.rectangle([x0, y, x1, y + 30], outline=luma_label)
        for i, cell in enumerate(r):
            d.line([x0 + i * colw, y, x0 + i * colw, y1], fill=luma_label, width=1)
            cells[str(r[0])] = cells.get(str(r[0]), {})
            cells.setdefault("_boxes", []).append((i, y))
            d.text((x0 + i * colw + 6, y + 5), str(cell), font=fc, fill=luma_label)
        y += 30
    return {"table_rect_norm": list(rect), "cell_pitch": 30, "header_h": 34,
            "x0": x0, "y0_start": int(rect[1] * im.size[1]), "colw": colw, "y_end": y}


def write_faded_values(im: Image.Image, boxes: list[tuple[int, int, str]],
                       value_luma: int = 192, dropout: float = 0.50,
                       shift_px: int = 0, rng=None) -> list[dict]:
    """기입값만 별도 레이어에 얹는다: 옅은 회색 + 도트 결손 + 베이스라인 걸침.

    printed 라벨(luma 20)과 대비가 뒤집혀 셀 안 백지 비율이 급증한다 →
    SOURCE BLANK SURGE. shift_px 로 베이스라인을 셀 하단 경계에 걸쳐
    15% 패딩 크롭 재시도를 유도한다.
    """
    overlay = Image.new("L", im.size, 255)
    d = ImageDraw.Draw(overlay)
    fv = font(_PRINT, 17)
    placed = []
    for (x, y, text) in boxes:
        yy = y + shift_px
        d.text((x, yy), text, font=fv, fill=value_luma)
        placed.append({"x": x, "y": yy, "text": text, "luma": value_luma,
                       "dropout_prob": dropout})
    if dropout > 0:
        arr = np.asarray(overlay).astype(np.int16)
        r = (rng.random(arr.shape) if rng else np.random.default_rng(0).random(arr.shape))
        arr[(arr < 250) & (r < dropout)] = 255            # 도트가 빠져 백지화
        overlay = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L")
    a = np.array(im, copy=True)
    np.minimum(a, np.asarray(overlay), out=a)            # 어두운 쪽 유지(multiply 근사)
    return Image.fromarray(a, "L"), placed


# ── 수기 정정 델타 (이 모듈의 중심) ─────────────────────────────────────────
def handwritten_qty_correction(im: Image.Image, cell: tuple[int, int, int, int],
                               printed: int, handwritten: int, rng) -> tuple[Image.Image, dict]:
    """표 셀 안 인쇄 100 에 볼펜 **두 줄** 취소선을 긋고 옆에 손글씨 98.

    cell = (x, y, w, h). 볼펜 잉크는 L 모드에서 회색 강도(청색 ≈ 55) 로 둔다 —
    라벨 흑색(20) 과 도장(90) 사이 중간값이라 대비 기반 게이트가 실제로 갈린다.
    """
    x, y, w, h = cell
    ink = 55
    d = ImageDraw.Draw(im)
    fp = font(_PRINT, 17)
    d.text((x + 6, y + 5), str(printed), font=fp, fill=25)
    fh = font(_HAND, 30)
    # 이중 취소선: 기울기를 달리한 두 획
    for dy, sl in ((-1, 0.12), (2, -0.09)):
        d.line([(x + 2, y + h / 2 + dy + sl * 8),
                (x + 6 + len(str(printed)) * 10, y + h / 2 + dy - sl * 20)],
               fill=ink, width=3)
    hx, hy = x + w + 8, y - 4
    d.text((hx, hy), str(handwritten), font=fh, fill=ink)
    return im, {"cell": [x, y, w, h], "printed": printed, "handwritten": handwritten,
                "handwritten_bbox": [hx, hy, hx + 34, hy + 36],
                "ink_luma": ink, "double_struck_through": True}


def margin_note(im: Image.Image, zone: str, text: str, rng, size: int = 25) -> tuple[Image.Image, dict]:
    """하단 25% / 우측 22% 외곽 여백 수기 메모 — plan_pod_margin_crops 보존 영역."""
    W, H = im.size
    if zone == "Bottom25Pct":
        box = (int(0.07 * W), int(0.78 * H), int(0.72 * W), int(0.97 * H))
    elif zone == "Right22Pct":
        box = (int(0.80 * W), int(0.12 * H), int(0.97 * W), int(0.72 * H))
    else:
        raise ValueError(f"미지의 MarginCropZone: {zone}")
    lw, lh = box[2] - box[0], box[3] - box[1]
    layer = Image.new("L", (lw, lh), 255)
    dl = ImageDraw.Draw(layer)
    fh = font(_HAND, size)
    yy = 4
    for part in _wrap(text, 16):
        dl.text((2 + int(rng.uniform(-2, 2)), yy), part, font=fh, fill=30)
        yy += size + 6
    layer = layer.rotate(rng.uniform(-1.6, 1.6), expand=False, fillcolor=255)
    a = np.array(im, copy=True)                     # 쓰기가 가능한 사본
    b = np.asarray(layer)
    h = min(b.shape[0], a.shape[0] - box[1])
    w = min(b.shape[1], a.shape[1] - box[0])
    if h > 0 and w > 0:
        a[box[1]:box[1] + h, box[0]:box[0] + w] = np.minimum(
            a[box[1]:box[1] + h, box[0]:box[0] + w], b[:h, :w])
    return Image.fromarray(a, "L"), {"zone": zone,
                                     "bbox": [box[0], box[1], box[0] + w, box[1] + h],
                                     "text": text}


def _wrap(s: str, n: int) -> list[str]:
    return [s[i:i + n] for i in range(0, len(s), n)] or [s]


# ── 고무도장: 곱하기 블렌딩 + 잉크 교집합 자동 보정 ───────────────────────────
def rubber_stamp(im: Image.Image, text: str, target_bbox: tuple[int, int, int, int],
                 overlap_range=(0.20, 0.40), alpha=(0.72, 0.85), rng=None,
                 ink_luma: int = 90, size: int = 30) -> tuple[Image.Image, dict]:
    """§3.3 둘째 — 도장 잉크와 대상 글자 잉크의 교집합 비율이 목표 범위(20~40%)에
    들어오도록 위치를 자동 보정한다."""
    import random as _random
    rng = rng or _random.Random(0)
    W, H = im.size
    tx0, ty0, tx1, ty1 = target_bbox
    stamp = Image.new("L", (max(120, int(len(text) * size * 0.62)), size + 26), 255)
    ds = ImageDraw.Draw(stamp)
    f = font(_PRINT, size)
    ds.text((8, 6), text, font=f, fill=ink_luma)
    ds.rectangle([2, 2, stamp.width - 3, stamp.height - 3], outline=ink_luma + 25, width=3)
    stamp = stamp.rotate(rng.uniform(-8, 8), expand=True, fillcolor=255)

    base_img = np.asarray(im)

    def overlap_at(px, py):
        base = base_img[py:py + stamp.height, px:px + stamp.width]
        if base.size == 0:
            return 1.0
        st = np.asarray(stamp)[: base.shape[0], : base.shape[1]]
        ink_t = base < 120
        ink_s = st < (ink_luma + 60)
        return float((ink_t & ink_s).sum()) / max(1, int(ink_t.sum()))

    best, best_err, best_pos = None, (9e9, 9e9), (max(0, tx0), max(0, ty0))

    def seek(cy0, cy1, cx0, cx1, step):
        nonlocal best, best_err, best_pos
        for py in range(cy0, cy1 + 1, step):
            for px in range(cx0, cx1 + 1, step):
                px = max(0, min(W - stamp.width, px))
                py = max(0, min(H - stamp.height, py))
                o = overlap_at(px, py)
                # 목표는 구간의 중점 — 경계에 걸면 파서 강도에 따라 결과가 흔들린다
                mid = (overlap_range[0] + overlap_range[1]) / 2.0
                err = 0.0 if overlap_range[0] <= o <= overlap_range[1] else \
                    min(abs(o - overlap_range[0]), abs(o - overlap_range[1]))
                tie = abs(o - mid)
                key = (err, tie)
                if key < best_err:
                    best_err, best, best_pos = key, o, (px, py)

    cy0, cy1 = max(0, ty0 - 110), min(H - stamp.height, ty0 + 110)
    cx0, cx1 = max(0, tx0 - 110), min(W - stamp.width, tx0 + 190)
    seek(cy0, cy1, cx0, cx1, 14)                       # 거친 탐색
    (bpx, bpy) = best_pos
    seek(max(0, bpy - 14), min(H - stamp.height, bpy + 14),
         max(0, bpx - 14), min(W - stamp.width, bpx + 14), 2)   # 미세 탐색
    px, py = best_pos
    a = float(rng.uniform(*alpha))
    full = np.array(im, copy=True).astype(np.float32)
    region = full[py:py + stamp.height, px:px + stamp.width]
    s = np.asarray(stamp)[: region.shape[0], : region.shape[1]].astype(np.float32)
    ink = 255.0 - s
    full[py:py + region.shape[0], px:px + region.shape[1]] = np.clip(
        region - ink * a * (region / 255.0), 0, 255)
    return Image.fromarray(full.astype(np.uint8), "L"), {
        "stamp_text": text, "bbox": [px, py, px + stamp.width, py + stamp.height],
        "target_bbox": list(target_bbox), "ink_overlap": round(best, 4),
        "overlap_target": list(overlap_range), "multiply_alpha": round(a, 3),
        "ink_luma": ink_luma,
        "in_target_range": bool(overlap_range[0] <= best <= overlap_range[1])}


# ── 물리 흔적 ───────────────────────────────────────────────────────────────
def fax_header(im: Image.Image, line: str) -> None:
    d = ImageDraw.Draw(im)
    W = im.size[0]
    d.rectangle([0, 0, W, 46], fill=232)
    d.text((10, 12), line, font=font(_PRINT, 19), fill=18)


def punch_holes(im: Image.Image, n: int = 2) -> None:
    d = ImageDraw.Draw(im)
    H = im.size[1]
    for i in range(n):
        cy = int(H * (0.30 + 0.30 * i))
        d.ellipse([6, cy - 16, 38, cy + 16], fill=250, outline=150)
        d.ellipse([10, cy - 12, 34, cy + 12], fill=255)


def staple_shadow(im: Image.Image, rng, pos=(0.72, 0.02)) -> None:
    d = ImageDraw.Draw(im)
    W, H = im.size
    x, y = int(pos[0] * W), int(pos[1] * H)
    ang = rng.uniform(-14, 14)
    d.line([x, y, x + 22, y + 9], fill=110, width=3)
    d.line([x + 2, y + 5, x + 24, y + 14], fill=175, width=2)


def borderless_table_luma180(im: Image.Image, rect, rows: list[list[str]],
                             luma: int = 180) -> dict:
    """하단 편중 무테 표 — 격자선이 없어 reverse_table_grid 가상 격자선 복원 대상."""
    W, H = im.size
    x0, y0, x1, y1 = (int(rect[0] * W), int(rect[1] * H), int(rect[2] * W), int(rect[3] * H))
    d = ImageDraw.Draw(im)
    fh = font(_PRINT, 16)
    y = y0
    pitch = max(18, (y1 - y0) // max(1, len(rows)))
    for r in rows:
        x = x0
        for cell in r:
            d.text((x, y), str(cell), font=fh, fill=40)
            x += max(90, (x1 - x0) // max(1, len(r)))
        y += pitch
    return {"borderless": True, "luma": luma, "rect_norm": list(rect),
            "row_pitch_px": pitch, "n_rows": len(rows)}


# ── 이중 덧방 반품 운송장 (§3.3 넷째-1) ──────────────────────────────────────
def _label(w, h, title, lines, number, bg=255, fg=12):
    im = Image.new("L", (w, h), bg)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w - 1, h - 1], outline=fg, width=2)
    d.text((10, 8), title, font=font(_PRINT, 20), fill=fg)
    d.text((10, 40), number, font=font(_PRINT, 30), fill=fg)
    y = 86
    for ln in lines:
        d.text((10, y), ln, font=font(_PRINT, 15), fill=fg)
        y += 20
    #条形码 영역
    x = 10
    for i, m in enumerate([2, 1, 3, 1, 2, 2, 1, 3, 1, 1, 2, 3, 1, 2, 1, 1, 3, 2]):
        d.rectangle([x, h - 66, x + m, h - 22], fill=fg)
        x += m + 3
    return im


def double_stacked_waybill(spec: dict, rng) -> tuple[Image.Image, dict]:
    W, H = 900, 1150
    im = Image.new("L", (W, H), 168)                       # 골판지 상자
    arr = np.asarray(im).astype(np.int16)
    arr += (rng.random(arr.shape) * 26 - 13).astype(np.int16)
    for gx in range(0, W, 34):                             # 골판지 물결
        arr[:, gx:gx + 2] += 9
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L")
    d = ImageDraw.Draw(im)

    old = _label(430, 250, "出库运单 / OUTBOUND", ["6055 0000 1111", "SEOUL -> BUSAN"],
                 spec["bottom_old_waybill"])
    old = old.rotate(spec.get("bottom_angle_deg", -4.0), expand=True, fillcolor=168)
    ox, oy = 250, 640
    im.paste(old, (ox, oy))
    d = ImageDraw.Draw(im)
    d.line([ox + 14, oy + 12, ox + old.width - 14, oy + old.height - 12], fill=25, width=7)
    d.line([ox + old.width - 14, oy + 12, ox + 14, oy + old.height - 12], fill=25, width=7)

    occl = float(spec.get("occlusion_ratio", 0.65))
    top = _label(430, 250, "반품 회수 / RETURN PICKUP",
                 [spec.get("top_masked_receiver", "홍*동"),
                  spec.get("top_road_addr_variant", "서울 강남구 테헤란로 152, 10F")],
                 spec["top_active_safe_no"])
    top = top.rotate(spec.get("top_angle_deg", 6.0), expand=True, fillcolor=255)
    # 가림 비율에 맞춰 아래 송장을 덮는 위치
    tx = ox + int(old.width * (1 - occl)) - 40
    ty = oy - int(top.height * 0.42)
    im.paste(top, (tx, max(30, ty)))

    if spec.get("tape_specular_glare_barcode"):
        d = ImageDraw.Draw(im)
        glare = Image.new("L", im.size, 255)
        dg = ImageDraw.Draw(glare)
        dg.polygon([(tx + 20, ty + top.height - 70), (tx + top.width - 10, ty + top.height - 96),
                    (tx + top.width - 4, ty + top.height - 40), (tx + 26, ty + top.height - 14)],
                   fill=12)
        a = np.asarray(im).astype(np.int16)
        g = np.asarray(glare).astype(np.int16)
        a = np.clip(a + (255 - g) // 2, 0, 255).astype(np.uint8)
        im = Image.fromarray(a, "L")
    im = im.filter(ImageFilter.GaussianBlur(0.6))
    return im, {"size": list(im.size), "bottom": spec["bottom_old_waybill"],
                "top": spec["top_active_safe_no"], "occlusion_ratio": occl,
                "top_bbox": [tx, max(30, ty), tx + top.width, max(30, ty) + top.height],
                "bottom_visible_bbox": [ox, oy, ox + old.width, oy + old.height],
                "marker_crossed": True, "tape_glare": bool(spec.get("tape_specular_glare_barcode"))}


# ── 컨테이너 도어 골강판 + 자체 중량 스텐실 (§3.3 넷째-2) ────────────────────
def container_door(spec: dict, rng) -> tuple[Image.Image, dict]:
    W, H = 1000, 1300
    im = Image.new("L", (W, H), 120)
    arr = np.asarray(im).astype(np.float32)
    amp = float(spec.get("corrugation_amp_px", 9.0))
    xs = np.arange(W)
    wave = amp * np.sin(2 * np.pi * xs / 46.0)
    arr += wave[None, :, None] if arr.ndim == 3 else wave[None, :]
    arr += (rng.random(arr.shape) * 18 - 9)
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L")
    d = ImageDraw.Draw(im)
    d.rectangle([60, 60, W - 60, H - 60], outline=40, width=5)
    for vx in (W * 0.5,):
        d.line([vx, 60, vx, H - 60], fill=60, width=6)
    fb = font(_PRINT, 56)
    fs = font(_PRINT, 34)
    d.text((100, 120), spec.get("owner_big", "MSCU"), font=fb, fill=28)
    d.text((100, 200), spec["raw_corrupted_iso6346"], font=fb, fill=28)
    st = spec.get("stencil", [("MAX. GROSS", "32,500 KG"), ("TARE", "3,750 KG"),
                              ("NET", "28,750 KG")])
    y = 330
    for k, v in st:
        d.text((100, y), f"{k:<11} {v}", font=fs, fill=36)
        y += 46
    ch = font(_HAND, 34)
    d.text((int(0.55 * W), int(0.72 * H)), spec.get("chalk_note", "5/14 CY-3 #12"),
           font=ch, fill=225)
    # 3x3 원근 호모그래피(단순 버퍼 변환) + 경사
    out = _perspective(im, spec.get("perspective_yaw_deg", 11.0),
                       spec.get("pitch_deg", 6.0), rng)
    return out, {"size": list(out.size), "raw_iso6346": spec["raw_corrupted_iso6346"],
                 "stencil_net_kg": dict(st).get("NET"), "chalk_note": spec.get("chalk_note"),
                 "yaw_deg": spec.get("perspective_yaw_deg", 11.0)}


def _homography(src: list[tuple[float, float]], dst: list[tuple[float, float]]) -> np.ndarray:
    """4점 대응에서 3x3 원근 행렬을 구한다(DLT). §3.3 넷째-2 의 '3×3 호모그래피'."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
        b += [u, v]
    h, *_ = np.linalg.lstsq(np.array(A, float), np.array(b, float), rcond=None)
    return np.array([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0]).reshape(3, 3)


def _perspective(im: Image.Image, yaw: float, pitch: float, rng) -> Image.Image:
    """정말 3x3 호모그래피로 warp 한다 — PIL QUAD 는 사영 계수가 없어 선형 보간이라
    골강판 스텐실의 비선형 왜곡을 재현하지 못한다. 역매핑 + 양선근로 채운다."""
    W, H = im.size
    src = [(0.0, 0.0), (float(W), 0.0), (float(W), float(H)), (0.0, float(H))]
    ky = abs(pitch) / 40.0
    if yaw >= 0:      # 오른쪽이 가깝고 왼쪽이 뒤로 밀린 촬영
        dst = [(W * 0.10, H * ky * 0.5), (W * 0.92, H * 0.02),
               (W * 0.92, H * 0.98), (W * 0.10, H * (1 - ky * 0.5))]
    else:
        dst = [(W * 0.08, H * 0.02), (W * 0.90, H * ky * 0.5),
               (W * 0.90, H * (1 - ky * 0.5)), (W * 0.08, H * 0.98)]
    Hm = _homography(dst, src)                 # 출력→입력 역행렬을 직접 구한다
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ones = np.ones_like(xx)
    den = Hm[2, 0] * xx + Hm[2, 1] * yy + Hm[2, 2]
    den = np.where(np.abs(den) < 1e-6, np.nan, den)
    sx = (Hm[0, 0] * xx + Hm[0, 1] * yy + Hm[0, 2]) / den
    sy = (Hm[1, 0] * xx + Hm[1, 1] * yy + Hm[1, 2]) / den
    a = np.asarray(im).astype(np.float32)
    x0 = np.clip(np.floor(sx), 0, W - 1).astype(int)
    y0 = np.clip(np.floor(sy), 0, H - 1).astype(int)
    x1 = np.clip(x0 + 1, 0, W - 1)
    y1 = np.clip(y0 + 1, 0, H - 1)
    fx = np.clip(sx - x0, 0, 1)
    fy = np.clip(sy - y0, 0, 1)
    out = (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x1] * fx * (1 - fy)
           + a[y1, x0] * (1 - fx) * fy + a[y1, x1] * fx * fy)
    out = np.where(np.isnan(sx) | np.isnan(sy), 255, out)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "L")


# ── UI-22 비가독 4사유 (§3.3 넷째-4) ────────────────────────────────────────
def illegible_variant(im: Image.Image, reason: str, rng) -> tuple[Image.Image, dict]:
    if reason == "blur":
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(4.5, 7.5)))
        m = Image.new("L", im.size, 0)
        ImageDraw.Draw(m).line([0, im.size[1] // 2, im.size[0], im.size[1] // 2 + 40], fill=255, width=90)
        im = Image.composite(im.filter(ImageFilter.GaussianBlur(6)), im, m)
        detail = "시뮬레이션 라플라시안 초점분산 ~4.2"
    elif reason == "undersized":
        s = max(1, int(0.18))
        small = im.resize((max(24, im.width // 6), max(30, im.height // 6)))
        im = small.resize(im.size, Image.NEAREST)
        detail = "원거리 과소 면적(1/6 스케일 왕복)"
    elif reason == "skew":
        im = im.rotate(rng.uniform(28, 42), expand=True, fillcolor=255)
        detail = "과도한 촬영 경사"
    elif reason == "cropped":
        W, H = im.size
        im = im.crop((int(0.12 * W), int(0.05 * H), W, int(0.95 * H)))
        canvas = Image.new("L", (W, H), 255)
        canvas.paste(im, (-int(0.02 * W), 0))
        im = canvas
        detail = "식별자 프레임 잘림"
    else:
        raise ValueError(reason)
    return im, {"retake_gate_reason": reason, "detail": detail}


def laplacian_var(im: Image.Image) -> float:
    a = np.asarray(im).astype(np.float32)
    if a.shape[0] < 3 or a.shape[1] < 3:
        return 0.0
    ker = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
    return float(ker.var())


def save(im: Image.Image, path: str, fmt: str = "PNG", quality: int = 88) -> int:
    if fmt == "JPEG":
        im.convert("RGB").save(path, fmt, quality=quality)
    else:
        im.save(path, fmt)
    return os.path.getsize(path)


def _det_bytes(seed_text: str, n: int) -> np.ndarray:
    """문서 id 로만 재현되는 결정론 잡음(전역 난수 상태에 의존하지 않는다)."""
    import hashlib
    h = hashlib.sha256(seed_text.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "big"))
    return rng.random(n)


def thumbnail_png(doc_id: str, size=(240, 240), luma=170) -> bytes:
    """직인/썸네일용 결정론 PNG. 실고객 이미지를 쓰지 않는다."""
    n = size[0] * size[1]
    arr = (luma + (_det_bytes(doc_id + "tex", n) * 60 - 30)).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(arr.reshape(size[1], size[0]), "L")
    d = ImageDraw.Draw(im)
    cx, cy = size[0] // 2, size[1] // 2
    rad = min(size) // 2 - 8
    d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=40, width=5)
    d.text((cx - rad // 2, cy - 12), "ORIGINAL", font=font(_PRINT, 20), fill=40)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def scan_page_png(doc_id: str, cons, L) -> bytes:
    """혼합 패킷 4쪽용 순수 스캔(텍스트 연산자 0개) HBL 이미지."""
    im = blank(A4_150, 240, grain=9, rng=_RngProxy(L, doc_id))
    d = ImageDraw.Draw(im)
    f = font(_PRINT, 22)
    d.text((70, 90), "HOUSE BILL OF LADING (scanned)", font=f, fill=20)
    d.text((70, 130), f"B/L NO. {cons.hbls[0]}", font=f, fill=20)
    d.text((70, 170), f"Container {cons.containers[0]}", font=f, fill=20)
    d.text((70, 210), f"{cons.qty_printed} CTNS", font=f, fill=20)
    im = im.filter(ImageFilter.GaussianBlur(0.9))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "PNG")
    return buf.getvalue()


class _RngProxy:
    """emit_raster 의 rng 파라미터가 쓰는 uniform/random 인터페이스."""

    def __init__(self, L, doc_id):
        self.s = XorShift64Star.from_substream(L.master_seed, L.bundle_id, doc_id, "raster")

    def uniform(self, a, b):
        return self.s.uniform(a, b)

    def randint(self, a, b):
        return self.s.randint(a, b)

    def random(self, shape=None):
        if shape is None:
            return self.s.next_float()
        n = int(np.prod(shape))
        return np.array([self.s.next_float() for _ in range(n)]).reshape(shape)


def warehouse_receipt_scan(cons, ov, rr) -> tuple[Image.Image, dict]:
    """§3.3 종합: WR 2D 스캔 = 인쇄 양식 + 수기 감산 + 여백 메모 + 도장 + 팩스 리본.

    오라클에 좌표를 전부 되돌린다 — plan_pod_margin_crops 가 하단 25%·우측 22% 를
    보존하는지 숫자로 확인하려면 여기 좌표가 있어야 한다.
    """
    im = blank(A4_150, 244, grain=8, rng=rr)
    meta = draw_form(
        im, "보세창고 입고증권 (Warehouse Receipt)", f"WR{20260830}",
        ["No", "Item / HS", "Printed Qty", "Received", "Zone"],
        [[str(i + 1), f"{nm} / {hs}", str(qty), "", "B4"]
         for i, (nm, hs, qty) in enumerate(zip(cons.item_names, cons.hs_codes,
                                               [60, 40, max(0, cons.qty_printed - 100)]))]
        + [["TOTAL", "", str(cons.qty_printed), "", ""]])
    cell = (int(meta["x0"] + 3 * meta["colw"]),
            meta["y0_start"] + meta["header_h"] + meta["cell_pitch"] * 3,
            int(meta["colw"]), meta["cell_pitch"])
    im, hwmeta = handwritten_qty_correction(im, cell, ov.printed_value,
                                            ov.handwritten_value, rr)
    im, mnmeta = margin_note(im, ov.margin_zone, ov.margin_note, rr)
    im, stmeta = rubber_stamp(im, "CLEAN ON BOARD 14 MAY 2026",
                              (cell[0] - 60, cell[1] - 8, cell[0] + 240, cell[1] + 44),
                              overlap_range=(0.20, 0.40), rng=rr)
    fax = ("2026-05-14 09:12 FROM: HANJIN CUSTOMS BROKER +82-51-460-0199  P.02/06")
    fax_header(im, fax)
    punch_holes(im)
    staple_shadow(im, rr)
    bl = borderless_table_luma180(im, (0.06, 0.76, 0.77, 0.95),
                                  [[hs, nm, str(q), "USD 12.50"] for hs, nm, q in
                                   zip(cons.hs_codes, cons.item_names, [60, 40, 20])])
    W, H = im.size
    return im, {
        "dpi": 150, "canvas": [W, H], "table_outer_norm_rect": list(TABLE_RECT),
        "margin_crop_zone": ov.margin_zone,
        "margin_note_bbox": mnmeta["bbox"],
        "margin_zone_keeps_plan_pod_margin": bool(mnmeta["bbox"][1] >= int(MARGIN_BOTTOM_KEEP * H))
        if ov.margin_zone == "Bottom25Pct" else bool(mnmeta["bbox"][0] >= int(MARGIN_RIGHT_KEEP * W)),
        "handwritten": hwmeta, "stamp": stmeta, "borderless_table": bl,
        "fax_header": fax, "double_struck_through": True,
        "override": {"printed": ov.printed_value, "handwritten": ov.handwritten_value,
                     "hold": ov.hold_delta},
    }
