"""
N:N 시나리오 질의 (queries)
=========================

§4 각 시나리오의 「정량 오라클 합격 기준」을 자연어 질의로 내린다.
핵심 규칙(relational v2 와 동일): **정답은 세계에서 계산한다** — 사람이 고른
예시가 아니라 Ledger 의 lot_ref / 보존식 / 미끼 금지 목록에서 도출한다.
그리고 같은 사례를 12개 언어로 묻는다(언어 비교가 공정하려면 답은 같아야 한다).

§4 SD-NN-02·08·11·12 가 요구하는 특수 질의 계열도 اینجا 둔다:
  · 동률 경계 질의      — terms.amount vs customs.duty_amount vs settlement 잔액 (K=11)
  · 이중부정 퍼널      — "경로 제외하지 말고"
  · 대소문자 모드 경계 — lowercase tracking vs UPPERCASE TRACKING
  · 약어 조사 결합     — "B/L이랑"
"""
from __future__ import annotations

from langpack import LANGS, pack

# 시나리오 → (틀 id, 도메인, 건너는 표, 질의 템플릿 12언어)
TEMPLATES = {
 "N1": dict(domain="commerce", hops="order→tracking", zh=None),
 "N2": dict(domain="commerce", hops="goods↔bundle→order(void)"),
 "N3": dict(domain="shipping", hops="format→classification"),
 "N4": dict(domain="shipping", hops="PO→shipment×2→LC→MT707"),
 "N5": dict(domain="shipping", hops="MBL→HBL×3→container→row-scope"),
 "N6": dict(domain="shipping", hops="container→DCSA→FI(FMC 541)"),
 "N7": dict(domain="shipping", hops="ID→DO interlock / DGD↔MSDS↔CPC"),
 "N8": dict(domain="cross", hops="HBL→cargMtNo→WR→order→tracking"),
 "N9": dict(domain="cross", hops="egress hygiene / hidden channel"),
 "N10": dict(domain="cross", hops="burst 250 → digest parity"),
 "N11": dict(domain="cross", hops="profile downgrade → insight routing"),
 "N12": dict(domain="analytic", hops="events×structured×tombstone → funnel"),
}

# 같은 답을 12개 언어로 묻는 틀. {no} 는 원장 식별자, {qty} 는 보존식 값.
Q = {
 "ko": "{no} 관련 전체 서류와 운송장 보여줘",
 "en": "show all documents and waybills related to {no}",
 "de": "alle Dokumente und Frachtbriefe zu {no} anzeigen",
 "es": "muéstrame los documentos y guías relacionados con {no}",
 "fr": "afficher les documents et lettres de voiture liés à {no}",
 "it": "mostra documenti e lettere di vettura relativi a {no}",
 "pt": "mostre os documentos e guias relacionados com {no}",
 "nl": "toon alle documenten en vrachtbrieven bij {no}",
 "cs": "ukažte všechny dokumenty a nákladní listy k {no}",
 "ar": "اعرض كل المستندات وبوالص الشحن المتعلقة بـ{no}",
 "ja": "{no} 関連の書類と送り状をまとめて出して",
 "zh-hans": "显示与 {no} 相关的全部单据和运单",
}

# §4 SD-NN-01 — "팔린 상품" 질의 시 취소·환불 배제
SOLD = {
 "ko": "팔린 상품 수량만 합해줘, 취소랑 환불은 빼고",
 "en": "total sold quantity, excluding cancelled and refunded",
 "de": "verkaufte Menge, storniert und erstattet ausgeschlossen",
 "es": "cantidad vendida, excluyendo cancelados y reembolsados",
 "fr": "quantité vendue, hors annulés et remboursés",
 "it": "quantità venduta, escludendo annullati e rimborsati",
 "pt": "quantidade vendida, exceto cancelados e reembolsados",
 "nl": "verkochtaantal, geannuleerd en terugbetaald buiten beschouwing",
 "cs": "prodané množství, bez zrušených a vrácených",
 "ar": "إجمالي الكمية المباعة باستثناء الملغي والمسترد",
 "ja": "キャンセルと返品を除いた売上数量を教えて",
 "zh-hans": "已售数量合计，取消和退款不算",
}

# §4 SD-NN-08 — 수량 대사 (보존식) 질의
RECON = {
 "k": "{po} 로 수입한 물량 중 지금 출고 가능한 정상 재고는 몇 개?",
 "e": "how many good units from {po} are still allocatable?",
}

# §4 SD-NN-02 — 대소문자 모드 경계
CASE_Q = {
 "low": "track shipment {no}",
 "up": "TRACKING label {no}",
}

# §4 SD-NN-12 — 이중부정 퍼널 ("~하지 말고")
FUNNEL = {
 "ko": "장바구니엔 담았는데 쿠폰 오류로 결제 안 간 경로 {excl} 지난달 대비 보여줘",
 "en": "cart added but checkout failed on coupon error, {excl} vs last month",
 "de": "Warenkorb gefüllt, Zahlung am Coupon-Fehler gescheitert, {excl}对比",
 "es": "añadido al carrito pero el pago falló por el cupón, {excl} vs mes pasado",
 "fr": "ajouté au panier mais paiement échoué sur le coupon, {excl} vs mois dernier",
 "it": "aggiunto al carrello ma pagamento fallito per il coupon, {excl} vs mese scorso",
 "pt": "adicionado ao carrinho mas pagamento falhou no cupão, {excl} vs mês passado",
 "nl": "in winkelwagen maar afrekenen mislukt door kortingscode, {excl} vs vorige maand",
 "cs": "v košíku, ale platba selhala kvůli slevě, {excl} proti minulému měsíci",
 "ar": "أضيف إلى السلة وفشل الدفع بسبب القسيمة، {excl} مقارنة بالشهر الماضي",
 "ja": "カートに入れたがクーポン障害で決済未完了、{excl} 先月と比べて",
 "zh-hans": "加了购物车但优惠券故障没结账，{excl} 跟上个月比",
}

# §4 SD-NN-05 — 중첩 품목 행 스코프 (교차 행 거짓 양성 유도)
ROWSCOPE = {
 "k": "中国製 HS 8542 单价 $15 以下の行だけ出して",
 "e": "only rows where origin=CN and hs=8542 and unit price <= 15 USD",
}

# §4 SD-NN-03 — 약가중 표제 (상단 리본 아래 부제목) 분류
WEAKTITLE = {
 "k": "Shipping Advice 서식 문서 찾아줘",
 "e": "find the shipping advice documents",
}

# §4 SD-NN-06 — FMC 541 체화료
DEMI = {
 "k": "{ctr} 컨테이너 체화료 free time 초과했어?",
 "e": "did container {ctr} exceed demurrage free time?",
}

# §4 SD-NN-11 — 다국어 전환율/이탈 (임베딩 생략 폴백에서도 살아야)
INSIGHT = {
 "ko": "쿠폰 행사 이후 전환율하고 이탈 원인 보여줘",
 "ja": "イベント後のコンバージョン率と離脱原因を教えて",
 "zh-hans": "活动之后的转化率和流失原因是什么",
}


def build(L, ctx) -> list[dict]:
    """Ledger 로부터 질의를 만든다. relevant 는 원장 계산값이다."""
    cons = ctx["cons"]
    out = []
    idx = 0

    def emit(tmpl_id, domain, slots, relevant, kind, langs=LANGS, note=""):
        nonlocal idx
        for lang in langs:
            tpl = Q[tmpl_id] if tmpl_id in Q else None
            if tpl is None:
                continue
            t = tpl[lang]
            try:
                q = t.format(**slots)
            except KeyError:
                continue
            out.append({"id": f"{tmpl_id}-{L.bundle_id}-{idx}", "template": tmpl_id,
                        "kind": kind, "domain": domain, "lang": lang,
                        "bundle_id": L.bundle_id, "query": q,
                        "relevant": sorted(set(relevant)), "note": note})
            idx += 1

    emit("N1", "commerce", {"no": cons.po},
         [d.doc_id for d in L.docs], "identifier→N documents")

    sold_rel = [d.doc_id for d in L.docs
                if d.mode == "commerce" and not d.void_status]
    for lang in LANGS:
        out.append({"id": f"SOLD-{L.bundle_id}-{idx}", "template": "SOLD",
                    "kind": "state→aggregate", "domain": "commerce", "lang": lang,
                    "bundle_id": L.bundle_id, "query": SOLD[lang],
                    "relevant": sorted(sold_rel),
                    "note": "취소·환불(void_status) 배제 게이트"})
        idx += 1

    good = L.conservation.get("wr_good_qty")
    for lang, q in zip(LANGS[:3], [RECON["k"].format(po=cons.po),
                                   RECON["e"].format(po=cons.po),
                                   f"{cons.po} 現在出荷できる正常在庫は？"]):
        out.append({"id": f"RECON-{L.bundle_id}-{idx}", "template": "RECON",
                    "kind": "quantity conservation", "domain": "cross", "lang": lang,
                    "bundle_id": L.bundle_id, "query": q,
                    "relevant": sorted(d.doc_id for d in L.docs
                                       if d.expected_type in ("HBL", "WR", "order")),
                    "expected_answer": {"shipped": cons.qty_printed, "good": good,
                                        "hold": L.conservation.get("wr_damaged_hold_qty")},
                    "note": "100 = 98 + 2 대사"})
        idx += 1

    for lang in LANGS:
        p = pack(lang)
        out.append({"id": f"FUNNEL-{L.bundle_id}-{idx}", "template": "FUNNEL",
                    "kind": "double negation funnel", "domain": "analytic", "lang": lang,
                    "bundle_id": L.bundle_id,
                    "query": FUNNEL[lang].format(excl=p["funnel_excl"]),
                    "relevant": sorted(d.doc_id for d in L.docs if d.fmt == "jsonl_analytic"),
                    "note": "이중 부정 극성 + LOGIS_EVAL_NOW_MS 기간 창"})
        idx += 1

    for lang in LANGS:
        p = pack(lang)
        for kw in p["insight"][:2]:
            out.append({"id": f"INSIGHT-{L.bundle_id}-{idx}", "template": "INSIGHT",
                        "kind": "insight fallback", "domain": "analytic", "lang": lang,
                        "bundle_id": L.bundle_id,
                        "query": f"{kw} nasıl?",
                        "relevant": sorted(d.doc_id for d in L.docs if d.fmt == "jsonl_analytic"),
                        "expected_answer": "conversion_insight 라우팅 (embed 생략 시 exact_match)"} | {"lang": lang})
            idx += 1

    ctr = cons.containers[0]
    for lang, q in ((LANGS[0], DEMI["k"].format(ctr=ctr)), (LANGS[1], DEMI["e"].format(ctr=ctr))):
        out.append({"id": f"DEMI-{L.bundle_id}-{idx}", "template": "DEMI",
                    "kind": "FMC 541 billing", "domain": "logistics", "lang": lang,
                    "bundle_id": L.bundle_id, "query": q,
                    "relevant": sorted(d.doc_id for d in L.docs if d.expected_type == "FI"),
                    "note": "AVPU 기준 기산 (§541.6(b)(6))"})
        idx += 1

    for lang in (LANGS[0], LANGS[1]):
        out.append({"id": f"ROW-{L.bundle_id}-{lang}", "template": "ROW",
                    "kind": "nested row scope", "domain": "shipping", "lang": lang,
                    "bundle_id": L.bundle_id, "query": ROWSCOPE["k"] if lang == "ko" else ROWSCOPE["e"],
                    "relevant": sorted(d.doc_id for d in L.docs if d.extra.get("nested_rows")),
                    "note": "교차 행 거짓 양성 0건"})

    for lang in (LANGS[0], LANGS[1]):
        out.append({"id": f"WT-{L.bundle_id}-{lang}", "template": "WEAKTITLE",
                    "kind": "weak-weight title + gumbel", "domain": "shipping", "lang": lang,
                    "bundle_id": L.bundle_id, "query": WEAKTITLE["k"] if lang == "ko" else WEAKTITLE["e"],
                    "relevant": sorted(d.doc_id for d in L.docs if d.expected_type == "SA"),
                    "note": "0.30 ≤ w < 1.00 대역 → resolve_title_values_weighted 합류"})

    for mode, q in CASE_Q.items():
        low = [d for d in L.docs if d.extra.get("case_mode") == "low" or d.extra.get("case_mode") == "up"]
        out.append({"id": f"CASE-{mode}-{L.bundle_id}", "template": "CASE",
                    "kind": "mode case boundary", "domain": "commerce" if mode == "low" else "shipping",
                    "lang": "en", "bundle_id": L.bundle_id,
                    "query": q.format(no=cons.containers[0]),
                    "relevant": sorted(d.doc_id for d in L.docs if d.extra.get("case_mode")),
                    "expected_answer": {"mode": "commerce" if mode == "low" else "shipping"}})

    for lang in ("ko", "ja", "zh-hans"):
        out.append({"id": f"ABBREV-{lang}-{L.bundle_id}", "template": "ABBREV",
                    "kind": "particle-bound abbrev", "domain": "cross", "lang": lang,
                    "bundle_id": L.bundle_id,
                    "query": {"ko": "B/L이랑 인보이스 같이 보여줘",
                              "ja": "B/Lとインボイスを見せて",
                              "zh-hans": "把B/L和发票一起给我"}[lang],
                    "relevant": sorted(d.doc_id for d in L.docs
                                       if d.expected_type in ("BL", "MBL", "HBL", "CI")),
                    "note": "한글 조사 결합 약어 분리 (translit)"})
    return out
