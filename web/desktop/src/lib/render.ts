// ==========================================
// [PARITY] Cloud front.js Renderer Engine
// ==========================================
import { TRADING_DOC_CODES } from "../modes/types";
import { resolveDocScope, summarizeTradeLotLocal } from "./trade_lot";

export const selector = {
    app: "logis-app",
    mobile: "logis-mobile",
    desktop: "logis-desktop",
    result: "logis-result",
    info: "logis-info",
    relate: "logis-relate",
    active: "active",
    visited: "visited",
    completed: "completed",
    checkbox: "logis-checkbox",
    label: "logis-label",
    created_at: "field-created-at",
    status: "field-status",
    title: "field-title",
    currency: "field-currency",
    more: "more-content" // 클라우드의 동적 more 클래스를 대체하는 정적 클래스
};

export function parseStatus(status: any): string {
    if (status == 1) return 'progress';
    if (status == 2) return 'stop';
    if (status == 3) return 'cancel';
    if (status == 4) return 'refund';
    if (status == 5) return 'return';
    if (status == 6) return 'error';
    if (status == 7) return 'expire';
    if (status == 8) return 'exchange';
    if (status == 9) return 'complete';
    if (status == 10) return 'draft';
    if (status == 11) return 'show';
    if (status == 12) return 'hide';
    return status?.toString() || '';
}

export function time2text(dateVal: any): string {
    const date = new Date(dateVal);
    const seconds = Math.floor((new Date().getTime() - date.getTime()) / 1000);
    
    let interval = seconds / 31536000;
    if (interval > 1) return Math.floor(interval) + " years";
    
    interval = seconds / 2592000;
    if (interval > 1) return Math.floor(interval) + " months";
    
    interval = seconds / 86400;
    if (interval > 1) return Math.floor(interval) + " days";
    
    interval = seconds / 3600;
    if (interval > 1) return Math.floor(interval) + " hours";
    
    interval = seconds / 60;
    if (interval > 1) return Math.floor(interval) + " minutes";
    
    return Math.floor(seconds) + " seconds";
}

// 🌟 [ALMOST EQUAL] 키 개수가 같고, 값이 다른 키가 '정확히 1개 이하' 일 때 동일 레코드로 판정합니다.
//  낙관적 로컬 talk 행과 서버가 발급한 talk 행은 { role, text } 가 완전히 같고
//  id 하나만 다르므로 diffCount === 1 이 되어 여기서 true 가 나옵니다.
//  서버 id 는 hashId() 난수라 클라이언트가 예측할 수 없기 때문에,
//  '내용 동일성' 으로 승계 판정을 하는 이 함수가 유일한 조정 수단입니다.
export function isAlmostEqual(obj1: any, obj2: any): boolean {
    if (!obj1 || !obj2) return false;
    if (Object.keys(obj1).length === 0 || Object.keys(obj2).length === 0) return false;
    const keys1 = Object.keys(obj1);
    const keys2 = Object.keys(obj2);
    if (keys1.length !== keys2.length) return false;
    
    let diffCount = 0;
    for (const key of keys1) {
        if (obj2.hasOwnProperty(key)) {
            if (obj1[key] !== obj2[key]) diffCount++;
            if (diffCount > 1) return false; 
        }
    }
    return true; 
}

export function item2html(item: any, checked: boolean = false, currentUrl: string = ""): string {
    let href = '';
    if (item.data && item.data.link) {
        href = item.data.link;
    } else if (item.link) {
        href = item.link;
    }

    // `front.js`의 URL 파라미터 비교를 통한 자동 확장 로직 (간소화)
    let more = true; // 기본적으로 확장 데이터 렌더링 허용
    if (href && currentUrl) {
        try {
            const itemUrl = new URL(href, 'http://localhost');
            const footUrl = new URL(currentUrl);
            if (itemUrl.pathname === footUrl.pathname) more = true;
        } catch(e) {}
    }

    const docId = item.id || item.uuid || (item.data && item.data.id) || item.index || Math.random().toString(36).substr(2, 9);
    
    // 🌟 v4 : 봉투 루트를 우선 읽되, 구버전 데이터를 위해 data.* 폴백을 둡니다.
    const createdTs = item.created_at ?? item.data?.created_at ?? 0;
    const updatedTs = item.updated_at ?? item.data?.updated_at ?? 0;
    const modeStr = item.mode ?? item.data?.mode ?? 'commerce';
    const isSuperseded = Boolean(item.data?.superseded_by);

    let body = `<input type="checkbox" id="more-${docId}" class="toggle-more" ${checked ? 'disabled checked' : ''} style="display:none;" />`;
    body += `<div id="${docId}" class="${selector.result}${isSuperseded ? ' superseded' : ''}" data-type="${item.type || ''}" data-mode="${modeStr}" data-created-at="${createdTs}" data-updated-at="${updatedTs}">`;

    let itemType = item.type || "unknown";

    // 🌟 [TRADING FULL SET] 58종 무역·포워딩 서식 전체를 shipping 카드로 라우팅합니다.
    const tradeDocs = [
        ...TRADING_DOC_CODES,
        'shipping_doc', 'shipping'
    ];

    if (item.type === "sales" || item.type === "goods" || item.type === "order") {
        itemType = "sales";
        // 🌟 [CRITICAL FIX] 화면 표시용 타입을 무조건 'order'로 덮어씌우던 원흉(하드코딩) 제거!
        // 이제 DB에 저장된 실제 타입(goods 등)이 UI에 그대로 노출됩니다.
    } else if (item.type === "event" || item.type === "coupon") {
        itemType = "event";
    } else if (tradeDocs.includes(item.type) || tradeDocs.includes(item.type?.toUpperCase())) {
        itemType = "shipping"; // 🌟 무역/선적 문서 전용 타입
    } else if (item.type === "receiving" || item.type === "tracking") {
        itemType = "tracking";
    }

    // 템플릿 생성 함수 (front.js의 Tpl 함수와 100% 동일한 로직)
    function Tpl(itm: any, key: string, unitStr?: string) {
        let _value: any = '';
        let _unit = '';
        let _name = key.replace(/_/gi, " ");

        if (typeof itm[key] !== "undefined") _value = itm[key];
        else if (itm.data && typeof itm.data[key] !== "undefined") _value = itm.data[key];

        if (_value && key === "status") {
            _value = parseStatus(_value) || _value;
        }

        if (unitStr) {
            if (typeof itm[unitStr] !== "undefined") _unit = ` (${itm[unitStr]})`;
            else if (itm.data && typeof itm.data[unitStr] !== "undefined") _unit = ` (${itm.data[unitStr]})`;
        }

        let props = '';
        let tagName = 'div';

        if (key === 'title') {
            tagName = 'a';
            if (itm.data && itm.data.link) {
                // 클릭 시 외부 링크가 아닌 내부 앱 이벤트가 동작하도록 바인딩
                props = `href="javascript:void(0);" onclick="document.dispatchEvent(new CustomEvent('nav-link', {detail: '${itm.data.link}'}));"`;
            }
        }

        // 🌟 [DATE KEYS v2] 무역 서식의 날짜 축(etd/eta/expiry_date)을 추가합니다.
        //    이 목록에 없으면 원시 타임스탬프(1735689600000)가 그대로 노출됩니다.
        const DATE_KEYS = [
            "created_at", "updated_at", "started_at", "expired_at",
            "issue_date", "etd", "eta", "expiry_date",
            "shipped_on_board_date", "declaration_date", "contract_date"
        ];
        if (DATE_KEYS.includes(key)) {
            if (_value) _value = time2text(_value);
            if (key === "created_at") {
                _name = _value; 
                _value = `<label for="more-${docId}" class="more-label" style="cursor:pointer;">More</label>`;
            }
        }

        if (key === "status") {
            _name = itm.type || "status";
        }

        if (key !== "created_at") {
            let input_type = 'text';
            if (typeof _value === "string") {
                // XSS 쉴드 (front.js 로직 완벽 이식)
                _value = _value.replace(/\\/g, '\\\\')
                               .replace(/&/g, '&amp;')
                               .replace(/</g, '&lt;')
                               .replace(/>/g, '&gt;')
                               .replace(/"/g, '&quot;')
                               .replace(/'/g, '&#39;');
                if (key.indexOf('date') > -1) input_type = 'date';
            } else if (typeof _value === "number") {
                input_type = 'number';
            }
            
            // 원래는 input 박스를 그렸지만, 읽기 전용 앱이므로 span 렌더링 유지
            _value = `<span class="value">${_value}</span>`;
        }

        if (!_value || _value === `<span class="value"></span>` || _value === `<span class="value">null</span>`) return '';

        return `
            <${tagName} ${props} class="${selector.info} ${key}">
                <strong>${_name}</strong>
                <span>${_value}<i class="unit">${_unit}</i></span>
            </${tagName}>
        `;
    }

    // --- 타입별 HTML 조립 (front.js 패리티) ---
    // 🌟 Shipping / Trading 전용 UI
    if (itemType === "shipping") {
        // 🌟 v4 : status 는 봉투가 아니라 data.status 입니다.
        //    canonicalize 가 정수 코드로 확정했으므로 parseStatus 로 문자열화합니다.
        if (item.data && item.data.status !== undefined) {
            item.data.status = parseStatus(item.data.status);
        }

        // 🌟 [DOC TYPE BADGE] 무역 실무자는 'B/L 인가 AWB 인가' 를 가장 먼저 봅니다.
        //    doc_type 이 없으면 봉투 type 을 폴백으로 씁니다.
        if (item.data && !item.data.doc_type && item.type) {
            item.data.doc_type = item.type;
        }

        body += `
            ${Tpl(item, "doc_type")}
            ${Tpl(item, "status")}
            ${Tpl(item, "doc_number")}
            ${Tpl(item, "no")}
            ${Tpl(item, "vessel")}
        `;
        {
            const rawD = item.data || {};
            const hasFlowMeta = Boolean(
                rawD.lot_ref || rawD.contract_ref || rawD.consol_ref
                || rawD.superseded_by || rawD.amendment_seq || rawD.switch_bl
                || rawD.weight_vgm || rawD.audit_class || rawD.missing_docs
            );
            if (hasFlowMeta) {
                const scope = resolveDocScope(item);
                const lotSummary = summarizeTradeLotLocal(scope.lotRef, [item]);
                const badges: string[] = [];
                if (scope.lotRef) badges.push(`<span class="trade-badge scope" data-lot-ref="${scope.lotRef}" title="Lot Scope">LOT:${scope.lotRef}</span>`);
                if (scope.contractRef) badges.push(`<span class="trade-badge contract" title="Contract Scope">SC:${scope.contractRef}</span>`);
                if (scope.consolRef) badges.push(`<span class="trade-badge consol" title="Consolidation Scope">CONSOL:${scope.consolRef}</span>`);
                if (rawD.switch_bl) badges.push(`<span class="trade-badge class-b">SWITCH B/L</span>`);
                if (rawD.superseded_by) badges.push(`<span class="trade-badge muted">SUPERSEDED</span>`);
                else if (rawD.amendment_seq) badges.push(`<span class="trade-badge">AMD #${rawD.amendment_seq}</span>`);
                if (lotSummary.auditClass === "ClassC") badges.push(`<span class="trade-badge class-c">HOLD (C)</span>`);
                else if (lotSummary.auditClass === "ClassB") badges.push(`<span class="trade-badge class-b">CHECK (B)</span>`);
                else badges.push(`<span class="trade-badge class-a">CLEAR (A)</span>`);
                if (badges.length > 0) {
                    body += `<div class="trade-badges">${badges.join("")}</div>`;
                }
            }
        }
        body += `<div class="${selector.more}">`;
        if (more) {
            body += `
                ${Tpl(item, "voyage_number")}
                ${Tpl(item, "pol")}
                ${Tpl(item, "pod")}
                ${Tpl(item, "pol_locode")}
                ${Tpl(item, "pod_locode")}
                ${Tpl(item, "place_receipt")}
                ${Tpl(item, "place_delivery")}
                ${Tpl(item, "etd")}
                ${Tpl(item, "eta")}
                ${Tpl(item, "transport_mode")}
                ${Tpl(item, "incoterms")}
                ${Tpl(item, "incoterms_place")}
                ${Tpl(item, "payment_terms")}
                ${Tpl(item, "freight_payment_term")}
                ${Tpl(item, "sender_name")}
                ${Tpl(item, "sender_address")}
                ${Tpl(item, "recipient_name")}
                ${Tpl(item, "recipient_address")}
                ${Tpl(item, "notify_party_name")}
                ${Tpl(item, "forwarder_name")}
                ${Tpl(item, "carrier_name")}
                ${Tpl(item, "issuing_bank")}
                ${Tpl(item, "amount", "currency")}
                ${Tpl(item, "subtotal_amount", "currency")}
                ${Tpl(item, "tax_amount", "currency")}
                ${Tpl(item, "freight_amount", "currency")}
                ${Tpl(item, "insurance_amount", "currency")}
                ${Tpl(item, "local_charges", "currency")}
                ${Tpl(item, "container_number")}
                ${Tpl(item, "seal_number")}
                ${Tpl(item, "package_count", "package_unit")}
                ${Tpl(item, "weight_gross")}
                ${Tpl(item, "weight_vgm")}
                ${Tpl(item, "container_tare_weight")}
                ${Tpl(item, "weight_net")}
                ${Tpl(item, "volume")}
                ${Tpl(item, "chargeable_weight")}
                ${Tpl(item, "revenue_ton")}
                ${Tpl(item, "marks_numbers")}
                ${Tpl(item, "hs_code")}
                ${Tpl(item, "origin_criterion")}
                ${Tpl(item, "reference_invoice")}
                ${Tpl(item, "reference_lc")}
                ${Tpl(item, "reference_booking")}
                ${Tpl(item, "reference_master_bl")}
                ${Tpl(item, "reference_hbl")}
                ${Tpl(item, "reference_master_awb")}
                ${Tpl(item, "reference_hawb")}
                ${Tpl(item, "issue_date")}
                ${Tpl(item, "expiry_date")}
            `.trim();
        }
        body += `</div>${Tpl(item, "created_at")}`;

    } else if (itemType === "sales") {
        body += `
            ${Tpl(item, "status")}
            ${Tpl(item, "title")}
            ${Tpl(item, "sale_price", "currency")}
        `;
        body += `<div class="${selector.more}">`;
        if (more) {
            body += `
                ${Tpl(item, "price", "currency")}
                ${Tpl(item, "quantity")}
                ${Tpl(item, "width")}
                ${Tpl(item, "height")}
                ${Tpl(item, "length")}
                ${Tpl(item, "weight")}
                ${Tpl(item, "supply_price", "currency")}
                ${Tpl(item, "discount", "currency")}
                ${Tpl(item, "reward_point")}
                ${Tpl(item, "shipping_fee", "currency")}
                ${Tpl(item, "shipping_method")}
                ${Tpl(item, "shipping_duration")}
                ${Tpl(item, "tax_included")}
                ${Tpl(item, "release_date")}
                ${Tpl(item, "manufacture_date")}
                ${Tpl(item, "expiration_date")}
            `.trim();
        }
        body += `</div>${Tpl(item, "created_at")}`;

    } else if (itemType === "tracking") {
        if (item.data && item.data.status !== undefined) {
            item.data.status = parseStatus(item.data.status);
        }
        body += `
            ${Tpl(item, "status")}
            ${Tpl(item, "text")}
            ${Tpl(item, "title")}
        `;
        body += `<div class="${selector.more}">`;
        if (item.data || more) {
            body += `
                ${Tpl(item, "sender_name")}
                ${Tpl(item, "sender_address")}
                ${Tpl(item, "sender_phone")}
                ${Tpl(item, "recipient_name")}
                ${Tpl(item, "recipient_address")}
                ${Tpl(item, "recipient_phone")}
            `.trim();
        }
        body += `</div>${Tpl(item, "created_at")}`;

    } else if (itemType === "event") {
        if (item.data && item.data.status !== undefined) {
            item.data.status = parseStatus(item.data.status);
        }
        body += `
            ${Tpl(item, "status")}
            ${Tpl(item, "title")}
            ${Tpl(item, "discount")}
        `;
        body += `<div class="${selector.more}">`;
        if (more) {
            body += `
                ${Tpl(item, "code")}
                ${Tpl(item, "quantity")}
                ${Tpl(item, "usage_per")}
                ${Tpl(item, "usage_limit")}
                ${Tpl(item, "new_customer_only")}
                ${Tpl(item, "min_order_amount")}
                ${Tpl(item, "max_discount_amount")}
                ${Tpl(item, "first_purchase_only")}
                ${Tpl(item, "region_restrictions")}
            `.trim();
        }
        body += `</div>${Tpl(item, "created_at")}`;
    } else {
        // Fallback for Unknown Types
        body += `
            ${Tpl(item, "status")}
            ${Tpl(item, "title")}
            ${Tpl(item, "created_at")}
        `;
    }

    body += `<input type="hidden" readonly name="${selector.created_at}" value="${createdTs || 'undefined'}" />`;

    // 🌟 [SEARCH BADGE] Dexie 플랜이 어떤 조건으로 이 문서를 통과시켰는지 표시합니다.
    if (item.data && item.data.search_badge) {
        body += `<div class="${selector.info} search-badge" style="opacity:0.7;">
            <strong>match</strong>
            <span><span class="value">${item.data.search_badge}</span></span>
        </div>`;
    }

    // 🌟 [RELAY ANCHOR] v4 : 연관 키가 data.* 로 이동했습니다.
    const d = item.data || {};
    body += `<div class="${selector.relate}" index="${d.index ?? ''}" event="${d.event ?? ''}" views="${d.views ?? ''}" goods="${d.goods ?? ''}" tracking="${d.tracking ?? ''}"></div>`;

    body += `</div>`; // Close .logis-result

    return body;
}