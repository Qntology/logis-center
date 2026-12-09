// ============================================================
//  web/desktop/src/lib/trade_lot.ts
//  Pure client-side mirror of Track B Lot Materialization (`E \ A`),
//  3-tier scope badge extraction, and Audit Class A/B/C triage.
// ============================================================

export type AuditClass = "ClassA" | "ClassB" | "ClassC";

export type TradeFlowFilter = "all" | "missing" | "hold" | "superseded" | "switch";

export interface LocalLotSummary {
    lotRef: string;
    contractRef: string;
    consolRef: string;
    activeDocs: any[];
    supersededDocs: any[];
    presentCodes: string[];
    missingDocs: string[];
    auditFlags: string[];
    auditClass: AuditClass;
    switchBlDetected: boolean;
    requiresBondedInterlock: boolean;
    requiresHazmatInterlock: boolean;
}

const DOC_SLOT: Record<string, string> = {
    PO: "PurchaseOrder", PI: "PurchaseOrder", SC: "PurchaseOrder",
    CI: "CommercialInvoice", CINV: "CommercialInvoice", CSI: "CommercialInvoice",
    PL: "PackingList",
    BL: "TransportDoc", HBL: "TransportDoc", MBL: "TransportDoc", SWB: "TransportDoc",
    AWB: "TransportDoc", MAWB: "TransportDoc", HAWB: "TransportDoc", FCR: "TransportDoc",
    DO: "TransportDoc", AN: "TransportDoc", SA: "TransportDoc", BC: "TransportDoc",
    BK: "TransportDoc", SR: "TransportDoc", CM: "TransportDoc", POD: "TransportDoc", WR: "TransportDoc",
    ED: "CustomsDeclaration", ID: "CustomsDeclaration", CCC: "CustomsDeclaration", EL: "CustomsDeclaration",
    POA: "CustomsDeclaration", BIZ_LIC: "CustomsDeclaration",
    CO: "OriginCertificate", CNM: "OriginCertificate",
    IC: "InspectionQuality", WC: "InspectionQuality", CA: "InspectionQuality", COA: "InspectionQuality",
    PHYTO: "InspectionQuality", PC: "InspectionQuality", HC: "InspectionQuality", FC: "InspectionQuality",
    BEN_CERT: "InspectionQuality", CDR: "InspectionQuality",
    DGD: "DangerousGoods", MSDS: "DangerousGoods",
    INS: "InsurancePolicy", IP: "InsurancePolicy", ICF: "InsurancePolicy",
    LC: "SettlementDoc", LLC: "SettlementDoc", CP: "SettlementDoc", BE: "SettlementDoc",
    TR: "SettlementDoc", LG: "SettlementDoc", SOA: "SettlementDoc", DN: "SettlementDoc",
    CN: "SettlementDoc", TI: "SettlementDoc", FI: "SettlementDoc",
};

const SLOT_REP: Record<string, string> = {
    PurchaseOrder: "PO",
    CommercialInvoice: "CI",
    PackingList: "PL",
    TransportDoc: "BL",
    CustomsDeclaration: "ED",
    OriginCertificate: "CO",
    InspectionQuality: "IC",
    DangerousGoods: "DGD",
    InsurancePolicy: "INS",
    SettlementDoc: "LC",
};

const TITLE_TO_CODE: Record<string, string> = {
    "PURCHASE ORDER": "PO",
    "PROFORMA INVOICE": "PI",
    "SALES CONTRACT": "SC",
    "COMMERCIAL INVOICE": "CI",
    "CUSTOMS INVOICE": "CINV",
    "CONSIGNMENT SUMMARY INVOICE": "CSI",
    "PACKING LIST": "PL",
    "BILL OF LADING": "BL",
    "MASTER BILL OF LADING": "MBL",
    "HOUSE BILL OF LADING": "HBL",
    "SEA WAYBILL": "SWB",
    "AIR WAYBILL": "AWB",
    "MASTER AIR WAYBILL": "MAWB",
    "HOUSE AIR WAYBILL": "HAWB",
    "LETTER OF CREDIT": "LC",
    "LOCAL LETTER OF CREDIT": "LLC",
    "CONFIRMATION OF PURCHASE": "CP",
    "EXPORT DECLARATION": "ED",
    "IMPORT DECLARATION": "ID",
    "CERTIFICATE OF ORIGIN": "CO",
    "INSURANCE POLICY": "INS",
    "PHYTOSANITARY CERTIFICATE": "PHYTO",
    "DANGEROUS GOODS DECLARATION": "DGD",
};

function normRef(raw: unknown): string {
    const s = String(raw ?? "").trim().toUpperCase();
    if (!s || ["N/A", "NA", "NULL", "NONE", "NIL", "-", "--", "TBD", "UNKNOWN", "없음"].includes(s)) return "";
    return s.replace(/[^A-Z0-9가-힣]/g, "");
}

function findRelayValueSorted(data: any, key: string): string {
    if (!data || typeof data !== "object") return "";
    const direct = data[key];
    if (typeof direct === "string" || typeof direct === "number") {
        const cleaned = normRef(direct);
        if (cleaned) return cleaned;
    }
    const keys = Object.keys(data).sort();
    for (const k of keys) {
        const sub = data[k];
        if (Array.isArray(sub)) {
            for (const el of sub) {
                if (el && typeof el === "object") {
                    const v = el[key];
                    if (typeof v === "string" || typeof v === "number") {
                        const cleaned = normRef(v);
                        if (cleaned) return cleaned;
                    }
                }
            }
        } else if (sub && typeof sub === "object") {
            const v = sub[key];
            if (typeof v === "string" || typeof v === "number") {
                const cleaned = normRef(v);
                if (cleaned) return cleaned;
            }
        }
    }
    return "";
}

function numField(d: any, keys: string[]): number {
    if (!d || typeof d !== "object") return 0;
    for (const k of keys) {
        const v = d[k];
        if (typeof v === "number" && Number.isFinite(v) && v > 0) return v;
        if (typeof v === "string") {
            const cleaned = v.replace(/[^0-9.]/g, "");
            const f = Number(cleaned);
            if (cleaned && Number.isFinite(f) && f > 0) return f;
        }
    }
    return 0;
}

function extractLc46aRequiredCodes(doc: any): string[] {
    const out: string[] = [];
    const pushCode = (code: string) => {
        if (!out.includes(code)) out.push(code);
    };
    const texts: string[] = [];
    for (const key of ["field_46a", "docs_required", "required_documents", "special_instructions", "text"]) {
        const v = doc?.[key];
        if (typeof v === "string") texts.push(v);
        else if (Array.isArray(v)) {
            for (const el of v) {
                if (typeof el === "string") texts.push(el);
            }
        }
    }
    const joined = texts.join(" \n ").toLowerCase();
    if (!joined.trim()) return out;
    const hints: Array<[string[], string]> = [
        [["phytosanitary", "phyto", "식물검역"], "PHYTO"],
        [["fumigation", "훈증"], "FC"],
        [["certificate of analysis", "coa", "분석증명"], "COA"],
        [["beneficiary certificate", "beneficiary's certificate", "ben_cert", "수익자증명"], "BEN_CERT"],
        [["health certificate", "sanitary certificate", "위생증명"], "HC"],
        [["inspection certificate", "sgs", "검사증명"], "IC"],
        [["weight certificate", "중량증명"], "WC"],
        [["certificate of origin", "원산지증명"], "CO"],
        [["insurance policy", "insurance certificate", "보험증권"], "INS"],
        [["commercial invoice", "상업송장"], "CI"],
        [["packing list", "포장명세서"], "PL"],
        [["bill of lading", "b/l", "선하증권"], "BL"],
        [["air waybill", "awb", "항공운송장"], "AWB"],
        [["dangerous goods", "dgd", "위험물"], "DGD"],
        [["msds", "material safety"], "MSDS"],
    ];
    for (const [kws, code] of hints) {
        if (kws.some((kw) => joined.includes(kw))) pushCode(code);
    }
    const validTok = new Set(["PHYTO", "FC", "COA", "CA", "BEN_CERT", "IC", "WC", "HC", "CO", "INS", "CI", "PL", "BL", "AWB", "DGD", "MSDS"]);
    for (const tok of joined.split(/[^a-z0-9_]+/)) {
        const up = tok.toUpperCase();
        if (validTok.has(up)) pushCode(up);
    }
    return out;
}

function detectPartyContaminationLocal(d: any): boolean {
    const kws = ["bank", "nvocc", "freight forwarder", "customs broker", "은행", "관세사", "포워딩"];
    for (const key of ["sender_name", "recipient_name"]) {
        const name = String(d?.[key] ?? "").toLowerCase();
        if (name && kws.some((kw) => name.includes(kw))) return true;
    }
    return false;
}

export function docCodeOf(item: any): string {
    const raw = String(item?.data?.doc_type ?? item?.data?.type ?? item?.type ?? "").trim().toUpperCase();
    if (!raw) return "UNKNOWN";
    return TITLE_TO_CODE[raw] || raw;
}

export function resolveDocScope(item: any): { lotRef: string; contractRef: string; consolRef: string } {
    const d = item?.data || item || {};
    const code = docCodeOf(item);
    let lotRef = normRef(d.lot_ref);
    if (!lotRef) {
        for (const k of [
            "reference_po", "po_number", "order_number",
            "reference_invoice", "invoice_number",
            "reference_bl", "reference_hbl", "reference_hawb", "reference_swb", "reference_awb", "bl_number", "awb_number", "airway_bill_number",
            "reference_lc", "lc_number",
        ]) {
            const v = findRelayValueSorted(d, k);
            if (v) { lotRef = v; break; }
        }
    }
    if (!lotRef) {
        const selfNo = findRelayValueSorted(d, "doc_number") || findRelayValueSorted(d, "document_number") || normRef(d.no);
        if (selfNo) lotRef = selfNo;
        else lotRef = normRef(item?.id || "");
    }

    let contractRef = normRef(d.contract_ref);
    if (!contractRef) {
        for (const k of ["reference_contract", "contract_number", "reference_proforma", "reference_po", "po_number", "order_number", "reference_lc", "lc_number", "reference_local_lc"]) {
            const v = findRelayValueSorted(d, k);
            if (v) { contractRef = v; break; }
        }
    }
    if (!contractRef && ["SC", "PI", "PO", "LC", "LLC"].includes(code)) {
        contractRef = findRelayValueSorted(d, "doc_number") || findRelayValueSorted(d, "document_number") || normRef(d.no);
    }

    let consolRef = normRef(d.consol_ref);
    if (!consolRef) {
        for (const k of ["reference_master_bl", "reference_master_awb", "reference_booking", "booking_number", "container_number", "reference_manifest"]) {
            const v = findRelayValueSorted(d, k);
            if (v) { consolRef = v; break; }
        }
    }
    if (!consolRef && ["MBL", "MAWB", "BK", "BC", "CM"].includes(code)) {
        consolRef = findRelayValueSorted(d, "doc_number") || findRelayValueSorted(d, "document_number") || normRef(d.no);
    }
    return { lotRef, contractRef, consolRef };
}

export function summarizeTradeLotLocal(lotRef: string, rawDocs: any[]): LocalLotSummary {
    const activeDocs: any[] = [];
    const supersededDocs: any[] = [];
    let contractRef = "";
    let consolRef = "";
    let hasExplicitSupersede = false;

    const meta = rawDocs.map((item, idx) => {
        const d = item?.data || item || {};
        const code = docCodeOf(item);
        const key = normRef(d.doc_number || d.no || "");
        const seq = Number(d.amendment_seq || 0);
        const supersedesKey = normRef(d.supersedes_doc || "");
        const statusRaw = String(d.amendment_status || "").trim().toLowerCase();
        const accepted = !["rejected", "pending"].includes(statusRaw);
        return { item, idx, d, code, key, seq, supersedesKey, accepted };
    });

    const supersededIndices = new Set<number>();
    for (let i = 0; i < meta.length; i++) {
        if (meta[i].d.superseded_by) supersededIndices.add(i);
    }
    // 1) Explicit `supersedes_doc` links
    for (const mNew of meta) {
        if (!mNew.accepted || !mNew.supersedesKey) continue;
        for (const mOld of meta) {
            if (mOld.idx !== mNew.idx && mOld.key && mOld.key === mNew.supersedesKey && mOld.key !== mNew.key) {
                supersededIndices.add(mOld.idx);
                hasExplicitSupersede = true;
            }
        }
    }
    // 2) Implicit sequential revisions sharing (doc_type, doc_number)
    const seqGroups = new Map<string, typeof meta>();
    for (const m of meta) {
        if (m.supersedesKey || !m.accepted || !m.key) continue;
        const gk = `${m.code}::${m.key}`;
        if (!seqGroups.has(gk)) seqGroups.set(gk, []);
        seqGroups.get(gk)!.push(m);
    }
    for (const grp of seqGroups.values()) {
        if (grp.length < 2) continue;
        grp.sort((a, b) => a.seq - b.seq);
        for (let i = 0; i + 1 < grp.length; i++) {
            if (grp[i].seq < grp[i + 1].seq && grp[i].idx !== grp[i + 1].idx) {
                supersededIndices.add(grp[i].idx);
                hasExplicitSupersede = true;
            }
        }
    }

    for (const m of meta) {
        const s = resolveDocScope(m.item);
        if (!contractRef && s.contractRef) contractRef = s.contractRef;
        if (!consolRef && s.consolRef) consolRef = s.consolRef;
        if (supersededIndices.has(m.idx)) supersededDocs.push(m.item);
        else activeDocs.push(m.item);
    }

    const presentSlots = new Set<string>();
    const presentCodes: string[] = [];
    const dynamicRequiredCodes: string[] = [];
    let hazmat = false;
    let bonded = false;
    let needsIns = false;
    let needsOrigin = false;
    let hasLc = false;
    let isExwOnly = false;
    let hasNonExwIncoterm = false;
    let hasShipmentStage = false;
    let switchBl = false;
    const currencies = new Set<string>();
    const flags: string[] = [];
    let hasDecl = false;
    let chronologyInverted = false;
    let partyContaminated = false;
    let isAir = false;
    let lastIncoterm = "";
    let lastFreightTerm = "";
    let ciAmt = 0;
    let declVal = 0;
    let lotWeightNet = 0;
    let lotWeightGross = 0;
    let lotWeightVgm = 0;
    let lotTare = 0;
    let itemNetSum = 0;
    let hasItemNet = false;
    const docGrossWeights: number[] = [];
    const docNetWeights: number[] = [];

    for (const item of activeDocs) {
        const d = item?.data || item || {};
        const code = docCodeOf(item);
        if (code !== "UNKNOWN" && !presentCodes.includes(code)) presentCodes.push(code);
        const slot = DOC_SLOT[code];
        if (slot) presentSlots.add(slot);
        if (code !== "UNKNOWN" && !["PO", "PI", "SC", "LC", "LLC"].includes(code)) hasShipmentStage = true;

        if (code === "DGD" || code === "MSDS" || d.un_number || d.hazard_class) hazmat = true;
        if (code === "ED" || code === "ID" || code === "CCC") {
            hasDecl = true;
            if (!declVal) declVal = numField(d, ["dutiable_value", "amount"]);
        }
        if (code === "CI" && !ciAmt) ciAmt = numField(d, ["amount", "grand_total_amount"]);
        if (code === "WR" || String(d.special_instructions || "").toLowerCase().match(/bonded|보세|fta/)) bonded = true;
        const inc = String(d.incoterms || "").trim().toUpperCase();
        if (inc) {
            lastIncoterm = inc;
            if (inc === "CIF" || inc === "CIP") needsIns = true;
            if (inc === "EXW") isExwOnly = true;
            else hasNonExwIncoterm = true;
        }
        const ft = String(d.freight_payment_term || "").trim().toLowerCase();
        if (ft) lastFreightTerm = ft;

        if (code === "AWB" || code === "MAWB" || code === "HAWB") isAir = true;
        if (d.fta_agreement_code || code === "ED") needsOrigin = true;
        if (code === "LC" || code === "LLC" || code === "CP") {
            hasLc = true;
            if (code === "LC") {
                for (const rc of extractLc46aRequiredCodes(d)) {
                    if (!dynamicRequiredCodes.includes(rc)) dynamicRequiredCodes.push(rc);
                }
            }
        }
        if (d.currency) {
            const c = String(d.currency).trim().toUpperCase();
            if (c) currencies.add(c);
        }
        if (d.switch_bl === true || String(d.special_instructions || "").toLowerCase().match(/switch b\/l|switch bill/)) switchBl = true;
        if (detectPartyContaminationLocal(d)) partyContaminated = true;
        const etd = String(d.etd || "").trim();
        const eta = String(d.eta || "").trim();
        if (etd.length >= 10 && eta.length >= 10 && eta < etd) chronologyInverted = true;

        const dn = numField(d, ["weight_net"]);
        const dg = numField(d, ["weight_gross"]);
        if (dn > 0) docNetWeights.push(dn);
        if (dg > 0) docGrossWeights.push(dg);
        if (!lotWeightNet && dn > 0) lotWeightNet = dn;
        if (!lotWeightGross && dg > 0) lotWeightGross = dg;
        if (!lotWeightVgm) lotWeightVgm = numField(d, ["weight_vgm", "verified_gross_mass"]);
        if (!lotTare) lotTare = numField(d, ["container_tare_weight"]);
        if (!hasItemNet) {
            for (const ak of ["items", "line_items"]) {
                const arr = d[ak];
                if (Array.isArray(arr)) {
                    for (const it of arr) {
                        const iw = numField(it, ["item_net_weight", "net_weight"]);
                        if (iw > 0) {
                            hasItemNet = true;
                            itemNetSum += iw;
                        }
                    }
                    if (hasItemNet) break;
                }
            }
        }
    }

    const req = ["CommercialInvoice", "PackingList", "TransportDoc"];
    if (hasShipmentStage && !(isExwOnly && !hasNonExwIncoterm)) req.push("CustomsDeclaration");
    if (needsIns) req.push("InsurancePolicy");
    if (needsOrigin) req.push("OriginCertificate");
    if (hazmat) req.push("DangerousGoods");
    if (hasLc) req.push("SettlementDoc");
    for (const rc of dynamicRequiredCodes) {
        const s = DOC_SLOT[rc];
        if (s && !req.includes(s)) req.push(s);
    }

    const missingDocs = req
        .filter((slot) => !presentSlots.has(slot))
        .map((slot) => SLOT_REP[slot] || slot);
    for (const rc of dynamicRequiredCodes) {
        const norm = rc === "CA" ? "COA" : rc;
        const present = presentCodes.some((c) => {
            if (c === rc) return true;
            if (norm === "COA") return c === "CA" || c === "COA";
            if (rc === "BL") return ["BL", "HBL", "MBL", "SWB"].includes(c);
            if (rc === "AWB") return ["AWB", "MAWB", "HAWB"].includes(c);
            if (rc === "INS") return ["INS", "IP", "ICF"].includes(c);
            return false;
        });
        if (!present && !missingDocs.includes(rc)) missingDocs.push(rc);
    }

    if (missingDocs.length > 0 && !flags.includes("MISSING_REQUIRED_DOC")) {
        flags.unshift("MISSING_REQUIRED_DOC");
    }

    const netExceedsGross = lotWeightNet > 0 && lotWeightGross > 0 && lotWeightNet > lotWeightGross + 1e-3;
    const itemOverflow = lotWeightNet > 0 && hasItemNet && itemNetSum > lotWeightNet + Math.max(0.01 * lotWeightNet, 1.0);
    const vgmConflated = lotWeightVgm > 0 && lotWeightGross > 0 && lotTare > 100 && Math.abs(lotWeightVgm - lotWeightGross) < 1e-3;
    const vgmMismatch = lotWeightVgm > 0 && lotWeightGross > 0 && (
        lotTare > 0
            ? Math.abs(lotWeightVgm - (lotWeightGross + lotTare)) > Math.max(0.02 * lotWeightVgm, 50.0)
            : lotWeightVgm + 1e-3 < lotWeightGross
    );
    const gMismatch = docGrossWeights.length >= 2 && (Math.max(...docGrossWeights) - Math.min(...docGrossWeights)) > Math.max(0.01 * Math.max(...docGrossWeights), 1.0);
    const nMismatch = docNetWeights.length >= 2 && (Math.max(...docNetWeights) - Math.min(...docNetWeights)) > Math.max(0.01 * Math.max(...docNetWeights), 1.0);

    if ((netExceedsGross || itemOverflow || vgmMismatch || gMismatch || nMismatch) && !flags.includes("WEIGHT_VOLUME_IMBALANCE")) {
        flags.push("WEIGHT_VOLUME_IMBALANCE");
    }
    if (vgmConflated && !flags.includes("VGM_GROSS_CONFLATION")) {
        flags.push("VGM_GROSS_CONFLATION");
    }
    const valueVariance = ciAmt > 0 && declVal > 0 && (Math.abs(ciAmt - declVal) / ciAmt) > 0.25;
    if ((currencies.size > 1 || valueVariance) && !flags.includes("AMOUNT_CURRENCY_MISMATCH")) {
        flags.push("AMOUNT_CURRENCY_MISMATCH");
    }
    const incoConflict = Boolean(
        lastIncoterm && (
            (isAir && ["FOB", "FAS", "CFR", "CIF"].includes(lastIncoterm))
            || ((lastIncoterm === "CIF" || lastIncoterm === "CIP") && lastFreightTerm.includes("collect"))
        )
    );
    if (incoConflict && !flags.includes("INCOTERMS_TRANSPORT_CONFLICT")) {
        flags.push("INCOTERMS_TRANSPORT_CONFLICT");
    }
    if (chronologyInverted && !flags.includes("DATE_CHRONOLOGY_INVERSION")) {
        flags.push("DATE_CHRONOLOGY_INVERSION");
    }
    if (partyContaminated && !flags.includes("PARTY_ROLE_CONTAMINATION")) {
        flags.push("PARTY_ROLE_CONTAMINATION");
    }
    if (switchBl && supersededDocs.length === 0 && !hasExplicitSupersede && !flags.includes("AMENDMENT_OR_SWITCH_UNRESOLVED")) {
        flags.push("AMENDMENT_OR_SWITCH_UNRESOLVED");
    }

    const classCFlags = new Set([
        "WEIGHT_VOLUME_IMBALANCE",
        "VGM_GROSS_CONFLATION",
        "AMOUNT_CURRENCY_MISMATCH",
        "DATE_CHRONOLOGY_INVERSION",
        "PARTY_ROLE_CONTAMINATION",
    ]);
    const auditClass: AuditClass = flags.some((f) => classCFlags.has(f)) ? "ClassC" : flags.length > 0 ? "ClassB" : "ClassA";

    return {
        lotRef,
        contractRef,
        consolRef,
        activeDocs,
        supersededDocs,
        presentCodes,
        missingDocs,
        auditFlags: flags,
        auditClass,
        switchBlDetected: switchBl,
        requiresBondedInterlock: bonded && hasDecl,
        requiresHazmatInterlock: hazmat,
    };
}
