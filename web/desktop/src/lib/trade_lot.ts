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
    CommercialInvoice: "CI",
    PackingList: "PL",
    TransportDoc: "BL",
    CustomsDeclaration: "ED",
    OriginCertificate: "CO",
    DangerousGoods: "DGD",
    InsurancePolicy: "INS",
    SettlementDoc: "LC",
};

function normRef(raw: unknown): string {
    const s = String(raw ?? "").trim().toUpperCase();
    if (!s || ["N/A", "NA", "NULL", "NONE", "NIL", "-", "--", "TBD", "UNKNOWN", "없음"].includes(s)) return "";
    return s.replace(/[^A-Z0-9가-힣]/g, "");
}

export function docCodeOf(item: any): string {
    const raw = String(item?.data?.doc_type ?? item?.type ?? "").trim().toUpperCase();
    return raw || "UNKNOWN";
}

export function resolveDocScope(item: any): { lotRef: string; contractRef: string; consolRef: string } {
    const d = item?.data || item || {};
    const code = docCodeOf(item);
    let lotRef = normRef(d.lot_ref);
    if (!lotRef) {
        for (const k of ["reference_po", "reference_invoice", "reference_bl", "reference_hbl", "reference_hawb", "reference_swb", "reference_awb", "reference_lc"]) {
            const v = normRef(d[k]);
            if (v) { lotRef = v; break; }
        }
    }
    if (!lotRef) {
        const selfNo = normRef(d.doc_number || d.no);
        if (selfNo && ["PO", "CI", "BL", "HBL", "SWB", "AWB", "HAWB", "LC"].includes(code)) lotRef = selfNo;
        else if (selfNo) lotRef = selfNo;
        else lotRef = normRef(item?.id || "");
    }

    let contractRef = normRef(d.contract_ref || d.reference_contract || d.reference_proforma || d.reference_po || d.reference_lc);
    if (!contractRef && ["SC", "PI", "PO", "LC", "LLC"].includes(code)) {
        contractRef = normRef(d.doc_number || d.no);
    }

    let consolRef = normRef(d.consol_ref || d.reference_master_bl || d.reference_master_awb || d.reference_booking || d.booking_number || d.container_number);
    if (!consolRef && ["MBL", "MAWB", "BK", "BC", "CM"].includes(code)) {
        consolRef = normRef(d.doc_number || d.no);
    }
    return { lotRef, contractRef, consolRef };
}

export function summarizeTradeLotLocal(lotRef: string, rawDocs: any[]): LocalLotSummary {
    const activeDocs: any[] = [];
    const supersededDocs: any[] = [];
    let contractRef = "";
    let consolRef = "";

    for (const item of rawDocs) {
        const d = item?.data || item || {};
        const s = resolveDocScope(item);
        if (!contractRef && s.contractRef) contractRef = s.contractRef;
        if (!consolRef && s.consolRef) consolRef = s.consolRef;
        if (d.superseded_by) supersededDocs.push(item);
        else activeDocs.push(item);
    }

    const presentSlots = new Set<string>();
    const presentCodes: string[] = [];
    let hazmat = false;
    let bonded = false;
    let needsIns = false;
    let needsOrigin = false;
    let hasLc = false;
    let switchBl = false;
    const currencies = new Set<string>();
    const flags: string[] = [];
    let hasDecl = false;

    for (const item of activeDocs) {
        const d = item?.data || item || {};
        const code = docCodeOf(item);
        if (!presentCodes.includes(code)) presentCodes.push(code);
        const slot = DOC_SLOT[code];
        if (slot) presentSlots.add(slot);

        if (code === "DGD" || code === "MSDS" || d.un_number || d.hazard_class) hazmat = true;
        if (code === "ED" || code === "ID" || code === "CCC") {
            hasDecl = true;
            needsOrigin = true;
        }
        if (code === "WR" || String(d.special_instructions || "").toLowerCase().match(/bonded|보세/)) bonded = true;
        const inc = String(d.incoterms || "").trim().toUpperCase();
        if (inc === "CIF" || inc === "CIP") needsIns = true;
        if (d.fta_agreement_code) needsOrigin = true;
        if (code === "LC") hasLc = true;
        if (d.currency) currencies.add(String(d.currency).trim().toUpperCase());
        if (d.switch_bl === true || String(d.special_instructions || "").toLowerCase().includes("switch b/l")) switchBl = true;

        const wn = Number(d.weight_net || 0);
        const wg = Number(d.weight_gross || 0);
        const wv = Number(d.weight_vgm ?? d.verified_gross_mass ?? 0);
        const tare = Number(d.container_tare_weight || 0);
        if (wn > 0 && wg > 0 && wn > wg + 1e-3 && !flags.includes("WEIGHT_VOLUME_IMBALANCE")) {
            flags.push("WEIGHT_VOLUME_IMBALANCE");
        }
        if (wv > 0 && wg > 0 && tare > 100 && Math.abs(wv - wg) < 1e-3 && !flags.includes("VGM_GROSS_CONFLATION")) {
            flags.push("VGM_GROSS_CONFLATION");
        }
    }

    const req = ["CommercialInvoice", "PackingList", "TransportDoc", "CustomsDeclaration"];
    if (needsIns) req.push("InsurancePolicy");
    if (needsOrigin) req.push("OriginCertificate");
    if (hazmat) req.push("DangerousGoods");
    if (hasLc) req.push("SettlementDoc");

    const missingDocs = req
        .filter((slot) => !presentSlots.has(slot))
        .map((slot) => SLOT_REP[slot] || slot);

    if (missingDocs.length > 0 && !flags.includes("MISSING_REQUIRED_DOC")) {
        flags.unshift("MISSING_REQUIRED_DOC");
    }
    if (currencies.size > 1 && !flags.includes("AMOUNT_CURRENCY_MISMATCH")) {
        flags.push("AMOUNT_CURRENCY_MISMATCH");
    }

    const hasCrit = flags.some((f) => ["WEIGHT_VOLUME_IMBALANCE", "VGM_GROSS_CONFLATION", "AMOUNT_CURRENCY_MISMATCH", "DATE_CHRONOLOGY_INVERSION", "PARTY_ROLE_CONTAMINATION"].includes(f));
    const auditClass: AuditClass = hasCrit ? "ClassC" : flags.length > 0 ? "ClassB" : "ClassA";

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
