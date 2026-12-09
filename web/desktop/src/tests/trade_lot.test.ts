import { describe, expect, it } from "vitest";
import { item2html } from "../lib/render";
import { docCodeOf, resolveDocScope, summarizeTradeLotLocal } from "../lib/trade_lot";

function render(item: any): DocumentFragment {
  const tpl = document.createElement("template");
  tpl.innerHTML = item2html(item, false);
  return tpl.content;
}

describe("trade_lot & 58-doc UI rendering", () => {
  it("routes MBL, MAWB, HAWB cleanly as shipping cards and separates VGM", () => {
    for (const code of ["MBL", "MAWB", "HAWB"]) {
      const frag = render({
        id: `id-${code}`,
        type: code,
        data: {
          doc_type: code,
          doc_number: `${code}-100`,
          lot_ref: "LOT100",
          consol_ref: "MBL999",
          weight_gross: 10000,
          weight_vgm: 12200,
          container_tare_weight: 2200,
        },
      });
      const card = frag.querySelector<HTMLElement>(".logis-result")!;
      expect(card.querySelector(".doc_type .value")?.textContent).toBe(code);
      expect(card.querySelector(".weight_vgm .value")?.textContent).toBe("12200");
      expect(card.querySelector(".weight_gross .value")?.textContent).toBe("10000");
      expect(card.querySelector(".trade-badge.scope")?.textContent).toBe("LOT:LOT100");
      expect(card.querySelector(".trade-badge.consol")?.textContent).toBe("CONSOL:MBL999");
    }
  });

  it("isolates distinct house lots sharing MBL/booking and flags missing docs + VGM conflation", () => {
    const hblA = {
      id: "a1",
      type: "HBL",
      data: { doc_number: "HBL-A1", reference_master_bl: "MBL-1", container_number: "MSKU1234567" },
    };
    const hblB = {
      id: "b1",
      type: "HBL",
      data: { doc_number: "HBL-B2", reference_master_bl: "MBL-1", container_number: "MSKU1234567" },
    };
    const scopeA = resolveDocScope(hblA);
    const scopeB = resolveDocScope(hblB);
    expect(scopeA.lotRef).not.toBe(scopeB.lotRef);
    expect(scopeA.consolRef).toBe("MBL1");
    expect(scopeB.consolRef).toBe("MBL1");

    const sum = summarizeTradeLotLocal("PO1", [
      { type: "CI", data: { doc_number: "CI-1", incoterms: "CIF", weight_gross: 10000, weight_vgm: 10000, container_tare_weight: 2200 } },
      { type: "PL", data: { doc_number: "PL-1", weight_gross: 10000 } },
    ]);
    expect(sum.missingDocs).toEqual(expect.arrayContaining(["BL", "ED", "INS"]));
    expect(sum.auditFlags).toEqual(expect.arrayContaining(["MISSING_REQUIRED_DOC", "VGM_GROSS_CONFLATION"]));
    expect(sum.auditClass).toBe("ClassC");
    expect(docCodeOf(hblA)).toBe("HBL");
  });

  it("marks superseded docs visually with muted badge and .superseded class", () => {
    const frag = render({
      id: "old-1",
      type: "LC",
      data: { doc_number: "LC-1", superseded_by: "LC1AMD1", lot_ref: "LC1" },
    });
    const card = frag.querySelector<HTMLElement>("#old-1")!;
    expect(card.classList.contains("superseded")).toBe(true);
    expect(card.querySelector(".trade-badge.muted")?.textContent).toBe("SUPERSEDED");
  });

  it("achieves parity with Rust lot_materializer for supersedes_doc folding, LLC/CP, 46A, ED deferral, and 8 audit flags", () => {
    // 1. Pre-shipment PO+LC+LLC only: defer CustomsDeclaration (`ED`)
    const preShip = summarizeTradeLotLocal("PO10", [
      { id: "po10", type: "PO", data: { doc_number: "PO-10", po_number: "PO-10" } },
      { id: "lc10", type: "LLC", data: { doc_number: "LLC-10", reference_po: "PO-10", field_46a: "PHYTOSANITARY CERTIFICATE" } },
    ]);
    expect(preShip.missingDocs).not.toContain("ED");
    expect(preShip.missingDocs).toEqual(expect.arrayContaining(["CI", "PL", "BL"]));

    // 2. LC Field 46A dynamic codes, LLC/CP settlement, supersedes_doc folding & chronology/party/incoterms flags
    const lotSum = summarizeTradeLotLocal("PO20", [
      { id: "ci-old", type: "CI", data: { doc_number: "CI-20", currency: "EUR" } },
      { id: "ci-new", type: "CI", data: { doc_number: "CI-20R", supersedes_doc: "CI-20", incoterms: "FOB", currency: "USD" } },
      { id: "awb", type: "AWB", data: { doc_number: "AWB-20", etd: "2026-10-15", eta: "2026-10-01", sender_name: "ACME FREIGHT FORWARDER LLC" } },
      { id: "lc", type: "LC", data: { doc_number: "LC-20", docs_required: ["COA", "BEN_CERT"] } },
      { id: "pl", type: "PL", data: { doc_number: "PL-20" } },
      { id: "ed", type: "ED", data: { doc_number: "ED-20" } },
    ]);
    expect(lotSum.supersededDocs.map((d) => d.id)).toEqual(["ci-old"]);
    expect(lotSum.missingDocs).toEqual(expect.arrayContaining(["CO", "COA", "BEN_CERT"]));
    expect(lotSum.auditFlags).toEqual(expect.arrayContaining([
      "INCOTERMS_TRANSPORT_CONFLICT",
      "DATE_CHRONOLOGY_INVERSION",
      "PARTY_ROLE_CONTAMINATION",
      "MISSING_REQUIRED_DOC",
    ]));
    expect(lotSum.auditClass).toBe("ClassC");

    // 3. Alias & nested scope resolution parity
    const nested = resolveDocScope({
      id: "x1",
      type: "Commercial Invoice",
      data: { header: { po_number: "PO-NEST-9" }, logistics: { booking_number: "BK-NEST-1" } },
    });
    expect(docCodeOf({ type: "Commercial Invoice" })).toBe("CI");
    expect(nested.lotRef).toBe("PONEST9");
    expect(nested.consolRef).toBe("BKNEST1");
  });

  it("maps POA and BIZ_LIC to CustomsDeclaration slot", () => {
    const sum = summarizeTradeLotLocal("PO-POA", [
      { id: "po", type: "PO", data: { doc_number: "PO-POA" } },
      { id: "ci", type: "CI", data: { doc_number: "CI-POA" } },
      { id: "pl", type: "PL", data: { doc_number: "PL-POA" } },
      { id: "bl", type: "BL", data: { doc_number: "BL-POA" } },
      { id: "poa", type: "POA", data: { doc_number: "POA-1" } },
    ]);
    expect(sum.missingDocs).not.toContain("ED");
    const sum2 = summarizeTradeLotLocal("PO-BIZ", [
      { id: "po", type: "PO", data: { doc_number: "PO-BIZ" } },
      { id: "ci", type: "CI", data: { doc_number: "CI-BIZ" } },
      { id: "pl", type: "PL", data: { doc_number: "PL-BIZ" } },
      { id: "bl", type: "BL", data: { doc_number: "BL-BIZ" } },
      { id: "biz", type: "BIZ_LIC", data: { doc_number: "BIZ-1" } },
    ]);
    expect(sum2.missingDocs).not.toContain("ED");
  });
});
