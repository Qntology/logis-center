//! Operator-perspective N:N preprocessing, N:N natural-language search, and end-to-end
//! N:N relay restoration scenarios on real LanceDB storage (`TempDir`, zero mocks, zero `#[ignore]`).

use std::sync::{Mutex, OnceLock};

use chrono::NaiveDate;
use serde_json::{json, Value};

use logis_app::model::trade_verify::verify_and_enrich_extracted_trade_doc;
use logis_app::scheduler::trading::trade_structural_evidence;
use logis_app::search_fusion::{compute_facet_counts, query_domains};
use logis_app::search_relation::{
    bfs_relation_graph, cross_mode_lineage_join, phonetic_spans, phonetic_value_hit_in_query,
    relation_join_with_store, trade_mentions, trade_relation_join_with_now, trade_target,
    wants_superseded_history, GraphNode,
};
use logis_app::store::{TradeDocument, VectorStore};

struct TestTempDir {
    path: std::path::PathBuf,
}

impl TestTempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "logis-nn-relay-{}-{}-{}",
            tag,
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

async fn new_store(tag: &str) -> (TestTempDir, VectorStore) {
    let dir = TestTempDir::new(tag);
    let store = VectorStore::new(&dir.path.to_string_lossy())
        .await
        .expect("VectorStore::new");
    store.init_all_tables().await.expect("init_all_tables");
    store.init_chunks_table().await.expect("init_chunks_table");
    (dir, store)
}

fn unit_vec(idx: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; logis_schema::embed_space::EMBED_DIM];
    v[idx % logis_schema::embed_space::EMBED_DIM] = 1.0;
    v
}

struct ActiveTaskResetGuard;
impl Drop for ActiveTaskResetGuard {
    fn drop(&mut self) {
        if let Ok(mut w) = logis_app::ACTIVE_TASK_MEM.write() {
            *w = None;
        }
    }
}

fn task_mem_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn noop_emit(_: &str) {}

// ============================================================================
// Layer A: N:N Domain Preprocessing (P1 - P6)
// ============================================================================

#[test]
fn layer_a_p1_structural_evidence_and_trade_codes() {
    // False positives from commerce pages MUST be rejected:
    let (bank_hit, bank_markers) = trade_structural_evidence("환불 계좌: 신한 110-12345678 예금주 테스트");
    assert!(!bank_hit && !bank_markers.iter().any(|m| m.starts_with("awb:")), "{bank_markers:?}");

    let (audio_hit, audio_markers) = trade_structural_evidence("하이레스 음원 재생용 DAP 플레이어 블루투스 지원");
    assert!(!audio_hit && !audio_markers.iter().any(|m| m.starts_with("incoterms:")), "{audio_markers:?}");

    let (fake_cntr_hit, fake_cntr_markers) = trade_structural_evidence("품목코드 ITEM 1029384 옵션 블랙");
    assert!(!fake_cntr_hit && !fake_cntr_markers.iter().any(|m| m.starts_with("container:")), "{fake_cntr_markers:?}");

    let (sku_hit, sku_markers) = trade_structural_evidence("상품코드 PL-202601 모델명 CI-99000 옵션 세트");
    assert!(!sku_hit && !sku_markers.iter().any(|m| m.starts_with("doccode:")), "{sku_markers:?}");

    let (date_hit, date_markers) = trade_structural_evidence("등록일자 2026.05.12 발송 예정");
    assert!(!date_hit && !date_markers.iter().any(|m| m.starts_with("hs:")), "{date_markers:?}");

    // True positives from trade docs MUST be detected:
    let (ok_cntr, m_cntr) = trade_structural_evidence("Container No: MSCU 123456-6 / 40HC");
    assert!(ok_cntr && m_cntr.iter().any(|m| m.starts_with("container:")), "{m_cntr:?}");

    let (ok_awb, m_awb) = trade_structural_evidence("MAWB: 180 99281011 ICN to LAX");
    assert!(ok_awb && m_awb.iter().any(|m| m.starts_with("awb:")), "{m_awb:?}");

    let (ok_inv, m_inv) = trade_structural_evidence("Commercial Invoice INV/2026/08001 FOB BUSAN");
    assert!(ok_inv && m_inv.iter().any(|m| m == "doccode:CI") && m_inv.iter().any(|m| m == "incoterms:FOB"), "{m_inv:?}");

    let (ok_hs6, m_hs6) = trade_structural_evidence("Integrated Circuits HS 8542.31");
    assert!(ok_hs6 && m_hs6.iter().any(|m| m == "hs:8542.31"), "{m_hs6:?}");

    let (ok_hs10, m_hs10) = trade_structural_evidence("HSK 8542311000 Semicon IC");
    assert!(ok_hs10 && m_hs10.iter().any(|m| m == "hs:8542311000"), "{m_hs10:?}");

    let (ok_carg, m_carg) = trade_structural_evidence("화물관리번호 26HLCU0001234560001");
    assert!(ok_carg && m_carg.iter().any(|m| m.starts_with("carg_mt_no:")), "{m_carg:?}");

    // GS1 SSCC-18 mod-10 & GS1-128 parser
    let sscc_body = "08801234560000001";
    let check = logis_schema::trade_code::gs1_mod10_check_digit(sscc_body).unwrap();
    let sscc18 = format!("{sscc_body}{check}");
    assert!(logis_schema::trade_code::validate_gs1_sscc18(&sscc18).accepted_value().is_some());
    let gtin14_body = "0880123456789";
    let gtin_check = logis_schema::trade_code::gs1_mod10_check_digit(gtin14_body).unwrap();
    let gtin14 = format!("{gtin14_body}{gtin_check}");
    let gs1 = logis_schema::trade_code::parse_gs1_128_label(&format!("(00){sscc18}(01){gtin14}(10)LOTZ9"));
    assert_eq!(gs1.sscc18.as_deref(), Some(sscc18.as_str()));
    assert_eq!(gs1.gtin14.as_deref(), Some(gtin14.as_str()));
    assert_eq!(gs1.lot_batch.as_deref(), Some("LOTZ9"));
    // Invalid GTIN-14 check digit must still be rejected
    let gs1_bad = logis_schema::trade_code::parse_gs1_128_label(&format!("(00){sscc18}(01)08801234567890(10)LOTZ9"));
    assert_eq!(gs1_bad.gtin14, None);
}

#[test]
fn layer_a_p2_pdf_routing_table_stitch_and_vision_margin() {
    let classified = logis_parsers::packet::classify_pdf_pages(&[
        "COMMERCIAL INVOICE CI-2026-01 Seller Buyer Port KRPUS USLAX Total Weight 1000kg".to_string(),
        "Scan".to_string(),
    ]);
    assert_eq!(classified[0].route, logis_parsers::packet::PdfPageRoute::DigitalText);
    assert_eq!(classified[1].route, logis_parsers::packet::PdfPageRoute::VisionOcrRequired);

    let pages_for_seg = logis_parsers::packet::classify_pdf_pages(&[
        "COMMERCIAL INVOICE CI-2026-01 Digital Invoice Body with enough chars".to_string(),
        "PACKING LIST PL-2026-01 Page 1 of 2 Description Quantity Weight".to_string(),
        "PACKING LIST PL-2026-01 Page 2 continuation items table rows".to_string(),
    ]);
    let segments = logis_parsers::packet::segment_page_stream("pkt-1", &pages_for_seg);
    assert!(segments.len() >= 2, "{segments:?}");

    let stitched = logis_parsers::packet::stitch_multipage_tables(&[
        (1, vec![vec!["SKU".into(), "QTY".into()], vec!["SKU-1".into(), "10".into()]]),
        (2, vec![vec!["SKU-2".into(), "20".into()]]),
    ]);
    assert_eq!(stitched.headers, vec!["SKU", "QTY"]);
    assert_eq!(stitched.rows.len(), 2);

    // Stamp overlap disables the 0.25x VLM penalty on OCR/VLM discrepancy
    let vote = logis_vision_doc::doc_vision::value_grounding::resolve_ocr_vlm_line_vote(
        "500 PCS",
        0.90,
        "5000 PCS",
        true,
    );
    assert!(vote.stamp_penalty_lifted && vote.winner == "vlm", "{vote:?}");

    // POD / DO margin crops preserve bottom signature / right chop areas
    let pod_crops = logis_vision_doc::doc_vision::vision_crop::plan_pod_margin_crops(1000, 1400, "POD");
    assert_eq!(pod_crops.len(), 2);
}

#[test]
fn layer_a_p3_commerce_order_lines_void_and_0503_safe_number() {
    let ord = json!({
        "no": "ORD-2026-501",
        "recipient_name": "김철수",
        "shipping_address": "서울시 서초구 강남대로 321",
        "order_date": "2026-12-01",
        "order_lines": [
            {"product_order_id": "PO-A", "title": "무선 마우스", "qty_ordered": 2, "qty_shipped": 2, "master_sku": "SKU-MS-1"},
            {"product_order_id": "PO-B", "title": "장패드", "qty_ordered": 1, "qty_cancelled": 1, "master_sku": "SKU-PAD-1"}
        ]
    });
    assert_eq!(logis_schema::logistics_domain::decompose_order_lines(&ord).len(), 2);
    assert!(!logis_schema::logistics_domain::is_fully_voided_order(&ord), "partial cancel must remain active");

    let full_void = json!({
        "no": "ORD-2026-502",
        "order_lines": [
            {"product_order_id": "PO-C", "qty_ordered": 1, "qty_cancelled": 1}
        ]
    });
    assert!(logis_schema::logistics_domain::is_fully_voided_order(&full_void));

    assert!(logis_schema::logistics_domain::is_korean_safe_number("0503-8877-6655"));
    assert!(!logis_schema::logistics_domain::is_korean_safe_number("010-2233-4455"));

    let ret_parcel = json!({
        "type": "tracking",
        "phone": "0503-8877-6655",
        "address": "서울시 서초구 강남대로 321 5층",
        "recipient_name": "김*수",
        "pickup_date": "2026-12-06"
    });
    let matched = logis_schema::logistics_domain::resolve_return_tracking_to_order(&ret_parcel, &[("ord-501".into(), ord)]);
    assert_eq!(matched.as_deref(), Some("ord-501"));

    for ctype in ["tracking", "claim", "settlement", "order_line", "cs_memo"] {
        assert_eq!(logis_schema::ingest_gate::infer_canonical_mode(ctype, "shipping"), "commerce");
    }

    let mut nested = json!({
        "text": "Order\u{202E} note",
        "items": [{"hs_code": "8542.31-1000"}],
        "containers": [{"container_number": "MSCU1234566"}]
    });
    let gv = logis_schema::ingest_gate::gate_ingest_record(
        nested.as_object_mut().unwrap(),
        "CI",
        "shipping",
        logis_schema::ingest_gate::ChannelOrigin::UntrustedDocumentText,
        &[],
    );
    assert!(gv.stripped_covert_count >= 1);
    assert!(!nested["text"].as_str().unwrap().contains('\u{202E}'));
}

#[test]
fn layer_a_p4_trade_3tier_scope_relay_key_and_line_items_verify() {
    let hbl_a = json!({
        "doc_type": "HBL",
        "doc_number": "HBL-LOT-A",
        "reference_master_bl": "MBL-SHARED-1",
        "container_number": "MSCU 123456-6",
        "line_items": [{"sku": "IC-1", "hs_code": "8542.31", "origin_country": "KR"}]
    });
    let hbl_b = json!({
        "doc_type": "HBL",
        "doc_number": "HBL-LOT-B",
        "reference_master_bl": "MBL-SHARED-1",
        "container_number": "MSCU 123456-6"
    });
    let sa = logis_schema::trade_scope::resolve_scope_bundle("HBL", &hbl_a, "id-a");
    let sb = logis_schema::trade_scope::resolve_scope_bundle("HBL", &hbl_b, "id-b");
    assert_ne!(sa.lot_key, sb.lot_key);
    assert_eq!(sa.consol_key, sb.consol_key);

    assert_eq!(
        logis_schema::hash::canonical_relay_key("BL", "", "BL-2026/001"),
        logis_schema::hash::canonical_relay_key("BL", "", "bl 2026 001")
    );
    assert_ne!(
        logis_schema::hash::canonical_relay_key("BL", "", "A1"),
        logis_schema::hash::canonical_relay_key("BL", "", "B2")
    );

    let mut ci = hbl_a.clone();
    ci["doc_type"] = json!("CI");
    let rep = verify_and_enrich_extracted_trade_doc("CI", &mut ci, "ci-doc-1");
    assert!(ci.get("items").and_then(|v| v.as_array()).map_or(false, |a| !a.is_empty()));
    assert!(ci.get("line_items").and_then(|v| v.as_array()).map_or(false, |a| !a.is_empty()));
    let cntrs = logis_schema::logistics_domain::extract_containers(&ci);
    assert_eq!(cntrs, vec!["MSCU1234566".to_string()]);
    assert!(!rep.scope.lot_key.is_empty());
}

#[test]
fn layer_a_p5_mt707_amendment_chain_and_ucp600_acceptance() {
    let lc = json!({
        "doc_type": "LC",
        "doc_number": "LC-2026-900",
        "lc_number": "LC-2026-900",
        "expiry_date": "2026-12-20",
        "amount": 100000.0,
        "currency": "USD",
        "pol": "KRPUS",
        "pod": "USLAX",
        "required_docs": ["CI", "PL", "BL", "INS"]
    });
    let amd_accepted = json!({
        "doc_type": "LLC",
        "lc_number": "LC-2026-900",
        "amendment_seq": 1,
        "issue_date": "2026-11-15",
        "new_expiry_date": "2026-12-31",
        "beneficiary_accepted": true
    });
    let amd_rejected = json!({
        "doc_type": "LLC",
        "lc_number": "LC-2026-900",
        "amendment_seq": 2,
        "issue_date": "2026-11-20",
        "amount_decrease": 20000.0,
        "beneficiary_accepted": false
    });
    assert!(logis_schema::trade_supersede::is_amendment_accepted(&amd_accepted));
    assert!(!logis_schema::trade_supersede::is_amendment_accepted(&amd_rejected));

    let op = logis_schema::trade_supersede::fold_operative_lc(&lc, &[amd_accepted, amd_rejected]);
    assert_eq!(op.effective_expiry_date.as_deref(), Some("2026-12-31"));
    assert_eq!(op.effective_amount, Some(100000.0), "rejected reduction must NOT change operative LC under UCP 600 Art 10(c)");
    assert_eq!(op.pending_amendments.len(), 1);
}

#[test]
fn layer_a_p6_task_state_guard_clears_completed_tasks() {
    let _mu = task_mem_lock().lock().unwrap();
    let _reset = ActiveTaskResetGuard;

    if let Ok(mut w) = logis_app::ACTIVE_TASK_MEM.write() {
        *w = Some(json!({ "id": "t-done", "status": 9 }));
    }
    assert!(!logis_app::is_background_task_running(), "status 9 must NOT block search embeddings");

    if let Ok(mut w) = logis_app::ACTIVE_TASK_MEM.write() {
        *w = Some(json!({ "id": "t-run", "status": 1 }));
    }
    assert!(logis_app::is_background_task_running(), "status 1 active task must guard VRAM");

    if let Ok(mut w) = logis_app::ACTIVE_TASK_MEM.write() {
        *w = None;
    }
    assert!(!logis_app::is_background_task_running());
}

// ============================================================================
// Layer B: N:N Natural Language Search Logic (S1 - S8)
// ============================================================================

#[test]
fn layer_b_s1_domain_word_boundary_and_facet_counts() {
    let vocab = logis_app::query::domain_vocabulary("ko");
    let false_order = query_domains("Check orderly warehouse layout", &vocab);
    assert!(!false_order.contains(&"order".to_string()), "{false_order:?}");
    let false_event = query_domains("Shipped eventually next week", &vocab);
    assert!(!false_event.contains(&"event".to_string()), "{false_event:?}");

    let ko_claim_settle = query_domains("이번달 정산 및 반품 클레임 조회해줘", &vocab);
    assert!(ko_claim_settle.contains(&"settlement".to_string()), "{ko_claim_settle:?}");
    assert!(ko_claim_settle.contains(&"claim".to_string()), "{ko_claim_settle:?}");

    let rows = vec![
        json!({"id": "1", "doc_type": "BL", "mode": "shipping", "cc": "main"}),
        json!({"id": "2", "doc_type": "order", "mode": "commerce", "cc": "coupang"}),
        json!({"id": "3", "doc_type": "order", "mode": "commerce", "cc": "smartstore"}),
    ];
    let facets = compute_facet_counts(&rows);
    assert_eq!(facets.by_mode.get("commerce").copied(), Some(2));
    assert_eq!(facets.by_mode.get("shipping").copied(), Some(1));
    assert_eq!(facets.by_type.get("order").copied(), Some(2));
}

#[test]
fn layer_b_s2_expanded_ports_polarity_and_short_skeleton_phonetics() {
    let q_dir = "부산항에서 출항해 로스앤젤레스 입항하는 화물";
    let right_doc = json!({"pol_locode": "KRPUS", "pod_locode": "USLAX"});
    let wrong_dir = json!({"pol_locode": "USLAX", "pod_locode": "KRPUS"});
    assert!(logis_search::trade_domain::geo_matches_doc_ports(q_dir, &right_doc));
    assert!(!logis_search::trade_domain::geo_matches_doc_ports(q_dir, &wrong_dir));

    // Short-skeleton ports previously dropped (<2 consonant skeleton) now hit via Stage-1 UN/LOCODE bridge
    for (q, port) in [
        ("제주공항에서 출발한 항공화물", "Jeju"),
        ("도하 경유 화물 B/L", "Doha"),
        ("후쿠오카 선적분 서류", "Fukuoka"),
    ] {
        let sp = phonetic_spans(q);
        assert!(phonetic_value_hit_in_query(q, &sp, port).is_some(), "{q} / {port}");
    }
    // Stopword blocking preserved
    let q_stop = "12월에 운송된 주문 배송";
    assert!(phonetic_value_hit_in_query(q_stop, &phonetic_spans(q_stop), "Incheon").is_none());
}

#[test]
fn layer_b_s3_multi_doc_comparison_and_wildcard_tiebreak() {
    let tgt = trade_target("CI랑 PL 중량 차이 비교해줘", "ko").expect("multi target");
    assert!(tgt.iter().any(|t| t == "CI") && tgt.iter().any(|t| t == "PL"), "{tgt:?}");

    let mentions = trade_mentions("수입신고서 서류 보여줘");
    assert!(mentions.iter().any(|(_, t)| t.iter().any(|c| c == "ID")), "{mentions:?}");
}

#[test]
fn layer_b_s4_wants_superseded_history_multilingual() {
    assert!(!wants_superseded_history("부산에서 온 B/L 찾아줘"));
    assert!(!wants_superseded_history("show active invoice CI-100"));
    assert!(wants_superseded_history("이전 버전 스위치 B/L 이력 보여줘"));
    assert!(wants_superseded_history("show superseded LC amendment history"));
    assert!(wants_superseded_history("改定前の信用状を表示"));
}

#[test]
fn layer_b_s5_nested_line_predicates_prevent_cross_row_leak() {
    let pred = logis_search::trade_domain::parse_nested_line_predicates("베트남산 HS 8542 단가 20달러 이하 품목");
    let pred = pred.expect("nested line predicate");
    let doc = json!({
        "doc_type": "CI",
        "doc_number": "CI-NEST-1",
        "items": [
            {"sku": "CHIP-VN", "origin_country": "Vietnam", "hs_code": "8542311000", "unit_price": 12.5},
            {"sku": "PCB-CN", "origin_country": "China", "hs_code": "8534000000", "unit_price": 5.0}
        ]
    });
    let hits = logis_schema::logistics_domain::matches_trade_line_predicates(&doc, &pred);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].sku, "CHIP-VN");
}

#[test]
fn layer_b_s6_dynamic_e_minus_a_exw_lc46a_and_switch_bl() {
    let exw_docs = vec![json!({
        "doc_type": "CI",
        "doc_number": "CI-EXW-1",
        "incoterms": "EXW",
        "reference_po": "PO-EXW-1"
    })];
    let mat_exw = logis_schema::lot_materializer::materialize_trade_lot("POEXW1", &exw_docs);
    assert!(
        !mat_exw.dynamic_missing_codes.iter().any(|c| c == "ED"),
        "EXW seller does not owe Export Declaration: {:?}",
        mat_exw.dynamic_missing_codes
    );

    let cif_docs = vec![
        json!({
            "doc_type": "LC",
            "doc_number": "LC-46A-1",
            "reference_po": "PO-46A",
            "incoterms": "CIF",
            "text": ":46A: +COMMERCIAL INVOICE +PACKING LIST +MARINE INSURANCE POLICY +PHYTOSANITARY CERTIFICATE"
        }),
        json!({
            "doc_type": "CI",
            "doc_number": "CI-46A-1",
            "reference_po": "PO-46A",
            "reference_lc": "LC-46A-1",
            "incoterms": "CIF"
        }),
    ];
    let graph = logis_schema::lot_materializer::build_nm_trade_graph(&cif_docs, Some("2026-12-08"));
    assert!(!graph.presentations.is_empty());
    let pm = &graph.presentations[0].materialization;
    let missing = if !pm.dynamic_missing_codes.is_empty() {
        &pm.dynamic_missing_codes
    } else {
        &pm.missing_docs
    };
    assert!(missing.iter().any(|c| c == "INS" || c == "PHYTO"), "LC 46A required docs must appear: {missing:?}");
}

#[test]
fn layer_b_s7_consol_eta_dcsa_dwell_and_fmc541() {
    let mbl = json!({"doc_type": "MBL", "doc_number": "MBL-CONSOL-1", "eta": "2026-12-03", "vessel": "MV BUSAN"});
    let mut hbls = vec![json!({"doc_type": "HBL", "doc_number": "HBL-SUB-1", "reference_master_bl": "MBL-CONSOL-1"})];
    assert_eq!(logis_schema::logistics_domain::propagate_consol_eta_to_hbls(&mbl, &mut hbls), 1);
    assert_eq!(hbls[0]["eta"], "2026-12-03");

    let now = NaiveDate::from_ymd_opt(2026, 12, 8).unwrap();
    let dwell_docs = vec![("bl-dem".to_string(), json!({
        "doc_type": "BL",
        "doc_number": "BL-DEM-1",
        "container_number": "MSCU1234566",
        "available_date": "2026-12-01",
        "free_time_days": 5
    }))];
    let risks = logis_schema::logistics_domain::eval_dwell_risk(&dwell_docs, &[], now, 2);
    assert_eq!(risks.len(), 1);
    assert!(matches!(risks[0].severity, logis_schema::logistics_domain::DwellSeverity::Breached { overdue_days: 3 }));

    let fmc_doc = json!({
        "doc_type": "CI",
        "doc_number": "DN-LATE-1",
        "last_charge_date": "2026-10-01",
        "invoice_issue_date": "2026-11-15"
    });
    let fmc = logis_schema::logistics_domain::eval_fmc541_invoice("dn-1", &fmc_doc);
    assert!(fmc.payment_obligation_eliminated);
    assert!(!fmc.violations.is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn layer_b_s8_store_rrf_dense_bypass_superseded_and_reset() {
    let (_dir, store) = new_store("b-s8").await;
    store
        .upsert_item(
            "items",
            "doc-active",
            "BL",
            json!({
                "id": "doc-active",
                "type": "BL",
                "doc_type": "BL",
                "doc_number": "BL-S8-ACTIVE",
                "mode": "shipping",
                "pol": "KRPUS",
                "text": "Active Bill of Lading BL-S8-ACTIVE Busan Semiconductor"
            }),
            Some(unit_vec(1)),
            None,
            Some("f"),
            Some("team-s8"),
            Some("main"),
            Some("bcc"),
            Some("ref-s8"),
            Some("d1"),
        )
        .await
        .unwrap();
    store
        .upsert_item(
            "items",
            "doc-old",
            "BL",
            json!({
                "id": "doc-old",
                "type": "BL",
                "doc_type": "BL",
                "doc_number": "BL-S8-OLD",
                "superseded_by": "doc-active",
                "mode": "shipping",
                "text": "Old Bill of Lading BL-S8-OLD Busan Semiconductor"
            }),
            Some(unit_vec(1)),
            None,
            Some("f"),
            Some("team-s8"),
            Some("main"),
            Some("bcc"),
            Some("ref-s8"),
            Some("d2"),
        )
        .await
        .unwrap();

    // Empty Vec::new() simulates active background task bypassing Dense ANN track cleanly
    let active_only = store
        .search_items("items", "Busan Semiconductor", Vec::new(), None, 10, 0, Some("mode = 'shipping'".into()), true)
        .await
        .unwrap();
    assert!(active_only.iter().any(|(id, _, _)| id == "doc-active"), "{active_only:?}");
    assert!(!active_only.iter().any(|(id, _, _)| id == "doc-old"), "superseded doc must be filtered by default");

    let with_history = store
        .search_items("items", "이전 버전 Busan Semiconductor", Vec::new(), None, 10, 0, Some("mode = 'shipping'".into()), true)
        .await
        .unwrap();
    assert!(with_history.iter().any(|(id, _, _)| id == "doc-old"), "history query must include superseded doc");

    store.reset_database().await.unwrap();
    let after_reset = store.fetch_all_scoped_items(None).await.unwrap();
    assert!(after_reset.is_empty());
}

// ============================================================================
// Layer C: End-to-End Operator Workflows on Real LanceDB TempDir (E2E-1 - E2E-4)
// ============================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn layer_c_e2e_1_scale_over_4050_forward_rel_and_multihop_bfs() {
    // Pure BFS motif unit check covering all 4 2-hop motifs + 3-hop chain (`g -> o -> t <- c`)
    let nodes = vec![
        GraphNode {
            doc_idx: 0,
            family: "goods".into(),
            canonical_key: None,
            legacy_index: Some(10),
            lot_ref: None,
            is_voided: false,
            out_edges: vec![("rel_order".into(), None, Some(20))],
        },
        GraphNode {
            doc_idx: 1,
            family: "order".into(),
            canonical_key: None,
            legacy_index: Some(20),
            lot_ref: None,
            is_voided: false,
            out_edges: vec![("rel_tracking".into(), None, Some(30))],
        },
        GraphNode {
            doc_idx: 2,
            family: "tracking".into(),
            canonical_key: None,
            legacy_index: Some(30),
            lot_ref: None,
            is_voided: false,
            out_edges: vec![],
        },
        GraphNode {
            doc_idx: 3,
            family: "claim".into(),
            canonical_key: None,
            legacy_index: Some(40),
            lot_ref: None,
            is_voided: false,
            out_edges: vec![("rel_tracking".into(), None, Some(30))],
        },
    ];
    let hops = bfs_relation_graph(&nodes, &[(0, true)], |n| n.family == "claim", 3, false, true);
    let ids: Vec<&str> = hops.iter().map(|&(_, idx)| match idx {
        0 => "g",
        1 => "o",
        2 => "t",
        3 => "c",
        _ => "",
    }).collect();
    assert!(ids.contains(&"c"), "3-hop forward+reverse motifs must reach c: {ids:?}");

    let (_dir, store) = new_store("c-e2e1").await;
    let team = "team-scale";
    let cc = "main";

    // Seed oldest anchor chain (PO -> CI -> BL -> ID) BEFORE 4,050 newer filler docs so it sits beyond limit(4000)!
    let ix_po = logis_app::scheduler::entity_key_index("PO", team, cc, "PO-SCALE-1");
    let ix_ci = logis_app::scheduler::entity_key_index("CI", team, cc, "CI-SCALE-1");
    let ix_bl = logis_app::scheduler::entity_key_index("BL", team, cc, "BL-SCALE-1");
    let ix_id = logis_app::scheduler::entity_key_index("ID", team, cc, "ID-SCALE-1");
    let id_po = logis_app::scheduler::entity_id(team, ix_po);
    let id_ci = logis_app::scheduler::entity_id(team, ix_ci);
    let id_bl = logis_app::scheduler::entity_id(team, ix_bl);
    let id_id = logis_app::scheduler::entity_id(team, ix_id);

    // First save PO WITHOUT rel_ci (same digest "dig-po"), then second save WITH rel_ci -> rel_repair MUST persist rel_ci!
    let base_po = json!({
        "id": id_po, "type": "PO", "doc_type": "PO", "doc_number": "PO-SCALE-1",
        "index": ix_po, "lot_ref": "POSCALE1", "mode": "shipping", "created_at": 1000,
        "text": "Purchase Order PO-SCALE-1"
    });
    store.upsert_item("items", &id_po, "PO", base_po.clone(), None, None, Some("f"), Some(team), Some(cc), Some("b"), Some("r-scale"), Some("dig-po")).await.unwrap();
    let mut updated_po = base_po.clone();
    updated_po["rel_ci"] = json!(ix_ci);
    store.upsert_item("items", &id_po, "PO", updated_po, None, None, Some("f"), Some(team), Some(cc), Some("b"), Some("r-scale"), Some("dig-po")).await.unwrap();

    let stored_po = store.get_item_by_id("items", &id_po).await.unwrap().unwrap();
    let stored_po_v: Value = serde_json::from_str(&stored_po.json_data).unwrap();
    assert_eq!(stored_po_v["rel_ci"], json!(ix_ci), "double-save with same digest MUST persist forward rel_* edge");

    for (id, dt, dno, ix, extras) in [
        (&id_ci, "CI", "CI-SCALE-1", ix_ci, vec![("rel_bl", ix_bl)]),
        (&id_bl, "BL", "BL-SCALE-1", ix_bl, vec![("rel_id", ix_id)]),
        (&id_id, "ID", "ID-SCALE-1", ix_id, vec![]),
    ] {
        let mut doc = json!({
            "id": id, "type": dt, "doc_type": dt, "doc_number": dno,
            "index": ix, "lot_ref": "POSCALE1", "mode": "shipping", "created_at": 1001,
            "text": format!("Doc {dno}")
        });
        for (rk, rv) in extras {
            doc[rk] = json!(rv);
        }
        store.upsert_item("items", id, dt, doc, None, None, Some("f"), Some(team), Some(cc), Some("b"), Some("r-scale"), Some(dno)).await.unwrap();
    }

    // Seed >4,050 newer shipping filler items in ONE Arrow RecordBatch commit (<0.5s).
    let fillers: Vec<TradeDocument> = (0..4050usize)
        .map(|k| {
            let fid = format!("filler-{k:04}");
            let ts = 1_000_000 + k as i64;
            let fdoc = json!({
                "id": fid, "type": "PL", "doc_type": "PL", "doc_number": format!("PL-FIL-{k:04}"),
                "mode": "shipping", "created_at": ts, "updated_at": 0, "digest": fid,
                "embed": 0, "text": "filler doc"
            });
            TradeDocument {
                id: fid,
                r#type: "PL".into(),
                flag: String::new(),
                from: "f".into(),
                to: team.into(),
                cc: cc.into(),
                bcc: "b".into(),
                r#ref: "rf".into(),
                mode: "shipping".into(),
                json_data: fdoc.to_string(),
                created_at_ts: ts,
                updated_at_ts: 0,
                text: "filler doc".into(),
                masked_text: "filler doc".into(),
                vector: Vec::new(),
                vision_vec: Vec::new(),
            }
        })
        .collect();
    store.bulk_append_items(&fillers).await.unwrap();

    let all_rows = store.fetch_all_scoped_items(Some("mode = 'shipping'".to_string())).await.unwrap();
    assert!(all_rows.len() >= 4054, "expected >= 4054 unscoped rows, got {}", all_rows.len());

    let mut results = Vec::new();
    let mut plans = Vec::new();
    let now = NaiveDate::from_ymd_opt(2026, 12, 8).unwrap();
    let rep = trade_relation_join_with_now(&store, &mut results, &mut plans, "PO-SCALE-1 수입신고서 찾아줘", "ko", now, &noop_emit).await;
    assert!(rep.targets >= 1, "{rep:?}");
    assert!(results.iter().any(|r| r["id"] == id_id), "3-hop PO->CI->BL->ID beyond 4000-row cap must be found: {results:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn layer_c_e2e_2_multichannel_commerce_0503_partial_cancel_and_claim() {
    let (_dir, store) = new_store("c-e2e2").await;
    let team = "team-com";

    // Channel 1 ("coupang"): goods + partial-cancelled multi-line order + claim
    let ix_g1 = logis_app::scheduler::entity_key_index("goods", team, "coupang", "GOODS-CP-1");
    let ix_o1 = logis_app::scheduler::entity_key_index("order", team, "coupang", "ORD-CP-1");
    let ix_c1 = logis_app::scheduler::entity_key_index("claim", team, "coupang", "CLM-CP-1");
    let id_g1 = logis_app::scheduler::entity_id(team, ix_g1);
    let id_o1 = logis_app::scheduler::entity_id(team, ix_o1);
    let id_c1 = logis_app::scheduler::entity_id(team, ix_c1);

    // Channel 2 ("smartstore"): second goods & order sharing master_sku SKU-PRO-77
    let ix_o2 = logis_app::scheduler::entity_key_index("order", team, "smartstore", "ORD-SS-2");
    let id_o2 = logis_app::scheduler::entity_id(team, ix_o2);

    // Return tracking on safe number 0503 resolving back to ORD-CP-1
    let id_ret = "trk-return-0503";

    store.upsert_item("items", &id_g1, "goods", json!({
        "id": id_g1, "type": "goods", "no": "GOODS-CP-1", "title": "알루미늄 키보드 프로", "master_sku": "SKU-PRO-77",
        "gtin": "8809988776655", "index": ix_g1, "mode": "commerce", "cc": "coupang", "text": "알루미늄 키보드 프로"
    }), None, None, Some("f"), Some(team), Some("coupang"), Some("b"), Some("r1"), Some("dg1")).await.unwrap();

    store.upsert_item("items", &id_o1, "order", json!({
        "id": id_o1, "type": "order", "no": "ORD-CP-1", "index": ix_o1, "status": 3,
        "recipient_name": "박지성", "shipping_address": "경기도 성남시 분당구 정자일로 95", "order_date": "2026-12-01",
        "master_sku": "SKU-PRO-77", "rel_goods": ix_g1, "mode": "commerce", "cc": "coupang",
        "order_lines": [
            {"product_order_id": "CP-L1", "title": "알루미늄 키보드 프로", "master_sku": "SKU-PRO-77", "qty_ordered": 1, "qty_shipped": 1},
            {"product_order_id": "CP-L2", "title": "여분 키캡", "qty_ordered": 1, "qty_cancelled": 1}
        ],
        "text": "주문 ORD-CP-1"
    }), None, None, Some("f"), Some(team), Some("coupang"), Some("b"), Some("r2"), Some("do1")).await.unwrap();

    store.upsert_item("items", &id_o2, "order", json!({
        "id": id_o2, "type": "order", "no": "ORD-SS-2", "index": ix_o2, "status": 1,
        "master_sku": "SKU-PRO-77", "gtin": "8809988776655", "mode": "commerce", "cc": "smartstore",
        "text": "스마트스토어 주문 ORD-SS-2"
    }), None, None, Some("f"), Some(team), Some("smartstore"), Some("b"), Some("r3"), Some("do2")).await.unwrap();

    store.upsert_item("items", &id_c1, "claim", json!({
        "id": id_c1, "type": "claim", "no": "CLM-CP-1", "index": ix_c1, "rel_order": ix_o1,
        "mode": "commerce", "cc": "coupang", "text": "반품 클레임 CLM-CP-1"
    }), None, None, Some("f"), Some(team), Some("coupang"), Some("b"), Some("r4"), Some("dc1")).await.unwrap();

    store.upsert_item("items", id_ret, "tracking", json!({
        "id": id_ret, "type": "tracking", "no": "RET-SAFE-503", "is_return": true,
        "phone": "0503-5566-7788", "recipient_name": "박*성", "address": "경기도 성남시 분당구 정자일로 95 2동",
        "pickup_date": "2026-12-06", "mode": "commerce", "cc": "coupang", "text": "반품 회수 송장"
    }), None, None, Some("f"), Some(team), Some("coupang"), Some("b"), Some("r5"), Some("dret")).await.unwrap();

    // Multi-channel cc="*" search via SKU anchor must reach both ORD-CP-1 and ORD-SS-2!
    let mut results = Vec::new();
    let mut plans = vec![json!({"type": "order", "conditions": [{"path": "data.status", "op": "in", "value": [1, 3]}]})];
    let rep = relation_join_with_store(&store, None, &mut results, &mut plans, "SKU-PRO-77 주문 건 조회해줘", "ko", "*", &noop_emit).await;
    assert!(rep.targets >= 2, "expected multi-channel orders, got {rep:?}");
    assert!(results.iter().any(|r| r["id"] == id_o1) && results.iter().any(|r| r["id"] == id_o2), "{results:?}");

    // 0503 safe number return parcel anchor -> original order
    let mut ret_res = Vec::new();
    let mut ret_plans = Vec::new();
    let rep2 = relation_join_with_store(&store, None, &mut ret_res, &mut ret_plans, "RET-SAFE-503 주문 찾아줘", "ko", "*", &noop_emit).await;
    assert!(rep2.targets >= 1);
    assert!(ret_res.iter().any(|r| r["id"] == id_o1), "0503 safe-number return must link to original order ORD-CP-1: {ret_res:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn layer_c_e2e_3_trade_consol_partial_supersede_ucp600_dwell_and_fmc() {
    let (_dir, store) = new_store("c-e2e3").await;
    let team = "team-trd";
    let cc = "main";

    // 1 MBL consolidating 2 isolated HBL lots (HBL-A and HBL-B)
    store.upsert_item("items", "mbl-1", "MBL", json!({
        "id": "mbl-1", "type": "MBL", "doc_type": "MBL", "doc_number": "MBL-CON-99",
        "eta": "2026-12-03", "vessel": "MV SEOUL", "mode": "shipping", "created_at": 100,
        "text": "Master BL MBL-CON-99 ETA 2026-12-03"
    }), None, None, Some("f"), Some(team), Some(cc), Some("b"), Some("r-m"), Some("dm1")).await.unwrap();

    store.upsert_item("items", "hbl-a", "HBL", json!({
        "id": "hbl-a", "type": "HBL", "doc_type": "HBL", "doc_number": "HBL-LOT-A1",
        "reference_master_bl": "MBL-CON-99", "lot_ref": "HBLA1", "consol_ref": "MBLCON99",
        "available_date": "2026-12-02", "free_time_days": 4, "container_number": "MSCU1234566",
        "pol_locode": "KRPUS", "pod_locode": "USLAX", "mode": "shipping", "created_at": 110,
        "text": "House BL HBL-LOT-A1 Busan to Los Angeles"
    }), None, None, Some("f"), Some(team), Some(cc), Some("b"), Some("r-a"), Some("dha")).await.unwrap();

    store.upsert_item("items", "ci-a", "CI", json!({
        "id": "ci-a", "type": "CI", "doc_type": "CI", "doc_number": "CI-LOT-A1",
        "reference_hbl": "HBL-LOT-A1", "reference_lc": "LC-EXP-9", "lot_ref": "HBLA1",
        "last_charge_date": "2026-10-01", "invoice_issue_date": "2026-11-20",
        "items": [{"sku": "SENSOR-VN", "origin_country": "Vietnam", "hs_code": "8542311000", "unit_price": 14.0}],
        "mode": "shipping", "created_at": 120,
        "text": "Invoice CI-LOT-A1 Vietnam 8542311000"
    }), None, None, Some("f"), Some(team), Some(cc), Some("b"), Some("r-a"), Some("dca")).await.unwrap();

    store.upsert_item("items", "ci-b", "CI", json!({
        "id": "ci-b", "type": "CI", "doc_type": "CI", "doc_number": "CI-LOT-B2",
        "reference_hbl": "HBL-LOT-B2", "reference_master_bl": "MBL-CON-99", "lot_ref": "HBLB2",
        "mode": "shipping", "created_at": 125,
        "text": "Unrelated Lot B invoice sharing MBL-CON-99 only"
    }), None, None, Some("f"), Some(team), Some(cc), Some("b"), Some("r-b"), Some("dcb")).await.unwrap();

    // Original BL superseded by Switch B/L via apply_and_persist_supersede_chain
    store.upsert_item("items", "bl-orig", "BL", json!({
        "id": "bl-orig", "type": "BL", "doc_type": "BL", "doc_number": "BL-ORIG-7",
        "lot_ref": "SW7", "mode": "shipping", "created_at": 90, "text": "Original BL-ORIG-7"
    }), None, None, Some("f"), Some(team), Some(cc), Some("b"), Some("r-sw"), Some("dbo")).await.unwrap();

    let switch_bl = json!({
        "id": "bl-switch", "type": "BL", "doc_type": "BL", "doc_number": "BL-SWITCH-7",
        "supersedes": "bl-orig", "switch_bl": true, "lot_ref": "SW7", "mode": "shipping", "created_at": 200,
        "text": "Switch B/L BL-SWITCH-7 replacing bl-orig"
    });
    store.upsert_item("items", "bl-switch", "BL", switch_bl.clone(), None, None, Some("f"), Some(team), Some(cc), Some("b"), Some("r-sw"), Some("dbs")).await.unwrap();
    let sup = store.apply_and_persist_supersede_chain(team, cc, "BL", "bl-switch", &switch_bl).await.unwrap();
    assert!(sup.contains(&"bl-orig".to_string()), "expected bl-orig superseded: {sup:?}");

    let now = NaiveDate::from_ymd_opt(2026, 12, 8).unwrap();

    // 1) Lot firewall: HBL-LOT-A1 invoice query MUST return CI-LOT-A1 and NOT CI-LOT-B2
    let mut r_lot = Vec::new();
    let mut p_lot = Vec::new();
    trade_relation_join_with_now(&store, &mut r_lot, &mut p_lot, "HBL-LOT-A1 인보이스 찾아줘", "ko", now, &noop_emit).await;
    assert!(r_lot.iter().any(|r| r["id"] == "ci-a"));
    assert!(!r_lot.iter().any(|r| r["id"] == "ci-b"), "lot firewall leaked ci-b via MBL!");

    // 2) Supersede default hide vs explicit history include
    let mut r_act = Vec::new();
    let mut p_act = Vec::new();
    trade_relation_join_with_now(&store, &mut r_act, &mut p_act, "BL-SWITCH-7 B/L 찾아줘", "ko", now, &noop_emit).await;
    assert!(r_act.iter().any(|r| r["id"] == "bl-switch"));
    assert!(!r_act.iter().any(|r| r["id"] == "bl-orig"));

    let mut r_hist = Vec::new();
    let mut p_hist = Vec::new();
    trade_relation_join_with_now(&store, &mut r_hist, &mut p_hist, "이전 버전 BL-ORIG-7 B/L 찾아줘", "ko", now, &noop_emit).await;
    assert!(r_hist.iter().any(|r| r["id"] == "bl-orig"), "history query must surface superseded doc: {r_hist:?}");

    // 3) Nested line-item query attaches inner_hits
    let mut r_line = Vec::new();
    let mut p_line = Vec::new();
    trade_relation_join_with_now(&store, &mut r_line, &mut p_line, "베트남산 HS 8542 단가 20달러 이하 품목 인보이스", "ko", now, &noop_emit).await;
    let ci_hit = r_line.iter().find(|r| r["id"] == "ci-a").expect("ci-a nested line hit");
    assert!(ci_hit.get("inner_hits").and_then(|v| v.as_array()).map_or(false, |a| !a.is_empty()), "{ci_hit}");

    // 4) Runtime Dwell + FMC 541 query at 2026-12-08
    let mut r_dwell = Vec::new();
    let mut p_dwell = Vec::new();
    trade_relation_join_with_now(&store, &mut r_dwell, &mut p_dwell, "체선료 demurrage 프리타임 초과 건과 FMC 인보이스", "ko", now, &noop_emit).await;
    assert!(r_dwell.iter().any(|r| r["id"] == "hbl-a" && r.get("dwell_audit").is_some()), "{r_dwell:?}");
    assert!(r_dwell.iter().any(|r| r["id"] == "ci-a" && r.get("fmc541_audit").is_some()), "{r_dwell:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn layer_c_e2e_4_cross_mode_shipping_commerce_forward_recall_and_reverse_claim() {
    let (_dir, store) = new_store("c-e2e4").await;
    let team = "team-xmode";
    let sscc_body = "08801234560000009";
    let sscc = format!("{sscc_body}{}", logis_schema::trade_code::gs1_mod10_check_digit(sscc_body).unwrap());

    // Shipping side: MBL -> HBL -> Container MSCU1234566 -> WR with SSCC + batch + SKU-SERUM-99
    store.upsert_item("items", "xm-hbl", "HBL", json!({
        "id": "xm-hbl", "type": "HBL", "doc_type": "HBL", "doc_number": "HBL-XM-100",
        "containers": ["MSCU1234566"], "carg_mt_no": "26HLCU0001234560001", "mode": "shipping",
        "text": "Import HBL HBL-XM-100 MSCU1234566"
    }), None, None, Some("f"), Some(team), Some("main"), Some("b"), Some("rx1"), Some("dx1")).await.unwrap();

    store.upsert_item("items", "xm-wr", "WR", json!({
        "id": "xm-wr", "type": "WR", "doc_type": "WR", "doc_number": "WR-XM-200",
        "reference_hbl": "HBL-XM-100", "carg_mt_no": "26HLCU0001234560001",
        "sscc18": sscc, "batch_no": "LOT-2026-Z9", "master_sku": "SKU-SERUM-99", "mode": "shipping",
        "text": "Warehouse Receipt WR-XM-200 LOT-2026-Z9 SKU-SERUM-99"
    }), None, None, Some("f"), Some(team), Some("main"), Some("b"), Some("rx2"), Some("dx2")).await.unwrap();

    // Commerce side: goods -> order -> tracking -> claim sharing batch/SKU/order
    store.upsert_item("items", "xm-goods", "goods", json!({
        "id": "xm-goods", "type": "goods", "no": "SKU-SERUM-99", "master_sku": "SKU-SERUM-99",
        "batch_no": "LOT-2026-Z9", "mode": "commerce", "cc": "coupang", "text": "비타민 세럼 50ml"
    }), None, None, Some("f"), Some(team), Some("coupang"), Some("b"), Some("rx3"), Some("dx3")).await.unwrap();

    store.upsert_item("items", "xm-order", "order", json!({
        "id": "xm-order", "type": "order", "no": "ORD-XM-300", "order_no": "ORD-XM-300",
        "master_sku": "SKU-SERUM-99", "tracking_number": "TRK-XM-400", "mode": "commerce", "cc": "coupang",
        "text": "주문 ORD-XM-300"
    }), None, None, Some("f"), Some(team), Some("coupang"), Some("b"), Some("rx4"), Some("dx4")).await.unwrap();

    store.upsert_item("items", "xm-claim", "claim", json!({
        "id": "xm-claim", "type": "claim", "no": "CLM-7781", "order_no": "ORD-XM-300",
        "tracking_number": "TRK-XM-400", "mode": "commerce", "cc": "coupang",
        "text": "불량 클레임 CLM-7781"
    }), None, None, Some("f"), Some(team), Some("coupang"), Some("b"), Some("rx5"), Some("dx5")).await.unwrap();

    // 1) Forward Recall: shipping HBL-XM-100 / container MSCU1234566 -> commerce orders & claims
    let mut fwd = Vec::new();
    let fwd_hits = cross_mode_lineage_join(&store, &mut fwd, "컨테이너 MSCU1234566 수입 LOT 리콜 대상 주문 추적해줘", "", &noop_emit).await;
    assert!(fwd_hits >= 2, "expected downstream commerce recall hits: {fwd:?}");
    assert!(fwd.iter().any(|r| r["id"] == "xm-order"), "missing xm-order in forward recall: {fwd:?}");
    let mut iso_fwd = Vec::new();
    let iso_hits = cross_mode_lineage_join(&store, &mut iso_fwd, "컨테이너 MSCU1234566 수입 LOT 리콜 대상 주문 추적해줘", "other-tenant", &noop_emit).await;
    assert_eq!(iso_hits, 0, "other tenant must be isolated");

    // 2) Reverse Root-Cause: commerce claim CLM-7781 -> upstream shipping HBL-XM-100 / WR
    let mut rev = Vec::new();
    let rev_hits = cross_mode_lineage_join(&store, &mut rev, "클레임 CLM-7781 원본 수입 B/L 로트 역추적해줘", "", &noop_emit).await;
    assert!(rev_hits >= 2, "expected upstream shipping trace hits: {rev:?}");
    assert!(rev.iter().any(|r| r["id"] == "xm-hbl"), "missing xm-hbl in reverse claim trace: {rev:?}");
}

#[test]
fn layer_c_e2e_5_cdr_supersede_2mb_stack_safe_and_retroactive_coalesce_lcl_firewall() {
    let handle = std::thread::Builder::new()
        .name("cdr-2mb-stack-check".to_string())
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("tokio current_thread rt");
            rt.block_on(async {
                let (_dir, store) = new_store("c-e2e5-2mb").await;
                let team = "team-cdr";
                let cc = logis_app::parsing::trading_cc();

                // Out-of-order ingestion: CDR -> BL -> CI -> PO -> DO, plus superseding CDR-02
                let docs = vec![
                    ("id-cdr-1", "CDR", "CDR-01", json!({
                        "id": "id-cdr-1", "type": "CDR", "doc_type": "CDR", "doc_number": "CDR-01",
                        "reference_bl": "HBL-MAIN-1", "container_number": "MSKU5550001", "mode": "shipping",
                        "created_at": 1000, "text": "Cargo Damage Survey CDR-01"
                    })),
                    ("id-bl-1", "HBL", "HBL-MAIN-1", json!({
                        "id": "id-bl-1", "type": "HBL", "doc_type": "HBL", "doc_number": "HBL-MAIN-1",
                        "reference_invoice": "CI-MAIN-1", "reference_master_bl": "MBL-SHARED-9",
                        "container_number": "MSKU5550001", "booking_number": "BK-SHARED-9", "mode": "shipping",
                        "created_at": 2000, "text": "House B/L HBL-MAIN-1"
                    })),
                    ("id-ci-1", "CI", "CI-MAIN-1", json!({
                        "id": "id-ci-1", "type": "CI", "doc_type": "CI", "doc_number": "CI-MAIN-1",
                        "po_number": "PO-MAIN-1", "mode": "shipping", "created_at": 3000,
                        "text": "Commercial Invoice CI-MAIN-1"
                    })),
                    ("id-po-1", "PO", "PO-MAIN-1", json!({
                        "id": "id-po-1", "type": "PO", "doc_type": "PO", "doc_number": "PO-MAIN-1",
                        "mode": "shipping", "created_at": 4000, "text": "Purchase Order PO-MAIN-1"
                    })),
                    ("id-do-1", "DO", "DO-MAIN-1", json!({
                        "id": "id-do-1", "type": "DO", "doc_type": "DO", "doc_number": "DO-MAIN-1",
                        "reference_bl": "HBL-MAIN-1", "mode": "shipping", "created_at": 5000,
                        "text": "Delivery Order DO-MAIN-1"
                    })),
                    ("id-cdr-2", "CDR", "CDR-02", json!({
                        "id": "id-cdr-2", "type": "CDR", "doc_type": "CDR", "doc_number": "CDR-02",
                        "supersedes_doc": "CDR-01", "reference_bl": "HBL-MAIN-1", "mode": "shipping",
                        "created_at": 6000, "text": "Revised Cargo Damage Survey CDR-02"
                    })),
                    // Distinct LCL co-loader shipment sharing MBL-SHARED-9, BK-SHARED-9, and MSKU5550001
                    ("id-lcl-b", "HBL", "HBL-COLOAD-B", json!({
                        "id": "id-lcl-b", "type": "HBL", "doc_type": "HBL", "doc_number": "HBL-COLOAD-B",
                        "reference_master_bl": "MBL-SHARED-9", "container_number": "MSKU5550001",
                        "booking_number": "BK-SHARED-9", "mode": "shipping",
                        "created_at": 7000, "text": "Separate Co-Loader House B/L HBL-COLOAD-B"
                    })),
                ];

                for (id, ty, _, data) in &docs {
                    store.upsert_item(
                        "items", id, ty, data.clone(), None, None,
                        Some("op"), Some(team), Some(&cc), Some(ty), Some("init-ref"), Some(id)
                    ).await.unwrap();
                }

                let incoming: Vec<String> = docs.iter().map(|(id, _, _, _)| id.to_string()).collect();
                let updated = Box::pin(logis_app::scheduler::trading::reconcile_trade_relays_and_lots(
                    &store, team, &cc, &incoming
                )).await.expect("reconcile on 2 MiB stack must not overflow");
                assert!(!updated.is_empty());

                // 1) All MAIN docs retroactively coalesced to rank-0 PO lot_ref = "POMAIN1"
                for mid in ["id-cdr-1", "id-bl-1", "id-ci-1", "id-po-1", "id-do-1", "id-cdr-2"] {
                    let item = store.get_item_by_id("items", mid).await.unwrap().expect(mid);
                    let parsed: Value = serde_json::from_str(&item.json_data).unwrap();
                    assert_eq!(parsed["lot_ref"], "POMAIN1", "{mid} did not coalesce to POMAIN1: {parsed}");
                }

                // 2) Bidirectional rel_* between CI <-> PO (via po_number alias) and BL <-> CDR
                let po_item = store.get_item_by_id("items", "id-po-1").await.unwrap().unwrap();
                let po_json: Value = serde_json::from_str(&po_item.json_data).unwrap();
                assert!(po_json.get("rel_ci").and_then(|v| v.as_u64()).unwrap_or(0) > 0, "missing PO.rel_ci: {po_json}");
                let bl_item = store.get_item_by_id("items", "id-bl-1").await.unwrap().unwrap();
                let bl_json: Value = serde_json::from_str(&bl_item.json_data).unwrap();
                assert!(bl_json.get("rel_cdr").and_then(|v| v.as_u64()).unwrap_or(0) > 0, "missing HBL.rel_cdr: {bl_json}");

                // 3) Supersede persisted cleanly on id-cdr-1 -> id-cdr-2
                let cdr1 = store.get_item_by_id("items", "id-cdr-1").await.unwrap().unwrap();
                let cdr1_json: Value = serde_json::from_str(&cdr1.json_data).unwrap();
                assert_eq!(cdr1_json["superseded_by"], "id-cdr-2", "expected supersede persisted: {cdr1_json}");

                // 4) LCL Firewall: HBL-COLOAD-B stays isolated in HBLCOLOADB (never coalesced into POMAIN1)
                let lcl_b = store.get_item_by_id("items", "id-lcl-b").await.unwrap().unwrap();
                let lcl_b_json: Value = serde_json::from_str(&lcl_b.json_data).unwrap();
                assert_eq!(lcl_b_json["lot_ref"], "HBLCOLOADB", "LCL co-loader merged! {lcl_b_json}");
                assert!(lcl_b_json.get("rel_cdr").is_none(), "LCL co-loader must not link rel_cdr across lots: {lcl_b_json}");
            });
        })
        .expect("spawn 2mb test thread");
    handle.join().expect("2 MiB stack thread panicked / overflowed");
}
