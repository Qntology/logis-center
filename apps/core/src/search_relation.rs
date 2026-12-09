//! 질의 속 고정점 → 목표 유형 관계 단계의 규칙(유형 · 고정점 · 연결 · 서식 질의 근거)은 crates/logis-search 로 옮겼습니다.
//! 저장소(LanceDB) · 임베딩 모델이 필요한 단계 함수만 여기 남습니다. 예전 경로(crate::search_relation)를 그대로 씁니다.
pub use logis_search::relation::*;

use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

use crate::scheduler::normalize_entity_key;
use crate::store::VectorStore;
use crate::utils::canonical::{is_relay_placeholder, relay_edges, relay_type_family};

pub async fn trade_relation_join(
    store: &VectorStore,
    results: &mut Vec<Value>,
    plans: &mut Vec<Value>,
    query: &str,
    language: &str,
    emit: &(dyn Fn(&str) + Send + Sync),
) -> RelationReport {
    let today = chrono::Utc::now().date_naive();
    trade_relation_join_with_now(store, results, plans, query, language, today, emit).await
}

pub async fn trade_relation_join_with_now(
    store: &VectorStore,
    results: &mut Vec<Value>,
    plans: &mut Vec<Value>,
    query: &str,
    language: &str,
    now_date: chrono::NaiveDate,
    emit: &(dyn Fn(&str) + Send + Sync),
) -> RelationReport {
    let mut rep = RelationReport::default();
    let lang = crate::stanza::detect_query_lang(query, language).unwrap_or("en");
    let missing_intent = logis_search::trade_domain::parse_missing_doc_intent(query);
    let dwell_intent = logis_search::trade_domain::parse_dwell_dd_intent(query);
    let ucp_intent = logis_search::trade_domain::parse_ucp600_audit_intent(query);
    let line_pred = logis_search::trade_domain::parse_nested_line_predicates(query);

    let mut target = match trade_target(query, lang) {
        Some(t) => t,
        None if missing_intent.is_some() || dwell_intent.is_some() || ucp_intent || line_pred.is_some() => {
            vec!["*".to_string()]
        }
        None => return rep,
    };
    let all_types = all_trade_types();
    let ids = query_id_tokens(query);
    let id_set: HashSet<&str> = ids.iter().map(|(_, n)| n.as_str()).collect();

    let rows = match store.fetch_all_scoped_items(Some("mode = 'shipping'".to_string())).await {
        Ok(r) => r,
        Err(_) => return rep,
    };
    let mut docs: Vec<(String, Value)> = Vec::new();
    let wants_superseded = wants_superseded_history(query);
    for r in rows.into_iter() {
        if let Ok(v) = serde_json::from_str::<Value>(&r.json_data).map(logis_schema::json_order::sorted) {
            let is_superseded = v
                .get("superseded_by")
                .and_then(|x| x.as_str())
                .map_or(false, |s| !s.trim().is_empty());
            if !is_relay_placeholder(&v) && (wants_superseded || !is_superseded) {
                docs.push((r.id, v));
            }
        }
    }
    let code_of = |d: &Value| -> String {
        let t = text_of(d.get("doc_type"));
        if t.is_empty() { text_of(d.get("type")).to_uppercase() } else { t.to_uppercase() }
    };
    // 목표 서식이 저장소에 한 건도 없으면(발주서 · 신용장은 번호로만 존재) 서식 전체로 봅니다.
    if !target.iter().any(|c| c == "*") && !docs.iter().any(|(_, d)| target.iter().any(|c| c.eq_ignore_ascii_case(&code_of(d)))) {
        target = vec!["*".to_string()];
    }
    let any = target.iter().any(|c| c == "*");
    rep.target_type = target.join("/");
    let wants = |d: &Value| any || target.iter().any(|c| c.eq_ignore_ascii_case(&code_of(d)));

    let consol_query = target.iter().any(|t| matches!(t.as_str(), "MBL" | "MAWB" | "CM" | "BK" | "BC"));
    let same_lot_or_unscoped = |a: &Value, b: &Value| -> bool {
        if consol_query {
            return true;
        }
        match (
            a.get("lot_ref").and_then(|v| v.as_str()).filter(|s| !s.is_empty()),
            b.get("lot_ref").and_then(|v| v.as_str()).filter(|s| !s.is_empty()),
        ) {
            (Some(la), Some(lb)) => la == lb,
            _ => true,
        }
    };

    let mut tiered: Vec<(usize, usize)> = Vec::new();
    let mut anchors = 0usize;
    if !id_set.is_empty() {
        let mut by_canon: HashMap<String, Vec<usize>> = HashMap::new();
        let mut graph_nodes: Vec<GraphNode> = Vec::with_capacity(docs.len());
        let mut seed_indices: Vec<usize> = Vec::new();
        let ref_to_fam = |k: &str| -> &'static str {
            match k {
                "reference_po" | "po_number" | "order_number" => "po",
                "reference_invoice" | "invoice_number" => "ci",
                "reference_bl" | "bl_number" => "bl",
                "reference_hbl" => "hbl",
                "reference_mbl" | "reference_master_bl" => "mbl",
                "reference_awb" | "awb_number" => "awb",
                "reference_mawb" | "reference_master_awb" => "mawb",
                "reference_hawb" => "hawb",
                "reference_swb" => "swb",
                "reference_lc" | "lc_number" => "lc",
                _ => "",
            }
        };

        for (i, (_, d)) in docs.iter().enumerate() {
            let fam = code_of(d).to_ascii_lowercase();
            for k in ["doc_number", "no", "lot_ref", "canonical_relay_key"] {
                let raw = text_of(d.get(k));
                if !raw.is_empty() {
                    let norm = normalize_entity_key(&raw);
                    if !norm.is_empty() {
                        by_canon.entry(norm).or_default().push(i);
                    }
                    let ckey = logis_schema::hash::canonical_relay_key(&fam, "", &raw);
                    if !ckey.is_empty() {
                        by_canon.entry(ckey).or_default().push(i);
                    }
                }
            }
        }
        for (i, (_id, d)) in docs.iter().enumerate() {
            let fam = code_of(d).to_ascii_lowercase();
            let ix_opt = d.get("index").and_then(|v| v.as_u64()).filter(|n| *n > 0 && *n <= u64::from(u32::MAX)).map(|n| n as u32);
            let self_raw = text_of(d.get("doc_number").or_else(|| d.get("no")));
            let canonical_key = (!self_raw.is_empty()).then(|| logis_schema::hash::canonical_relay_key(&fam, "", &self_raw)).filter(|s| !s.is_empty());
            let mut out_edges: Vec<(String, Option<String>, Option<u32>)> = Vec::new();
            for (rkey, ix) in relay_edges(d) {
                if !consol_query && matches!(rkey.as_str(), "rel_mbl" | "rel_mawb" | "rel_bk" | "rel_bc") {
                    continue;
                }
                out_edges.push((rkey, None, Some(ix)));
            }
            if let Some(obj) = d.as_object() {
                for (k, v) in obj.iter() {
                    if !consol_query && matches!(k.as_str(), "consol_ref" | "reference_master_bl" | "reference_master_awb" | "reference_booking" | "container_number") {
                        continue;
                    }
                    let tfam = ref_to_fam(k);
                    if !tfam.is_empty() {
                        let raw = text_of(Some(v));
                        let ckey = logis_schema::hash::canonical_relay_key(tfam, "", &raw);
                        if !ckey.is_empty() {
                            out_edges.push((format!("rel_{tfam}"), Some(ckey), None));
                        }
                    }
                }
            }
            graph_nodes.push(GraphNode {
                doc_idx: i,
                family: fam,
                canonical_key,
                legacy_index: ix_opt,
                lot_ref: d.get("lot_ref").and_then(|v| v.as_str()).map(str::to_string),
                is_voided: false,
                out_edges,
            });
            let own = ["doc_number", "no", "carg_mt_no", "container_number"]
                .iter()
                .map(|k| normalize_entity_key(&text_of(d.get(*k))))
                .find(|k| !k.is_empty() && id_set.contains(k.as_str()));
            let ref_hit = d.as_object().map_or(false, |o| {
                o.iter().any(|(k, v)| {
                    (k.starts_with("reference_") || matches!(k.as_str(), "lot_ref" | "consol_ref" | "contract_ref"))
                        && id_set.contains(normalize_entity_key(&text_of(Some(v))).as_str())
                })
            });
            if own.is_some() {
                anchors += 1;
                seed_indices.push(i);
                if wants(d) {
                    tiered.push((0, i));
                }
            } else if ref_hit {
                anchors += 1;
                seed_indices.push(i);
                if wants(d) {
                    tiered.push((1, i));
                }
            }
        }
        if !seed_indices.is_empty() {
            let anchor_pairs: Vec<(usize, bool)> = seed_indices.iter().map(|&i| (i, true)).collect();
            let visited = bfs_relation_graph(
                &graph_nodes,
                &anchor_pairs,
                |n| wants(&docs[n.doc_idx].1),
                3,
                true,
                consol_query,
            );
            for (tier, node_idx) in visited {
                if wants(&docs[node_idx].1)
                    && (consol_query || seed_indices.iter().any(|&si| same_lot_or_unscoped(&docs[si].1, &docs[node_idx].1)))
                {
                    tiered.push((tier, node_idx));
                }
            }
            // Fallback string/canon join for cross-doc refs lacking numeric index edges
            for &si in &seed_indices {
                let sd = &docs[si].1;
                for tok in id_set.iter() {
                    for &j in by_canon.get(*tok).into_iter().flatten() {
                        if wants(&docs[j].1) && same_lot_or_unscoped(sd, &docs[j].1) {
                            tiered.push((1, j));
                        }
                    }
                    let ckey = logis_schema::hash::canonical_relay_key("", "", tok);
                    for &j in by_canon.get(&ckey).into_iter().flatten() {
                        if wants(&docs[j].1) && same_lot_or_unscoped(sd, &docs[j].1) {
                            tiered.push((1, j));
                        }
                    }
                }
            }
        }
    }
    // 값 고정점: 역할 바인딩 항구 · 음역(2단계 UN/LOCODE + Stopword 게이트) · 당사자 · 선박 · 품목
    let query_norm = norm_text(query);
    let pspans = phonetic_spans(query);
    let now_str = now_date.format("%Y-%m-%d").to_string();
    let mut phonetic: HashMap<String, Option<(String, f32)>> = HashMap::new();
    let mut item_anchors = 0usize;
    let mut geo_anchors = 0usize;
    let mut missing_anchors = 0usize;
    let mut line_inner_hits: HashMap<String, Vec<logis_schema::logistics_domain::TradeLineRecord>> = HashMap::new();
    let mut doc_audit_notes: HashMap<String, serde_json::Map<String, Value>> = HashMap::new();

    for (i, (doc_id, d)) in docs.iter().enumerate() {
        let geo_hit = logis_search::trade_domain::geo_matches_doc_ports(query, d);
        if geo_hit {
            geo_anchors += 1;
        }
        let port_phonetic_hit = ["pol", "pod", "pol_locode", "pod_locode", "place_receipt", "place_delivery"]
            .iter()
            .any(|k| {
                let v = text_of(d.get(*k));
                !v.is_empty() && phonetic_value_hit_in_query(query, &pspans, &v).is_some()
            });
        let hit = geo_hit
            || port_phonetic_hit
            || ["pol", "pod", "sender_name", "recipient_name", "vessel"].iter().any(|k| {
                let v = text_of(d.get(*k));
                let head = norm_text(v.split(',').next().unwrap_or(""));
                if name_like(&head) && contains_value(&query_norm, &head) {
                    return true;
                }
                if pspans.is_empty() || head.is_empty() {
                    return false;
                }
                phonetic.entry(head.clone()).or_insert_with(|| phonetic_value_hit(&pspans, &head)).is_some()
            });
        let item_hit = !hit && trade_item_names(d).iter().any(|n| name_like(n) && contains_value(&query_norm, n));
        if hit || item_hit {
            anchors += 1;
            if item_hit {
                item_anchors += 1;
            }
            if wants(d) {
                tiered.push((2, i));
            }
        }
        if let Some(ref pred) = line_pred {
            let inner = logis_schema::logistics_domain::matches_trade_line_predicates(d, pred);
            if !inner.is_empty() {
                anchors += 1;
                line_inner_hits.insert(doc_id.clone(), inner);
                if wants(d) {
                    tiered.push((1, i));
                }
            }
        }
    }

    if let Some(ref intent) = missing_intent {
        let doc_vals: Vec<Value> = docs.iter().map(|(_, v)| v.clone()).collect();
        let nm_graph = logis_schema::lot_materializer::build_nm_trade_graph(&doc_vals, Some(&now_str));
        let mut by_lot: HashMap<String, Vec<(usize, Value)>> = HashMap::new();
        for (i, (id, d)) in docs.iter().enumerate() {
            let dt = code_of(d);
            let lot = logis_schema::trade_scope::resolve_lot_key(&dt, d, id);
            if !lot.is_empty() {
                by_lot.entry(lot).or_default().push((i, d.clone()));
            }
        }
        for (lot, group) in by_lot {
            let raw_vals: Vec<Value> = group.iter().map(|(_, v)| v.clone()).collect();
            let mat = logis_schema::lot_materializer::materialize_trade_lot(&lot, &raw_vals);
            let missing_list = if !mat.dynamic_missing_codes.is_empty() {
                &mat.dynamic_missing_codes
            } else {
                &mat.missing_docs
            };
            let graph_missing_hit = nm_graph.presentations.iter().any(|p| {
                let pm = &p.materialization;
                let p_missing = if !pm.dynamic_missing_codes.is_empty() {
                    &pm.dynamic_missing_codes
                } else {
                    &pm.missing_docs
                };
                pm.lot_ref == lot
                    && if intent.missing_codes.is_empty() {
                        !p_missing.is_empty()
                    } else {
                        intent.missing_codes.iter().any(|w| p_missing.iter().any(|m| m.eq_ignore_ascii_case(w)))
                    }
            });
            let matched = graph_missing_hit
                || if intent.missing_codes.is_empty() {
                    !missing_list.is_empty()
                } else {
                    intent
                        .missing_codes
                        .iter()
                        .any(|want| missing_list.iter().any(|m| m.eq_ignore_ascii_case(want)))
                };
            if matched {
                missing_anchors += 1;
                let audit_json = json!({
                    "lot": lot,
                    "missing_docs": missing_list,
                    "audit_class": mat.audit_class,
                    "audit_flags": mat.audit_flags,
                });
                for (i, d) in group {
                    let did = docs[i].0.clone();
                    doc_audit_notes
                        .entry(did)
                        .or_default()
                        .insert("lot_audit".to_string(), audit_json.clone());
                    if wants(&d) {
                        tiered.push((1, i));
                    }
                }
            }
        }
        if missing_anchors > 0 {
            emit(&format!(
                "[AI-SEARCH] 📋 [E\\A MISSING DOCS] 결여 의도 {:?} 에 해당하는 로트 {}건을 고정점으로 올립니다.",
                intent.missing_codes, missing_anchors
            ));
        }
    }

    if ucp_intent {
        let mut lc_groups: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, (id, d)) in docs.iter().enumerate() {
            let dt = code_of(d);
            let key = logis_schema::hash::normalize_identifier(&text_of(d.get("reference_lc").or_else(|| d.get("lc_number")).or_else(|| {
                if matches!(dt.as_str(), "LC" | "LLC") { d.get("doc_number") } else { None }
            })));
            let lot = if key.is_empty() {
                logis_schema::trade_scope::resolve_lot_key(&dt, d, id)
            } else {
                key
            };
            if !lot.is_empty() {
                lc_groups.entry(lot).or_default().push(i);
            }
        }
        for (_lot, idxs) in lc_groups {
            let mut lc_base: Option<&Value> = None;
            let mut amendment_vals: Vec<Value> = Vec::new();
            let mut pres_docs: Vec<Value> = Vec::new();
            for &idx in &idxs {
                let d = &docs[idx].1;
                let dt = code_of(d);
                if dt == "LC" && lc_base.is_none() {
                    lc_base = Some(d);
                } else if dt == "LLC" || d.get("mt707").is_some() || d.get("amendment_no").is_some() || d.get("amendment_seq").is_some() {
                    amendment_vals.push(d.clone());
                } else {
                    pres_docs.push(d.clone());
                }
            }
            if let Some(lc) = lc_base {
                let op_lc = logis_schema::trade_supersede::fold_operative_lc(lc, &amendment_vals);
                let mut combined_pres = vec![op_lc.folded_doc.clone()];
                combined_pres.extend(pres_docs);
                let discrepancies = logis_schema::lot_materializer::check_ucp600_presentation(&combined_pres, Some(&now_str));
                if !discrepancies.is_empty() || !op_lc.pending_amendments.is_empty() {
                    anchors += 1;
                    let audit_val = json!({
                        "lc_number": op_lc.lc_number,
                        "expiry_date": op_lc.effective_expiry_date,
                        "amount": op_lc.effective_amount,
                        "pending_unaccepted": !op_lc.pending_amendments.is_empty(),
                        "discrepancies": discrepancies,
                    });
                    for &idx in &idxs {
                        doc_audit_notes
                            .entry(docs[idx].0.clone())
                            .or_default()
                            .insert("ucp600_audit".to_string(), audit_val.clone());
                        if wants(&docs[idx].1) {
                            tiered.push((1, idx));
                        }
                    }
                }
            }
        }
    }

    if let Some(ref di) = dwell_intent {
        let mut docs_mut: Vec<(String, Value)> = docs.clone();
        let mbls: Vec<Value> = docs
            .iter()
            .filter(|(_, d)| matches!(code_of(d).as_str(), "MBL" | "MAWB"))
            .map(|(_, d)| d.clone())
            .collect();
        let mut hbl_vals: Vec<Value> = docs_mut.iter().map(|(_, d)| d.clone()).collect();
        for mbl in &mbls {
            logis_schema::logistics_domain::propagate_consol_eta_to_hbls(mbl, &mut hbl_vals);
        }
        for (slot, updated) in docs_mut.iter_mut().zip(hbl_vals.into_iter()) {
            slot.1 = updated;
        }
        let risks = logis_schema::logistics_domain::eval_dwell_risk(&docs_mut, &[], now_date, di.max_days_left.max(0));
        let pos_by_id: HashMap<&str, usize> = docs.iter().enumerate().map(|(i, (id, _))| (id.as_str(), i)).collect();
        for risk in risks {
            let kind_ok = (risk.kind == "demurrage" && di.check_demurrage)
                || (risk.kind == "detention" && di.check_detention)
                || (!di.check_demurrage && !di.check_detention);
            let sev_ok = !matches!(risk.severity, logis_schema::logistics_domain::DwellSeverity::Safe { .. });
            if kind_ok && sev_ok {
                if let Some(&idx) = pos_by_id.get(risk.doc_id.as_str()) {
                    anchors += 1;
                    doc_audit_notes
                        .entry(risk.doc_id.clone())
                        .or_default()
                        .insert("dwell_audit".to_string(), json!(risk));
                    if wants(&docs[idx].1) {
                        tiered.push((0, idx));
                    }
                }
            }
        }
        if di.check_fmc541 {
            for (i, (id, d)) in docs_mut.iter().enumerate() {
                let dt = code_of(d);
                if dt == "CI" || dt == "DN" || d.get("invoice_issue_date").is_some() || d.get("charged_dates").is_some() {
                    let fmc = logis_schema::logistics_domain::eval_fmc541_invoice(id, d);
                    if fmc.payment_obligation_eliminated || !fmc.violations.is_empty() {
                        anchors += 1;
                        doc_audit_notes
                            .entry(id.clone())
                            .or_default()
                            .insert("fmc541_audit".to_string(), json!(fmc));
                        if wants(d) {
                            tiered.push((0, i));
                        }
                    }
                }
            }
        }
    }

    if geo_anchors > 0 {
        emit(&format!(
            "[AI-SEARCH] 🌍 [GEO LOCODE ANCHOR] 역할 바인딩 · UN/LOCODE 일치 문서 {}건을 고정점으로 씁니다.",
            geo_anchors
        ));
    }
    if item_anchors > 0 {
        emit(&format!("[AI-SEARCH] 🧭 [ITEM ANCHOR] 질의에 그대로 나온 품목 이름을 가진 서식 {}건을 고정점으로 씁니다.", item_anchors));
    }
    let heard: Vec<String> = phonetic
        .iter()
        .filter_map(|(head, h)| h.as_ref().map(|(span, s)| format!("'{}' ← '{}' ({:.2})", head, span, s)))
        .collect();
    if !heard.is_empty() {
        emit(&format!(
            "[AI-SEARCH] 🧭 [PHONETIC ANCHOR] 질의에 음역되어 나온 서류 값 {:?} (자음 골격 일치 ≥ {:.2}, 골격 {}개 이상)을 고정점으로 씁니다.",
            heard, PHONETIC_ANCHOR_PASS, PHONETIC_ANCHOR_MIN_SKELETON
        ));
    }
    let targets: Vec<usize> = order_targets(tiered, &docs, results, query_period(query));
    rep.anchors = anchors;
    rep.targets = targets.len();

    // ── 계획: 번호가 풀린 조건(doc_number · hub_reference · reference_* = 번호)을 빼고, 유형은 목표 서식으로 ──
    let mut consumed: Vec<String> = Vec::new();
    let mut widened = 0usize;
    for p in plans.iter_mut() {
        if !targets.is_empty() {
            if let Some(conds) = p.get_mut("conditions").and_then(|c| c.as_array_mut()) {
                conds.retain(|c| {
                    let v = cond_value_key(&c.get("value").cloned().unwrap_or(Value::Null));
                    let explained = !v.is_empty() && v.chars().count() >= 3 && id_set.iter().any(|t| t.contains(v.as_str()));
                    if explained {
                        consumed.push(format!("{} = {}", c.get("path").and_then(|x| x.as_str()).unwrap_or(""), v));
                    }
                    !explained
                });
            }
        }
        if let Some(o) = p.as_object_mut() {
            let types: Vec<String> = if any { all_types.clone() } else { upper_codes(&target) };
            let before = o.get("types").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
            if !targets.is_empty() || any {
                if before != types.len() {
                    widened += 1;
                }
                o.insert("types".to_string(), json!(types));
            }
            if !targets.is_empty() {
                o.insert(
                    "relation".to_string(),
                    json!({ "target_type": target, "target_ids": targets.iter().map(|&j| docs[j].0.clone()).collect::<Vec<_>>() }),
                );
            }
        }
    }
    rep.consumed = consumed.len();
    if targets.is_empty() {
        if widened > 0 {
            emit(&format!(
                "[AI-SEARCH] 🧭 [TRADE RELATION] 질의의 머리가 서식 전체를 뜻하는 이름이라 해석기가 좁힌 유형을 서식 전체({}종)로 되돌립니다.",
                all_types.len()
            ));
        }
        return rep;
    }

    // ── 결과: 목표 서식을 맨 앞으로 (결과에 없으면 다시 읽어 넣음) ──
    let top = results.iter().filter_map(|r| r.get("score").and_then(|v| v.as_f64())).fold(0.0f64, f64::max).max(1.0);
    let pos: HashMap<String, usize> =
        results.iter().enumerate().filter_map(|(i, r)| r.get("id").and_then(|v| v.as_str()).map(|s| (s.to_string(), i))).collect();
    let mut rescued = 0usize;
    for (k, &j) in targets.iter().enumerate() {
        let (id, d) = &docs[j];
        let score = top + 2.0 - (k as f64) * 1e-4;
        let inner_opt = line_inner_hits.get(id);
        let audit_opt = doc_audit_notes.get(id);
        match pos.get(id) {
            Some(&r) => {
                if let Some(o) = results[r].as_object_mut() {
                    o.insert("score".to_string(), json!(score));
                    o.insert("relation".to_string(), json!("relation_target"));
                    if let Some(hits) = inner_opt {
                        o.insert("inner_hits".to_string(), json!(hits));
                    }
                    if let Some(notes) = audit_opt {
                        for (ak, av) in notes.iter() {
                            o.insert(ak.clone(), av.clone());
                        }
                    }
                }
            }
            None => {
                let mut item = json!({
                    "id": id,
                    "text": logis_schema::json_order::to_string_sorted(&d),
                    "score": score,
                    "context_type": code_of(d),
                    "doc_type": code_of(d),
                    "relation": "relation_target",
                });
                if let Some(o) = item.as_object_mut() {
                    if let Some(hits) = inner_opt {
                        o.insert("inner_hits".to_string(), json!(hits));
                    }
                    if let Some(notes) = audit_opt {
                        for (ak, av) in notes.iter() {
                            o.insert(ak.clone(), av.clone());
                        }
                    }
                }
                results.push(item);
                rescued += 1;
            }
        }
    }
    rep.rescued = rescued;
    results.sort_by(|a, b| {
        let sa = a.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let sb = b.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });
    emit(&format!(
        "[AI-SEARCH] 🧭 [TRADE RELATION] 목표 서식 {:?} · 번호 {:?} → 고정 서식 {}건, 목표 서식 {}건을 맨 앞으로 (재회수 {}건). 번호가 풀린 계획 조건 {}건을 뺐습니다: {:?}",
        target,
        ids.iter().map(|(r, _)| r.as_str()).collect::<Vec<_>>(),
        anchors,
        targets.len(),
        rescued,
        consumed.len(),
        consumed.iter().take(6).collect::<Vec<_>>()
    ));
    rep
}

/// 🌟 [CROSS-LINGUAL ANCHOR] 후보 (범위, 제목) 중 질의가 번역해 부른 것들: (같은 범위 · 같은 제목인 후보 위치들, 판정, 근거 조각).
/// 같은 제목이 여러 문서(목록 행 · 상세 페이지)에 있어도 한 후보로 겨룹니다 (안 그러면 1위와 2위가 같은 제목이라 차가 0).
/// 임베딩을 못 하면 빈 목록.
pub async fn cross_lingual_title_anchors(
    model: &crate::model::LogisModel,
    query: &str,
    candidates: &[(String, String)],
) -> Vec<(Vec<usize>, CrossAnchor, String)> {
    let spans = query_value_spans(query);
    let mut unique: Vec<(String, String)> = Vec::new();
    for (g, t) in candidates.iter() {
        if !unique.iter().any(|(ug, ut)| ug == g && ut == t) {
            unique.push((g.clone(), t.clone()));
        }
    }
    if unique.len() < 2 || spans.is_empty() {
        return Vec::new();
    }
    let Ok(bank) = model.get_embedding_batch_pinned(structure_bank().to_vec()).await else { return Vec::new() };
    let Ok(span_vecs) = model.get_embedding_batch(spans.clone()).await else { return Vec::new() };
    let Ok(title_vecs) = model.get_embedding_batch(unique.iter().map(|(_, t)| t.clone()).collect()).await else { return Vec::new() };
    let bank: Vec<Vec<f32>> = bank.iter().map(|v| unit(v)).collect();
    let titles: Vec<Vec<f32>> = title_vecs.iter().map(|v| unit(v)).collect();
    let cal = crate::models::embedding::calibrate_cos;
    let mut sim: Vec<Vec<f32>> = Vec::with_capacity(spans.len());
    let mut span_bank: Vec<f32> = Vec::with_capacity(spans.len());
    for v in span_vecs.iter() {
        let s = unit(v);
        sim.push(titles.iter().map(|t| cal(dot(&s, t))).collect());
        span_bank.push(cal(bank.iter().map(|b| dot(&s, b)).fold(f32::MIN, f32::max)));
    }
    let groups: Vec<String> = unique.iter().map(|(g, _)| g.clone()).collect();
    cross_anchor_pick(&sim, &span_bank, &groups)
        .into_iter()
        .map(|a| {
            let (g, t) = &unique[a.title];
            let members: Vec<usize> = (0..candidates.len()).filter(|&i| candidates[i].0 == *g && candidates[i].1 == *t).collect();
            let s = spans[a.span].clone();
            (members, a, s)
        })
        .collect()
}

pub async fn relation_join(
    store: &VectorStore,
    model: &crate::model::LogisModel,
    results: &mut Vec<Value>,
    plans: &mut Vec<Value>,
    query: &str,
    language: &str,
    cc: &str,
    emit: &(dyn Fn(&str) + Send + Sync),
) -> RelationReport {
    relation_join_with_store(store, Some(model), results, plans, query, language, cc, emit).await
}

pub async fn relation_join_with_store(
    store: &VectorStore,
    model_opt: Option<&crate::model::LogisModel>,
    results: &mut Vec<Value>,
    plans: &mut Vec<Value>,
    query: &str,
    language: &str,
    cc: &str,
    emit: &(dyn Fn(&str) + Send + Sync),
) -> RelationReport {
    let mut rep = RelationReport::default();
    let lang = crate::stanza::detect_query_lang(query, language).unwrap_or("en");
    let mentions = type_mentions(query);
    let target = match target_type(&mentions, lang) {
        Some(t) => t,
        None => return rep,
    };
    let target_fam = relay_type_family(target);
    rep.target_type = target.to_string();
    let mentioned: HashSet<String> = mentions.iter().map(|(_, t)| relay_type_family(t)).collect();

    // ── 범위 안 커머스 문서 (cc == "*" 또는 빈 문자열이면 멀티채널 전체, fetch_all_scoped_items 로 4,000 캡 제거) ──
    let mut filter = "mode = 'commerce'".to_string();
    let cc_trimmed = cc.trim();
    if !cc_trimmed.is_empty() && cc_trimmed != "*" {
        filter.push_str(&format!(" AND `cc` = '{}'", cc_trimmed.replace('\'', "''")));
    }
    let rows = match store.fetch_all_scoped_items(Some(filter)).await {
        Ok(r) => r,
        Err(_) => return rep,
    };
    let mut docs: Vec<(String, Value)> = Vec::new();
    let wants_superseded = wants_superseded_history(query);
    for r in rows.into_iter() {
        if let Ok(v) = serde_json::from_str::<Value>(&r.json_data).map(logis_schema::json_order::sorted) {
            let is_superseded = v
                .get("superseded_by")
                .and_then(|x| x.as_str())
                .map_or(false, |s| !s.trim().is_empty());
            if !is_relay_placeholder(&v) && (wants_superseded || !is_superseded) {
                docs.push((r.id, v));
            }
        }
    }
    let fam_of: Vec<String> = docs.iter().map(|(_, d)| relay_type_family(&text_of(d.get("type")))).collect();
    let order_docs: Vec<(String, Value)> = docs
        .iter()
        .enumerate()
        .filter(|(i, _)| fam_of[*i] == "order")
        .map(|(_, pair)| pair.clone())
        .collect();
    let order_idx_by_id: HashMap<String, usize> = docs
        .iter()
        .enumerate()
        .filter(|(i, _)| fam_of[*i] == "order")
        .map(|(i, (id, _))| (id.clone(), i))
        .collect();

    let mut by_index: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut referrers: HashMap<(String, u32), Vec<usize>> = HashMap::new();
    let mut by_sku_gtin: HashMap<String, Vec<usize>> = HashMap::new();
    let order_lines_per_doc: Vec<Vec<logis_schema::logistics_domain::OrderLineRecord>> = docs
        .iter()
        .map(|(_, d)| logis_schema::logistics_domain::decompose_order_lines(d))
        .collect();

    for (i, (_, d)) in docs.iter().enumerate() {
        if let Some(ix) = d.get("index").and_then(|v| v.as_u64()).filter(|n| *n > 0 && *n <= u64::from(u32::MAX)) {
            by_index.entry(ix as u32).or_default().push(i);
        }
        for (key, ix) in relay_edges(d) {
            referrers.entry((key, ix)).or_default().push(i);
        }
        for k in ["master_sku", "sku", "gtin", "barcode"] {
            let raw = text_of(d.get(k));
            let norm = normalize_entity_key(&raw);
            if !norm.is_empty() {
                let entry = by_sku_gtin.entry(norm).or_default();
                if !entry.contains(&i) {
                    entry.push(i);
                }
            }
        }
        for ln in &order_lines_per_doc[i] {
            for raw in [&ln.master_sku, &ln.gtin] {
                let norm = normalize_entity_key(raw);
                if !norm.is_empty() {
                    let entry = by_sku_gtin.entry(norm).or_default();
                    if !entry.contains(&i) {
                        entry.push(i);
                    }
                }
            }
        }
    }

    // ── 고정점 ──
    let query_norm = norm_text(query);
    let ids = query_id_tokens(query);
    let id_set: HashSet<&str> = ids.iter().map(|(_, n)| n.as_str()).collect();
    let mut anchors: Vec<Anchor> = Vec::new();
    for (i, (_, d)) in docs.iter().enumerate() {
        if !id_set.is_empty() {
            let mut own = own_ids(d);
            for k in ["master_sku", "gtin", "tracking_number", "no", "order_no"] {
                let norm = normalize_entity_key(&text_of(d.get(k)));
                if !norm.is_empty() && !own.contains(&norm) {
                    own.push(norm);
                }
            }
            for ln in &order_lines_per_doc[i] {
                for raw in [&ln.master_sku, &ln.gtin, &ln.tracking_no, &ln.product_order_id] {
                    let norm = normalize_entity_key(raw);
                    if !norm.is_empty() && !own.contains(&norm) {
                        own.push(norm);
                    }
                }
            }
            if let Some(hit) = own.into_iter().find(|k| id_set.contains(k.as_str())) {
                anchors.push(Anchor { doc: i, kind: "id", matched: hit, primary: true });
                continue;
            }
        }
        let person = PERSON_KEYS
            .iter()
            .map(|k| norm_text(&text_of(d.get(*k))))
            .find(|v| name_like(v) && contains_value(&query_norm, v));
        if let Some(name) = person {
            anchors.push(Anchor { doc: i, kind: "person", matched: name, primary: false });
            continue;
        }
        if fam_of[i] != "order" {
            let title = norm_text(&text_of(d.get("title")));
            if name_like(&title) && contains_value(&query_norm, &title) {
                anchors.push(Anchor { doc: i, kind: "title", matched: title, primary: false });
                continue;
            }
        } else {
            let line_title = order_lines_per_doc[i]
                .iter()
                .map(|ln| norm_text(&ln.title))
                .find(|t| name_like(t) && contains_value(&query_norm, t));
            if let Some(lt) = line_title {
                anchors.push(Anchor { doc: i, kind: "title", matched: lt, primary: false });
                continue;
            }
        }
    }
    // 상태: 계획의 상태 조건 (`eq` + `in`), 없으면 질의의 상태 낱말. 목표가 아닌 유형 낱말이 가리키는 문서에만 겁니다.
    let mut status_codes: Vec<i64> = Vec::new();
    for p in plans.iter() {
        for c in p.get("conditions").and_then(|v| v.as_array()).into_iter().flatten() {
            if c.get("path").and_then(|v| v.as_str()) == Some("data.status") {
                let op = c.get("op").and_then(|v| v.as_str()).unwrap_or("");
                if op == "eq" {
                    if let Some(code) = c.get("value").and_then(|v| v.as_i64()).filter(|c| *c != 0) {
                        if !status_codes.contains(&code) {
                            status_codes.push(code);
                        }
                    }
                } else if op == "in" {
                    if let Some(arr) = c.get("value").and_then(|v| v.as_array()) {
                        for item in arr {
                            let parsed = item
                                .as_i64()
                                .or_else(|| item.as_str().map(|s| crate::logic::parse_status(s.trim()) as i64));
                            if let Some(code) = parsed.filter(|c| *c != 0) {
                                if !status_codes.contains(&code) {
                                    status_codes.push(code);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if status_codes.is_empty() {
        status_codes = query_status_codes(query);
    }
    let status_fams: Vec<String> = mentioned.iter().filter(|f| **f != target_fam).cloned().collect();
    if !status_codes.is_empty() && !status_fams.is_empty() {
        for (i, (_, d)) in docs.iter().enumerate() {
            if status_fams.contains(&fam_of[i]) && status_codes.contains(&status_code(d)) && !anchors.iter().any(|a| a.doc == i) {
                anchors.push(Anchor { doc: i, kind: "status", matched: status_code(d).to_string(), primary: true });
            }
        }
    }
    // 🌟 [CROSS-LINGUAL ANCHOR] 번호 · 사람 · 제목 · 상태 고정점이 하나도 없으면, 질의 언어로 번역해 부른 상품 · 행사 · 쿠폰 제목을 찾습니다.
    let mut cross_spans: Vec<String> = Vec::new();
    if anchors.is_empty() {
        if let Some(model) = model_opt {
            let cand_docs: Vec<usize> = (0..docs.len())
                .filter(|&i| matches!(fam_of[i].as_str(), "goods" | "event" | "coupon") && !text_of(docs[i].1.get("title")).is_empty())
                .collect();
            let cands: Vec<(String, String)> =
                cand_docs.iter().map(|&i| (text_of(docs[i].1.get("cc")), text_of(docs[i].1.get("title")))).collect();
            let picked = cross_lingual_title_anchors(model, query, &cands).await;
            if !picked.is_empty() {
                emit(&format!(
                    "[AI-SEARCH] 🧭 [CROSS-LINGUAL ANCHOR] 질의 조각이 번역해 부른 제목 {:?} 을 고정점으로 씁니다.",
                    picked
                        .iter()
                        .map(|(m, a, span)| format!("'{}' ← '{}' (보정 코사인 {:.3} · 2위와 {:+.3} · 구조 낱말과 {:+.3})", cands[m[0]].1, span, a.cos, a.margin, a.bank_gap))
                        .collect::<Vec<_>>()
                ));
            }
            for (members, _, span) in picked.into_iter() {
                for m in members {
                    anchors.push(Anchor { doc: cand_docs[m], kind: "title", matched: norm_text(&cands[m].1), primary: false });
                }
                cross_spans.push(norm_text(&span));
            }
        }
    }
    if anchors.is_empty() {
        return rep;
    }
    for a in anchors.iter_mut() {
        let f = &fam_of[a.doc];
        a.primary = a.primary || *f == target_fam || mentioned.contains(f);
    }
    rep.anchors = anchors.len();

    // ── 연결: 4가지 2-hop 모티프 + 3-hop + SKU/GTIN + 0503 안심번호 반품역추적 + 부분취소 구분 ──
    let voided = |d: &Value| {
        let c = status_code(d);
        if status_codes.contains(&c) {
            return false;
        }
        let fam = relay_type_family(&text_of(d.get("type")));
        if fam == "order" && !logis_schema::logistics_domain::decompose_order_lines(d).is_empty() {
            logis_schema::logistics_domain::is_fully_voided_order(d)
        } else {
            void_status(c)
        }
    };
    let mut return_edges: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, (_, d)) in docs.iter().enumerate() {
        if matches!(fam_of[i].as_str(), "tracking" | "claim") {
            let tn = text_of(d.get("tracking_number").or_else(|| d.get("no")));
            let phone = text_of(
                d.get("recipient_phone")
                    .or_else(|| d.get("sender_phone"))
                    .or_else(|| d.get("phone")),
            );
            let looks_safe_or_return = logis_schema::logistics_domain::is_korean_safe_number(&tn)
                || logis_schema::logistics_domain::is_korean_safe_number(&phone)
                || text_of(d.get("type")).eq_ignore_ascii_case("claim")
                || d.get("is_return").and_then(|v| v.as_bool()).unwrap_or(false);
            if looks_safe_or_return {
                if let Some(oid) = logis_schema::logistics_domain::resolve_return_tracking_to_order(d, &order_docs) {
                    if let Some(&o_idx) = order_idx_by_id.get(&oid) {
                        return_edges.entry(i).or_default().push(o_idx);
                        return_edges.entry(o_idx).or_default().push(i);
                    }
                }
            }
        }
    }

    let mut graph_nodes: Vec<GraphNode> = Vec::with_capacity(docs.len());
    for (i, (_id, d)) in docs.iter().enumerate() {
        let ix_opt = d.get("index").and_then(|v| v.as_u64()).filter(|n| *n > 0 && *n <= u64::from(u32::MAX)).map(|n| n as u32);
        let self_sku = text_of(d.get("master_sku").or_else(|| d.get("no")));
        let canonical_key = (!self_sku.is_empty()).then(|| logis_schema::hash::canonical_relay_key(&fam_of[i], "", &self_sku)).filter(|s| !s.is_empty());
        let mut out_edges: Vec<(String, Option<String>, Option<u32>)> = relay_edges(d)
            .into_iter()
            .map(|(k, ix)| (k, None, Some(ix)))
            .collect();
        for (k, v) in d.as_object().into_iter().flatten() {
            if matches!(k.as_str(), "order_no" | "reference_order") {
                let raw = text_of(Some(v));
                let ck = logis_schema::hash::canonical_relay_key("order", "", &raw);
                if !ck.is_empty() {
                    out_edges.push(("rel_order".to_string(), Some(ck), None));
                }
            } else if k == "tracking_number" {
                let raw = text_of(Some(v));
                let ck = logis_schema::hash::canonical_relay_key("tracking", "", &raw);
                if !ck.is_empty() {
                    out_edges.push(("rel_tracking".to_string(), Some(ck), None));
                }
            }
        }
        graph_nodes.push(GraphNode {
            doc_idx: i,
            family: fam_of[i].clone(),
            canonical_key,
            legacy_index: ix_opt,
            lot_ref: None,
            is_voided: voided(d),
            out_edges,
        });
    }

    let mut tiered: Vec<(usize, usize)> = Vec::new();
    let add = |tiered: &mut Vec<(usize, usize)>, tier: usize, j: usize| {
        if fam_of[j] == target_fam {
            tiered.push((tier, j));
        }
    };
    for a in anchors.iter() {
        let base = if a.primary { 0 } else { 3 };
        if fam_of[a.doc] == target_fam {
            add(&mut tiered, base, a.doc);
            continue;
        }
        let bfs_hits = bfs_relation_graph(
            &graph_nodes,
            &[(a.doc, a.primary)],
            |n| fam_of[n.doc_idx] == target_fam,
            3,
            false,
            true,
        );
        for (tier, j) in bfs_hits {
            if j != a.doc && fam_of[j] == target_fam {
                add(&mut tiered, tier, j);
            }
        }
        // Return/0503 safe-number 1..2 hop bridge
        for &r_idx in return_edges.get(&a.doc).into_iter().flatten() {
            if fam_of[r_idx] == target_fam {
                add(&mut tiered, base + 1, r_idx);
            } else {
                let ret_hits = bfs_relation_graph(
                    &graph_nodes,
                    &[(r_idx, a.primary)],
                    |n| fam_of[n.doc_idx] == target_fam,
                    2,
                    false,
                    true,
                );
                for (tier, j) in ret_hits {
                    if fam_of[j] == target_fam {
                        add(&mut tiered, tier + 1, j);
                    }
                }
            }
        }
        // Direct cross-channel SKU / GTIN neighbors when cc == "*"
        for k in ["master_sku", "sku", "gtin", "barcode"] {
            let norm = normalize_entity_key(&text_of(docs[a.doc].1.get(k)));
            if !norm.is_empty() {
                for &j in by_sku_gtin.get(&norm).into_iter().flatten() {
                    if j != a.doc && fam_of[j] == target_fam {
                        add(&mut tiered, base + 1, j);
                    }
                }
            }
        }
        for ln in &order_lines_per_doc[a.doc] {
            for raw in [&ln.master_sku, &ln.gtin] {
                let norm = normalize_entity_key(raw);
                if !norm.is_empty() {
                    for &j in by_sku_gtin.get(&norm).into_iter().flatten() {
                        if j != a.doc && fam_of[j] == target_fam {
                            add(&mut tiered, base + 1, j);
                        }
                    }
                }
            }
        }
    }
    // ── 기간 다리: 질의가 고정점의 기간을 말하면('X 기간에 팔린 상품' · 'sold during the X promotion') 고정점(행사 · 쿠폰)의
    //    유효 기간 안에 날짜가 든 거래 문서(주문, search_bridge.sales_to_order)를 거쳐 목표로 건넙니다. 같은 단계 안에서는
    //    두 경로가 모두 닿은 목표 → 기간 경로만 닿은 목표 → 고정점이 직접 가리키기만 한 목표(행사 진열 상품) 순입니다.
    //    v2 질의 C7 은 진열 상품 다섯 중 기간에 안 팔린 하나가 절반의 언어에서 1위였습니다. ('期間限定クーポン X を使った注文' 처럼
    //    기간 낱말이 이름에 붙은 질의는 쿠폰을 쓴 주문이 두 경로 모두에 닿아 그대로 앞입니다.)
    let mut bridged: Vec<(usize, usize)> = Vec::new();
    let mut bridge_orders = 0usize;
    if mentions_period(query) {
        let via_fam = crate::parsing::BIAS_DICT
            .get("search_bridge")
            .and_then(|sb| sb.get("sales_to_order"))
            .and_then(|n| n.get("target_domain"))
            .and_then(|v| v.as_str())
            .map(relay_type_family)
            .unwrap_or_else(|| "order".to_string());
        for a in anchors.iter() {
            let Some((start, end)) = validity_period(&docs[a.doc].1) else { continue };
            if fam_of[a.doc] == via_fam {
                continue;
            }
            let base = if a.primary { 0 } else { 3 };
            for (j, (_, d)) in docs.iter().enumerate() {
                if fam_of[j] != via_fam || !doc_dates(d).iter().any(|x| *x >= start && *x <= end) {
                    continue;
                }
                bridge_orders += 1;
                let tier = base + 1 + voided(d) as usize;
                if fam_of[j] == target_fam {
                    bridged.push((tier, j));
                    continue;
                }
                for (key, ix) in relay_edges(d) {
                    if relay_type_family(&key) == target_fam {
                        for &g in by_index.get(&ix).into_iter().flatten() {
                            if fam_of[g] == target_fam {
                                bridged.push((tier, g));
                            }
                        }
                    }
                }
            }
        }
        if !bridged.is_empty() {
            let best = |list: &[(usize, usize)]| {
                let mut m: HashMap<usize, usize> = HashMap::new();
                for &(t, j) in list {
                    let e = m.entry(j).or_insert(t);
                    *e = (*e).min(t);
                }
                m
            };
            let direct = best(&tiered);
            let period = best(&bridged);
            let mut merged: Vec<(usize, usize)> = Vec::new();
            for (&j, &bt) in period.iter() {
                match direct.get(&j) {
                    Some(&dt) => merged.push((dt.min(bt) * 3, j)),
                    None => merged.push((bt * 3 + 1, j)),
                }
            }
            for (&j, &dt) in direct.iter() {
                if !period.contains_key(&j) {
                    merged.push((dt * 3 + 2, j));
                }
            }
            emit(&format!(
                "[AI-SEARCH] 🧭 [RELATION / PERIOD] 질의가 고정점의 기간을 말해 유효 기간 안의 거래 문서 {}건을 거친 목표 {}건을 잇습니다 (두 경로 모두 {}건 → 기간 경로만 {}건 → 직접 경로만 {}건).",
                bridge_orders,
                period.len(),
                period.keys().filter(|j| direct.contains_key(j)).count(),
                period.keys().filter(|j| !direct.contains_key(j)).count(),
                direct.keys().filter(|j| !period.contains_key(j)).count()
            ));
            tiered = merged;
        }
    }
    let targets: Vec<usize> = order_targets(tiered, &docs, results, query_period(query));
    if targets.is_empty() {
        emit(&format!(
            "[AI-SEARCH] ⚪ [RELATION] 목표 '{}' · 고정점 {}건(첫 {:?})에서 목표 유형으로 이어진 문서가 없어 결과를 바꾸지 않습니다.",
            target,
            anchors.len(),
            anchors.iter().take(3).map(|a| format!("{}:{}", a.kind, a.matched)).collect::<Vec<_>>()
        ));
        return rep;
    }
    rep.targets = targets.len();

    // ── 결과: 목표 → 주 고정점 → 나머지 ──
    let top = results.iter().filter_map(|r| r.get("score").and_then(|v| v.as_f64())).fold(0.0f64, f64::max).max(1.0);
    let pos: HashMap<String, usize> =
        results.iter().enumerate().filter_map(|(i, r)| r.get("id").and_then(|v| v.as_str()).map(|s| (s.to_string(), i))).collect();
    let primary_anchors: Vec<usize> = anchors.iter().filter(|a| a.primary && fam_of[a.doc] != target_fam).map(|a| a.doc).collect();
    let lift = |results: &mut Vec<Value>, j: usize, score: f64, relation: &str, rescued: &mut usize| {
        let (id, d) = &docs[j];
        match pos.get(id) {
            Some(&k) => {
                if let Some(o) = results[k].as_object_mut() {
                    let cur = o.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    if score > cur {
                        o.insert("score".to_string(), json!(score));
                        o.insert("relation".to_string(), json!(relation));
                    }
                }
            }
            None => {
                results.push(json!({
                    "id": id,
                    "text": logis_schema::json_order::to_string_sorted(&d),
                    "score": score,
                    "context_type": text_of(d.get("type")),
                    "doc_type": text_of(d.get("type")),
                    "relation": relation
                }));
                *rescued += 1;
            }
        }
    };
    let mut rescued = 0usize;
    for (k, &j) in targets.iter().enumerate() {
        lift(results, j, top + 2.0 - (k as f64) * 1e-4, "relation_target", &mut rescued);
    }
    for (k, &j) in primary_anchors.iter().take(20).enumerate() {
        if !targets.contains(&j) {
            lift(results, j, top + 1.0 - (k as f64) * 1e-4, "relation_anchor", &mut rescued);
        }
    }
    rep.rescued = rescued;
    results.sort_by(|a, b| {
        let sa = a.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let sb = b.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });

    // ── 계획: 고정점이 풀어낸 조건을 뺍니다 ──
    // 제목 · 이름 칸 조건의 값이 고정점 이름의 조각이면('준비전' ⊂ '여름 휴가 준비전') 그 값은 고정점에서 온 것입니다. v2 보류 질의
    // C6 프랑스어는 행사 이름 조각이 상품 제목 조건으로 남아 목표 상품이 모두 걸러지고 행사 문서만 보였습니다. 색 같은 다른 칸은 그대로 둡니다.
    let anchor_texts: HashSet<String> = anchors.iter().filter(|a| a.kind != "id").map(|a| a.matched.clone()).collect();
    let name_fragment = |path: &str, s: &str| {
        let v = norm_text(s);
        let long_enough = if v.chars().any(glued_script) { v.chars().count() >= 2 } else { v.chars().count() >= 3 };
        (path.ends_with("title") || path.ends_with("name"))
            && long_enough
            && (anchor_texts.iter().any(|a| contains_value(a, &v))
                || cross_spans.iter().any(|s| contains_value(s, &v) || contains_value(&v, s)))
    };
    let anchor_status: HashSet<i64> = anchors.iter().filter(|a| a.kind == "status").filter_map(|a| a.matched.parse::<i64>().ok()).collect();
    let mut consumed: Vec<String> = Vec::new();
    for p in plans.iter_mut() {
        let plan_fam = relay_type_family(p.get("type").and_then(|v| v.as_str()).unwrap_or(""));
        if let Some(conds) = p.get_mut("conditions").and_then(|c| c.as_array_mut()) {
            conds.retain(|c| {
                let value = c.get("value").cloned().unwrap_or(Value::Null);
                let path = c.get("path").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let explained = plan_fam != target_fam
                    || id_set.contains(cond_value_key(&value).as_str())
                    || value.as_str().map_or(false, |s| anchor_texts.contains(&norm_text(s)) || name_fragment(&path, s))
                    || (path == "data.status" && value.as_i64().map_or(false, |v| anchor_status.contains(&v)));
                if explained {
                    consumed.push(format!("{} {} {}", path, c.get("op").and_then(|v| v.as_str()).unwrap_or(""), logis_schema::json_order::Sorted(&value)));
                }
                !explained
            });
        }
        if let Some(o) = p.as_object_mut() {
            o.insert(
                "relation".to_string(),
                json!({
                    "target_type": target,
                    "anchors": anchors.iter().take(12).map(|a| json!({ "id": docs[a.doc].0, "kind": a.kind, "matched": a.matched, "primary": a.primary })).collect::<Vec<_>>(),
                    "target_ids": targets.iter().map(|&j| docs[j].0.clone()).collect::<Vec<_>>()
                }),
            );
        }
    }
    rep.consumed = consumed.len();
    emit(&format!(
        "[AI-SEARCH] 🧭 [RELATION] 목표 '{}' ({} 머리 규칙, 유형 낱말 {:?}) · 고정점 {}건 {:?} → 목표 문서 {}건을 맨 앞으로 (재회수 {}건). 고정점이 풀어낸 계획 조건 {}건을 뺐습니다: {:?}",
        target,
        if matches!(lang, "ko" | "ja" | "zh-hans") { "끝" } else { "처음" },
        mentions.iter().map(|(_, t)| *t).collect::<Vec<_>>(),
        anchors.len(),
        anchors.iter().take(4).map(|a| format!("{}:{}{}", a.kind, a.matched, if a.primary { "" } else { "(보조)" })).collect::<Vec<_>>(),
        targets.len(),
        rescued,
        consumed.len(),
        consumed.iter().take(6).collect::<Vec<_>>()
    ));
    rep
}

pub struct Anchor {
    doc: usize,
    kind: &'static str,
    matched: String,
    primary: bool,
}

/// Bridges `shipping` (container / B/L / cargMtNo / SSCC / lot) and `commerce` (SKU / GTIN / order / tracking / claim)
/// through `HandlingUnitGraph` for forward quality recalls and reverse customer claim root-cause tracing.
pub async fn cross_mode_lineage_join(
    store: &VectorStore,
    results: &mut Vec<Value>,
    query: &str,
    cc: &str,
    emit: &(dyn Fn(&str) + Send + Sync),
) -> usize {
    let Some(intent) = logis_search::trade_domain::parse_cross_mode_lineage_intent(query) else {
        return 0;
    };
    let filter = if cc.trim().is_empty() {
        "mode IN ('shipping', 'commerce')".to_string()
    } else {
        format!(
            "mode IN ('shipping', 'commerce') AND cc = '{}'",
            cc.trim().replace('\'', "''")
        )
    };
    let rows = match store.fetch_all_scoped_items(Some(filter)).await {
        Ok(r) => r,
        Err(_) => return 0,
    };
    let wants_superseded = wants_superseded_history(query);
    let mut docs: Vec<(String, Value)> = Vec::new();
    let mut modes: HashMap<String, String> = HashMap::new();
    for r in rows {
        if let Ok(v) = serde_json::from_str::<Value>(&r.json_data).map(logis_schema::json_order::sorted) {
            let is_sup = v
                .get("superseded_by")
                .and_then(|x| x.as_str())
                .map_or(false, |s| !s.trim().is_empty());
            let is_ph = is_relay_placeholder(&v)
                || v.get(crate::utils::canonical::LEDGER_KEY)
                    .and_then(|x| x.as_str())
                    .map_or(false, |s| s.trim() == "placeholder");
            if !is_ph && (wants_superseded || !is_sup) {
                modes.insert(r.id.clone(), r.mode.clone());
                docs.push((r.id, v));
            }
        }
    }
    if docs.is_empty() {
        return 0;
    }

    let graph = logis_schema::logistics_domain::HandlingUnitGraph::build(&docs);
    let ids = query_id_tokens(query);
    let mut id_tokens: HashSet<String> = ids.iter().map(|(_, n)| n.clone()).collect();
    for raw_tok in query.split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '[' | ']')) {
        let norm = normalize_entity_key(raw_tok);
        if norm.len() >= 4 && norm.chars().any(|c| c.is_ascii_digit()) {
            id_tokens.insert(norm);
        }
    }

    let mut seeds: Vec<String> = Vec::new();
    let query_norm = norm_text(query);
    for (doc_id, d) in &docs {
        let keys = graph.keys_for(doc_id);
        let key_hit = keys.iter().any(|k| {
            let val = k.split(':').nth(1).unwrap_or("");
            !val.is_empty() && id_tokens.iter().any(|t| val == t || val.contains(t) || t.contains(val))
        });
        let text_hit = ["title", "doc_number", "no", "master_sku", "sku", "lot_batch", "batch_no"]
            .iter()
            .any(|f| {
                let n = norm_text(&text_of(d.get(*f)));
                name_like(&n) && contains_value(&query_norm, &n)
            });
        if key_hit || text_hit {
            seeds.push(doc_id.clone());
        }
    }
    if seeds.is_empty() {
        return 0;
    }

    let traversed = graph.traverse(&seeds, 6);
    let doc_map: HashMap<&str, &Value> = docs.iter().map(|(id, v)| (id.as_str(), v)).collect();
    let top = results
        .iter()
        .filter_map(|r| r.get("score").and_then(|v| v.as_f64()))
        .fold(0.0f64, f64::max)
        .max(1.0);
    let mut pos: HashMap<String, usize> = results
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.get("id").and_then(|v| v.as_str()).map(|s| (s.to_string(), i)))
        .collect();

    let mut touched = 0usize;
    for (idx, (doc_id, hops, path)) in traversed.into_iter().enumerate() {
        if hops == 0 {
            continue;
        }
        let doc_mode = modes.get(&doc_id).map(String::as_str).unwrap_or("");
        let direction_ok = match intent.direction {
            "forward_recall" | "unshipped_inventory" => doc_mode == "commerce",
            "reverse_trace" => doc_mode == "shipping",
            _ => true,
        };
        if !direction_ok {
            continue;
        }
        let Some(d) = doc_map.get(doc_id.as_str()) else {
            continue;
        };
        let bonus = top + 1.5 - (hops as f64) * 0.05 - (idx as f64) * 1e-4;
        if let Some(&r) = pos.get(&doc_id) {
            if let Some(o) = results[r].as_object_mut() {
                if bonus > o.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0) {
                    o.insert("score".to_string(), json!(bonus));
                }
                o.insert("relation".to_string(), json!("cross_mode_lineage"));
                o.insert("lineage_hops".to_string(), json!(hops));
                o.insert("lineage_path".to_string(), json!(path));
            }
        } else {
            let dtype = text_of(d.get("doc_type").or_else(|| d.get("type")));
            pos.insert(doc_id.clone(), results.len());
            results.push(json!({
                "id": doc_id,
                "mode": doc_mode,
                "text": logis_schema::json_order::to_string_sorted(d),
                "score": bonus,
                "context_type": dtype,
                "doc_type": dtype,
                "relation": "cross_mode_lineage",
                "lineage_hops": hops,
                "lineage_path": path,
            }));
        }
        touched += 1;
    }

    if touched > 0 {
        emit(&format!(
            "[AI-SEARCH] 🌐 [CROSS-MODE LINEAGE] intent={:?} seeds={} → shipping↔commerce 계보 연결 {}건",
            intent,
            seeds.len(),
            touched
        ));
    }
    touched
}
