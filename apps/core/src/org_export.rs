//! Logistics-specific deterministic guard in front of the OrgXSD export policy.

use premium_discount_schema::{
    evaluate_org_export, OrgExportContext, OrgExportDecision, N2sfGrade,
};
use std::collections::BTreeMap;

pub const FORBIDDEN_FIELDS: &[&str] = &[
    "supply_price",
    "lc_secret",
    "private_key",
    "seed_phrase",
    "bcc",
    "text_hash",
    "password",
    "credential",
];

pub fn deterministic_field_guard(fields: &BTreeMap<String, String>) -> bool {
    !fields.keys().any(|key| {
        let normalized = key.trim().to_ascii_lowercase();
        FORBIDDEN_FIELDS
            .iter()
            .any(|forbidden| normalized == *forbidden || normalized.ends_with(&format!(".{forbidden}")))
    }) && !fields.values().any(|value| {
        let lower = value.to_ascii_lowercase();
        lower.contains("-----begin private key-----")
            || lower.contains("seed_phrase")
            || lower.contains("password=")
    })
}

pub fn evaluate_logistics_export(
    fields: &BTreeMap<String, String>,
    mut ctx: OrgExportContext,
) -> OrgExportDecision {
    if !deterministic_field_guard(fields) {
        ctx.deterministic_guard_passed = false;
    }
    evaluate_org_export(&ctx)
}

pub fn allowed_logistics_fields() -> BTreeMap<String, String> {
    [
        ("hs_code", "850760"),
        ("gross_weight_kg", "1200"),
        ("incoterms", "FOB"),
        ("port_of_loading", "KRPUS"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> OrgExportContext {
        OrgExportContext {
            source: N2sfGrade::Sensitive,
            target: N2sfGrade::Open,
            declassification_approved: true,
            cdr_sanitized: true,
            deterministic_guard_passed: true,
            cohort_size: 15,
            dp_applied: true,
            covert_channel_found: false,
        }
    }

    #[test]
    fn allowed_fields_pass_and_forbidden_fields_override_semantic_approval() {
        let allowed = allowed_logistics_fields();
        assert!(deterministic_field_guard(&allowed));
        assert_eq!(
            evaluate_logistics_export(&allowed, ctx()),
            OrgExportDecision::Allow
        );
        let mut forbidden = allowed;
        forbidden.insert("supply_price".into(), "120000".into());
        assert_eq!(
            evaluate_logistics_export(&forbidden, ctx()),
            OrgExportDecision::BlockDeterministicGuard
        );
    }

    #[test]
    fn classified_logistics_never_exports() {
        let mut ctx = ctx();
        ctx.source = N2sfGrade::Classified;
        assert_eq!(
            evaluate_logistics_export(&allowed_logistics_fields(), ctx),
            OrgExportDecision::BlockClassifiedExport
        );
    }
}