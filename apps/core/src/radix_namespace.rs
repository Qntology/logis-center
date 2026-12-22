//! Tenant/grade-salted Radix prefix namespace for shared inference workers.

use premium_discount_schema::N2sfGrade;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RadixNamespace {
    pub team_ns: String,
    pub grade: N2sfGrade,
    pub lang_route: String,
    pub schema: String,
}

impl RadixNamespace {
    pub fn cache_key(&self, schema_prefix: &str) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"radix-team-ns-v1\0");
        for part in [
            self.team_ns.as_bytes(),
            &[self.grade.rank()],
            self.lang_route.as_bytes(),
            self.schema.as_bytes(),
            schema_prefix.as_bytes(),
        ] {
            hasher.update((part.len() as u64).to_be_bytes());
            hasher.update(part);
        }
        hasher.finalize().into()
    }
}

#[derive(Debug, Default)]
pub struct NamespacedRadixCache {
    entries: BTreeMap<[u8; 32], Vec<u8>>,
}

impl NamespacedRadixCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn put(&mut self, namespace: &RadixNamespace, schema_prefix: &str, value: Vec<u8>) {
        self.entries
            .insert(namespace.cache_key(schema_prefix), value);
    }

    pub fn get(&self, namespace: &RadixNamespace, schema_prefix: &str) -> Option<&[u8]> {
        self.entries
            .get(&namespace.cache_key(schema_prefix))
            .map(Vec::as_slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn namespace(team: &str, grade: N2sfGrade) -> RadixNamespace {
        RadixNamespace {
            team_ns: team.into(),
            grade,
            lang_route: "ko".into(),
            schema: "bill_of_lading".into(),
        }
    }

    #[test]
    fn same_namespace_hits_but_team_and_grade_never_cross_hit() {
        let ns = namespace("team-a", N2sfGrade::Sensitive);
        let mut cache = NamespacedRadixCache::new();
        cache.put(&ns, "immutable-schema-prefix", b"kv".to_vec());
        assert_eq!(cache.get(&ns, "immutable-schema-prefix"), Some(&b"kv"[..]));
        assert!(cache
            .get(&namespace("team-b", N2sfGrade::Sensitive), "immutable-schema-prefix")
            .is_none());
        assert!(cache
            .get(&namespace("team-a", N2sfGrade::Open), "immutable-schema-prefix")
            .is_none());
        assert!(cache
            .get(&namespace("team-a", N2sfGrade::Classified), "immutable-schema-prefix")
            .is_none());
    }
}