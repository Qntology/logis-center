//! Team-scoped deterministic HMAC pseudonyms for trade/commerce entities.
//!
//! Internal Entity Key v5 values remain the join keys. External pseudonyms are
//! separate 128-bit HMAC tags, so the same entity can be correlated inside a
//! team epoch without exposing the raw number or making a short token the
//! system of record.

use hmac::{Hmac, Mac};
use logis_bias::entity::normalize_entity_key;
use sha2::Sha256;
use std::collections::BTreeMap;
use zeroize::{Zeroize, ZeroizeOnDrop};

type HmacSha256 = Hmac<Sha256>;

pub const PSEUDONYM_TAG_BYTES: usize = 16;
pub const PSEUDONYM_HEX_CHARS: usize = PSEUDONYM_TAG_BYTES * 2;

#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct TeamPseudonymVault {
    team_id: String,
    epoch: u64,
    key: [u8; 32],
}

impl std::fmt::Debug for TeamPseudonymVault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TeamPseudonymVault")
            .field("team_id", &self.team_id)
            .field("epoch", &self.epoch)
            .field("key", &"[REDACTED]")
            .finish()
    }
}

impl TeamPseudonymVault {
    pub fn new(team_id: impl Into<String>, epoch: u64, key: [u8; 32]) -> Self {
        Self {
            team_id: team_id.into(),
            epoch,
            key,
        }
    }

    pub fn team_id(&self) -> &str {
        &self.team_id
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn tag(&self, type_: &str, raw_value: &str) -> [u8; PSEUDONYM_TAG_BYTES] {
        let normalized = normalize_entity_key(raw_value);
        let mut mac = HmacSha256::new_from_slice(&self.key).expect("HMAC accepts any key length");
        mac.update(b"org-xsd-pseudonym-v1\0");
        mac.update(self.team_id.as_bytes());
        mac.update(&[0]);
        mac.update(&self.epoch.to_be_bytes());
        mac.update(&[0]);
        mac.update(type_.trim().to_ascii_uppercase().as_bytes());
        mac.update(&[0]);
        mac.update(normalized.as_bytes());
        let digest = mac.finalize().into_bytes();
        let mut tag = [0u8; PSEUDONYM_TAG_BYTES];
        tag.copy_from_slice(&digest[..PSEUDONYM_TAG_BYTES]);
        tag
    }

    pub fn pseudonym(&self, type_: &str, raw_value: &str) -> String {
        let tag = self.tag(type_, raw_value);
        let mut hex = String::with_capacity(PSEUDONYM_HEX_CHARS);
        for byte in tag {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{byte:02X}");
        }
        format!(
            "[{}_{}]",
            type_.trim().to_ascii_uppercase(),
            hex
        )
    }

    /// Existing internal join key, unchanged for backward compatibility.
    pub fn internal_index(&self, type_: &str, raw_value: &str) -> u32 {
        logis_bias::entity::entity_index(type_, &self.team_id, raw_value)
    }

    pub fn internal_id(&self, type_: &str, raw_value: &str) -> String {
        logis_bias::entity::entity_id(&self.team_id, self.internal_index(type_, raw_value))
    }

    pub fn rotate(&self, new_epoch: u64, new_key: [u8; 32]) -> Self {
        Self::new(self.team_id.clone(), new_epoch, new_key)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenAllocationError {
    TooShort,
    Collision { token: String, existing: String },
}

/// Collision-detecting registry for optional short display tokens. Full
/// 128-bit pseudonyms do not require this registry.
#[derive(Debug, Default)]
pub struct ShortTokenRegistry {
    entries: BTreeMap<String, String>,
}

impl ShortTokenRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn allocate(
        &mut self,
        vault: &TeamPseudonymVault,
        type_: &str,
        raw_value: &str,
        hex_chars: usize,
    ) -> Result<String, TokenAllocationError> {
        if !(4..=PSEUDONYM_HEX_CHARS).contains(&hex_chars) {
            return Err(TokenAllocationError::TooShort);
        }
        let tag = vault.tag(type_, raw_value);
        let mut hex = String::with_capacity(PSEUDONYM_HEX_CHARS);
        for byte in tag {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{byte:02X}");
        }
        let token = format!(
            "[{}_{}]",
            type_.trim().to_ascii_uppercase(),
            &hex[..hex_chars]
        );
        let normalized = normalize_entity_key(raw_value);
        if let Some(existing) = self.entries.get(&token) {
            if existing != &normalized {
                return Err(TokenAllocationError::Collision {
                    token,
                    existing: existing.clone(),
                });
            }
        }
        self.entries.insert(token.clone(), normalized);
        Ok(token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vault(team: &str, epoch: u64) -> TeamPseudonymVault {
        TeamPseudonymVault::new(team, epoch, [7u8; 32])
    }

    #[test]
    fn same_entity_variants_get_same_128_bit_token() {
        let v = vault("team-a", 3);
        let a = v.pseudonym("CNTR", " msku 9081234 ");
        let b = v.pseudonym("CNTR", "MSKU-9081234");
        assert_eq!(a, b);
        assert!(a.starts_with("[CNTR_"));
        let hex = a.trim_start_matches("[CNTR_").trim_end_matches(']');
        assert_eq!(hex.len(), PSEUDONYM_HEX_CHARS);
        assert!(hex.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_eq!(v.internal_index("CNTR", " msku 9081234 "), v.internal_index("CNTR", "MSKU-9081234"));
    }

    #[test]
    fn team_and_epoch_rotation_break_linkability() {
        let v = vault("team-a", 3);
        let same_team_other_epoch = v.rotate(4, [7u8; 32]);
        let other_team = vault("team-b", 3);
        assert_ne!(v.pseudonym("BL", "HBL-1"), same_team_other_epoch.pseudonym("BL", "HBL-1"));
        assert_ne!(v.pseudonym("BL", "HBL-1"), other_team.pseudonym("BL", "HBL-1"));
    }

    #[test]
    fn short_tokens_require_collision_detection() {
        let v = vault("team-a", 1);
        let mut registry = ShortTokenRegistry::new();
        let mut saw_collision = false;
        for i in 0..256 {
            let value = format!("MSKU{i:07}");
            match registry.allocate(&v, "CNTR", &value, 4) {
                Ok(_) => {}
                Err(TokenAllocationError::Collision { .. }) => {
                    saw_collision = true;
                    break;
                }
                Err(other) => panic!("unexpected error: {other:?}"),
            }
        }
        assert!(saw_collision, "4 hex digits must not be treated as collision-free");
        assert!(registry.allocate(&v, "CNTR", "X", 3).is_err());
    }

    #[test]
    fn vault_debug_never_prints_key_material() {
        let debug = format!("{:?}", vault("team-a", 1));
        assert!(!debug.contains("0707"));
        assert!(debug.contains("REDACTED"));
    }
}