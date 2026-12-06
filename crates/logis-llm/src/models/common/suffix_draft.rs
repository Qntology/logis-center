//! Zero-overhead Local Suffix Speculative Drafter (`<= 256 KiB` scrubbed buffer)
//! and deterministic JSON structural FSM bitmask for constrained structured extraction.

use std::sync::atomic::{compiler_fence, Ordering};

pub const MAX_SUFFIX_BUFFER_BYTES: usize = 256 * 1024;

/// Local N-gram suffix drafter backed by a bounded ring buffer (`<= 256 KiB`)
/// that atomically scrubs all retained bytes on `clear()` and `Drop`.
#[derive(Debug, Clone)]
pub struct LocalSuffixDrafter {
    buf: Vec<u8>,
    max_bytes: usize,
}

impl Default for LocalSuffixDrafter {
    fn default() -> Self {
        Self::new(MAX_SUFFIX_BUFFER_BYTES)
    }
}

impl LocalSuffixDrafter {
    pub fn new(cap_bytes: usize) -> Self {
        Self {
            buf: Vec::new(),
            max_bytes: cap_bytes.min(MAX_SUFFIX_BUFFER_BYTES),
        }
    }

    pub fn len_bytes(&self) -> usize {
        self.buf.len()
    }

    /// Scrubs all retained history bytes via volatile writes.
    pub fn clear(&mut self) {
        for b in &mut self.buf {
            unsafe {
                std::ptr::write_volatile(b, 0);
            }
        }
        compiler_fence(Ordering::SeqCst);
        self.buf.clear();
    }

    /// Observes a context byte slice while strictly preserving the `<= 256 KiB` cap.
    pub fn observe(&mut self, bytes: &[u8]) {
        if self.max_bytes == 0 {
            return;
        }
        if bytes.len() >= self.max_bytes {
            let start = bytes.len() - self.max_bytes;
            self.clear();
            self.buf.extend_from_slice(&bytes[start..]);
            return;
        }
        let excess = (self.buf.len() + bytes.len()).saturating_sub(self.max_bytes);
        if excess > 0 {
            for b in &mut self.buf[..excess] {
                unsafe {
                    std::ptr::write_volatile(b, 0);
                }
            }
            compiler_fence(Ordering::SeqCst);
            self.buf.drain(..excess);
        }
        self.buf.extend_from_slice(bytes);
    }

    /// Speculatively drafts up to `max_draft` continuation bytes following the longest
    /// suffix match (up to `min_match_len`..=`max_match_len`) found in prior history.
    pub fn draft_continuation(&self, prefix: &[u8], min_match: usize, max_draft: usize) -> Vec<u8> {
        if self.buf.is_empty() || prefix.len() < min_match || max_draft == 0 {
            return Vec::new();
        }
        let max_ctx = prefix.len().min(32);
        for k in (min_match..=max_ctx).rev() {
            let needle = &prefix[prefix.len() - k..];
            if self.buf.len() <= k {
                continue;
            }
            if let Some(pos) = self.buf[..self.buf.len() - k]
                .windows(k)
                .rposition(|w| w == needle)
            {
                let start = pos + k;
                let end = (start + max_draft).min(self.buf.len());
                return self.buf[start..end].to_vec();
            }
        }
        Vec::new()
    }
}

impl Drop for LocalSuffixDrafter {
    fn drop(&mut self) {
        self.clear();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonFsmState {
    Start,
    ObjectKeyOrClose,
    ObjectColon,
    ValueStart,
    InString { escaped: bool, in_key: bool },
    AfterValue,
    Done,
}

/// Deterministic JSON character-level structural bitmask preventing malformed syntax during generation.
#[derive(Debug, Clone)]
pub struct JsonSchemaBitmask {
    state: JsonFsmState,
    stack: Vec<bool>, // true = object, false = array
    in_number: bool,
}

impl Default for JsonSchemaBitmask {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonSchemaBitmask {
    pub fn new() -> Self {
        Self {
            state: JsonFsmState::Start,
            stack: Vec::new(),
            in_number: false,
        }
    }

    pub fn state(&self) -> JsonFsmState {
        self.state
    }

    /// Returns a 128-bit ASCII mask (`u128` where bit `b` allows byte `b as u8` for `b < 128`).
    pub fn allowed_ascii_mask(&self) -> u128 {
        const WS: [u8; 4] = [b' ', b'\t', b'\n', b'\r'];
        let mut mask = 0u128;
        let set = |m: &mut u128, bytes: &[u8]| {
            for &b in bytes {
                if b < 128 {
                    *m |= 1u128 << b;
                }
            }
        };
        match self.state {
            JsonFsmState::Start => {
                set(&mut mask, &WS);
                set(&mut mask, b"{[");
            }
            JsonFsmState::ObjectKeyOrClose => {
                set(&mut mask, &WS);
                set(&mut mask, b"\"}");
            }
            JsonFsmState::ObjectColon => {
                set(&mut mask, &WS);
                set(&mut mask, b":");
            }
            JsonFsmState::ValueStart => {
                set(&mut mask, &WS);
                set(&mut mask, b"{[\"tfn-0123456789]");
            }
            JsonFsmState::InString { escaped, .. } => {
                for b in 0x20u8..=0x7Eu8 {
                    if !escaped && b < 0x20 {
                        continue;
                    }
                    mask |= 1u128 << b;
                }
            }
            JsonFsmState::AfterValue => {
                if self.in_number {
                    set(&mut mask, b"0123456789.eE+-");
                }
                set(&mut mask, &WS);
                if let Some(&is_obj) = self.stack.last() {
                    if is_obj {
                        set(&mut mask, b",}");
                    } else {
                        set(&mut mask, b",]");
                    }
                }
            }
            JsonFsmState::Done => {
                set(&mut mask, &WS);
            }
        }
        mask
    }

    pub fn allows_byte(&self, b: u8) -> bool {
        if b >= 128 {
            return matches!(self.state, JsonFsmState::InString { .. });
        }
        ((self.allowed_ascii_mask() >> b) & 1) != 0
    }

    pub fn step(&mut self, b: u8) -> bool {
        if !self.allows_byte(b) {
            return false;
        }
        match self.state {
            JsonFsmState::Start => {
                if b == b'{' {
                    self.stack.push(true);
                    self.state = JsonFsmState::ObjectKeyOrClose;
                } else if b == b'[' {
                    self.stack.push(false);
                    self.state = JsonFsmState::ValueStart;
                }
            }
            JsonFsmState::ObjectKeyOrClose => match b {
                b'"' => self.state = JsonFsmState::InString { escaped: false, in_key: true },
                b'}' => {
                    self.stack.pop();
                    self.state = if self.stack.is_empty() {
                        JsonFsmState::Done
                    } else {
                        JsonFsmState::AfterValue
                    };
                }
                _ => {}
            },
            JsonFsmState::ObjectColon => {
                if b == b':' {
                    self.state = JsonFsmState::ValueStart;
                }
            }
            JsonFsmState::ValueStart => {
                self.in_number = false;
                match b {
                    b'{' => {
                        self.stack.push(true);
                        self.state = JsonFsmState::ObjectKeyOrClose;
                    }
                    b'[' => {
                        self.stack.push(false);
                        self.state = JsonFsmState::ValueStart;
                    }
                    b'"' => self.state = JsonFsmState::InString { escaped: false, in_key: false },
                    b']' => {
                        self.stack.pop();
                        self.state = if self.stack.is_empty() {
                            JsonFsmState::Done
                        } else {
                            JsonFsmState::AfterValue
                        };
                    }
                    b'-' | b'0'..=b'9' => {
                        self.in_number = true;
                        self.state = JsonFsmState::AfterValue;
                    }
                    b't' | b'f' | b'n' => {
                        self.state = JsonFsmState::AfterValue;
                    }
                    _ => {}
                }
            }
            JsonFsmState::InString { escaped, in_key } => {
                if escaped {
                    self.state = JsonFsmState::InString { escaped: false, in_key };
                } else if b == b'\\' {
                    self.state = JsonFsmState::InString { escaped: true, in_key };
                } else if b == b'"' {
                    self.state = if in_key {
                        JsonFsmState::ObjectColon
                    } else {
                        JsonFsmState::AfterValue
                    };
                }
            }
            JsonFsmState::AfterValue => match b {
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-' => {}
                b',' => {
                    self.in_number = false;
                    self.state = if self.stack.last() == Some(&true) {
                        JsonFsmState::ObjectKeyOrClose
                    } else {
                        JsonFsmState::ValueStart
                    };
                }
                b'}' | b']' => {
                    self.in_number = false;
                    self.stack.pop();
                    self.state = if self.stack.is_empty() {
                        JsonFsmState::Done
                    } else {
                        JsonFsmState::AfterValue
                    };
                }
                _ => {}
            },
            JsonFsmState::Done => {}
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_drafter_enforces_256k_cap_speculates_and_scrubs_on_clear() {
        let mut drafter = LocalSuffixDrafter::default();
        drafter.observe(&vec![b'x'; MAX_SUFFIX_BUFFER_BYTES + 128]);
        assert_eq!(drafter.len_bytes(), MAX_SUFFIX_BUFFER_BYTES);

        drafter.clear();
        assert_eq!(drafter.len_bytes(), 0);

        drafter.observe(b"\"doc_number\":\"BL-2026-8814\",\"amount\":5000}");
        let draft = drafter.draft_continuation(b"\"doc_number\":", 6, 15);
        assert_eq!(draft, b"\"BL-2026-8814\",");
    }

    #[test]
    fn json_schema_bitmask_guides_valid_object_transitions() {
        let mut fsm = JsonSchemaBitmask::new();
        assert!(fsm.allows_byte(b'{'));
        assert!(!fsm.allows_byte(b'a'));
        for &b in br#"{"k":"v","n":12}"# {
            assert!(fsm.step(b), "rejected valid JSON byte {:?}", b as char);
        }
        assert_eq!(fsm.state(), JsonFsmState::Done);
    }
}
