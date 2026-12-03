//! Shared embedding space contract (`embeddinggemma-2`, 768d) aligned to `logis_schema::embed_space::EMBED_DIM`.

use crate::jsv::V;

/// Unified local + edge vector dimensionality (`768`).
pub const LOCAL_EMBED_DIM: usize = logis_schema::embed_space::EMBED_DIM;

/// Cloudflare Workers AI model identifier for `embeddinggemma-2`.
pub const WORKERS_AI_EMBED_MODEL: &str = "@cf/google/embeddinggemma-2";

/// DeepInfra OpenAI-compatible model identifier for `embeddinggemma-2`.
pub const DEEPINFRA_EMBED_MODEL: &str = "google/embeddinggemma-2";

/// Returns `true` when `model` names a supported EmbeddingGemma family endpoint.
pub fn is_embedding_model(model: &str) -> bool {
    model.contains("embeddinggemma-2") || model.contains("embeddinggemma-300m")
}

/// Formats an asymmetric search query prompt for `embeddinggemma-2`.
pub fn format_embed_query(text: &str) -> String {
    format!("task: search result | query: {}", text.trim())
}

/// Formats an asymmetric document chunk prompt for `embeddinggemma-2`.
pub fn format_embed_document(title: Option<&str>, body: &str) -> String {
    let t = title.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("none");
    format!("title: {} | text: {}", t, body.trim())
}

/// Validates and aligns an incoming JSON numeric vector `V` to [`LOCAL_EMBED_DIM`] (`768`).
///
/// - Rejects non-arrays, arrays shorter than `768`, non-numeric or non-finite values in the
///   leading `768` entries, and zero-norm vectors.
/// - Exact `768`-element finite non-zero arrays are returned unchanged.
/// - Arrays longer than `768` (e.g., full Matryoshka worker outputs) are truncated to the
///   leading `768` dimensions and L2-renormalized in `f64`.
pub fn align_vector_to_local_dim(raw: &V) -> Option<V> {
    let V::Arr(arr) = raw else {
        return None;
    };
    let guard = arr.borrow();
    let len = guard.len();
    if len < LOCAL_EMBED_DIM {
        return None;
    }
    let mut vals = Vec::with_capacity(LOCAL_EMBED_DIM);
    let mut sum_sq: f64 = 0.0;
    for elem in guard.iter().take(LOCAL_EMBED_DIM) {
        let V::Num(x) = elem else {
            return None;
        };
        if !x.is_finite() {
            return None;
        }
        sum_sq += x * x;
        vals.push(*x);
    }
    if sum_sq <= 0.0 || !sum_sq.is_finite() {
        return None;
    }
    if len == LOCAL_EMBED_DIM {
        drop(guard);
        return Some(raw.clone());
    }
    let inv_norm = sum_sq.sqrt().recip();
    let out: Vec<V> = vals.into_iter().map(|x| V::Num(x * inv_norm)).collect();
    Some(V::from(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_vec(dim: usize, hot_idx: usize) -> V {
        let mut v = vec![V::Num(0.0); dim];
        v[hot_idx] = V::Num(1.0);
        V::from(v)
    }

    #[test]
    fn exact_768d_passes_through_and_384d_is_rejected() {
        assert_eq!(LOCAL_EMBED_DIM, 768);
        let ok = unit_vec(768, 42);
        let aligned = align_vector_to_local_dim(&ok).expect("768d valid unit vector must pass");
        assert_eq!(aligned, ok);

        let too_short = unit_vec(384, 0);
        assert!(align_vector_to_local_dim(&too_short).is_none());
        assert!(align_vector_to_local_dim(&V::Null).is_none());
        assert!(align_vector_to_local_dim(&V::Undef).is_none());
    }

    #[test]
    fn wider_vector_truncates_via_mrl_and_renormalizes_to_unit_l2() {
        let mut raw = Vec::with_capacity(1536);
        for i in 0..1536 {
            raw.push(V::Num(if i < 768 { 2.0 } else { 5.0 }));
        }
        let aligned = align_vector_to_local_dim(&V::from(raw)).expect("1536d must truncate to 768d");
        let V::Arr(arr) = aligned else { panic!("expected array") };
        let borrowed = arr.borrow();
        assert_eq!(borrowed.len(), 768);
        let sq_sum: f64 = borrowed
            .iter()
            .map(|e| match e {
                V::Num(x) => x * x,
                _ => panic!("expected numeric"),
            })
            .sum();
        assert!((sq_sum - 1.0).abs() < 1e-9, "truncated slice must be L2 unit normalized: {sq_sum}");
    }

    #[test]
    fn non_finite_non_numeric_and_zero_vectors_are_rejected() {
        let zeros = V::from(vec![V::Num(0.0); 768]);
        assert!(align_vector_to_local_dim(&zeros).is_none());

        let mut with_nan = vec![V::Num(1.0); 768];
        with_nan[100] = V::Num(f64::NAN);
        assert!(align_vector_to_local_dim(&V::from(with_nan)).is_none());

        let mut with_inf = vec![V::Num(1.0); 768];
        with_inf[5] = V::Num(f64::INFINITY);
        assert!(align_vector_to_local_dim(&V::from(with_inf)).is_none());

        let mut with_str = vec![V::Num(1.0); 768];
        with_str[0] = V::Str("0.1".to_string());
        assert!(align_vector_to_local_dim(&V::from(with_str)).is_none());
    }

    #[test]
    fn prompt_formatting_and_model_matching_follow_gemma2_spec() {
        assert_eq!(
            format_embed_query("  BL-2026-001  "),
            "task: search result | query: BL-2026-001"
        );
        assert_eq!(
            format_embed_document(None, "  Commercial Invoice  "),
            "title: none | text: Commercial Invoice"
        );
        assert_eq!(
            format_embed_document(Some("CI"), "Line item"),
            "title: CI | text: Line item"
        );
        assert!(is_embedding_model("@cf/google/embeddinggemma-2"));
        assert!(is_embedding_model("google/embeddinggemma-2"));
        assert!(is_embedding_model("google/embeddinggemma-300m"));
        assert!(!is_embedding_model("Qwen/Qwen3-4B"));
    }
}
