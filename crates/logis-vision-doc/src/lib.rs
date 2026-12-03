//! Unified `google/embeddinggemma-2` (768d) document vision crate for `logis-center`:
//! Slot V dense patch scan (`gemma_dense_patch_head` / Option A probe), trade form heatmaps,
//! 2-stage document classification, legibility maps, crop planning (NMS), value grounding,
//! layout cache, GM2P phrase cache, and Tier 1 trade facades (`facade`).

pub mod doc_vision;
pub mod facade;
