//! Session-pinned LayerIndex cohort batching.
//!
//! `IndexUpdate` events are applied to an in-memory cohort and flushed in groups
//! instead of rewriting the whole layer JSON for every KV block.

use super::generate::{LayerBlockInfo, LayerIndex};
use std::collections::BTreeMap;

pub const INDEX_COHORT_BLOCKS: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingIndex {
    pub kv_name: String,
    pub layer_idx: usize,
    pub index: LayerIndex,
}

#[derive(Debug, Clone)]
pub struct LayerIndexCohort {
    pending: BTreeMap<(String, usize), LayerIndex>,
    updates: usize,
    threshold: usize,
}

impl Default for LayerIndexCohort {
    fn default() -> Self {
        Self::new(INDEX_COHORT_BLOCKS)
    }
}

impl LayerIndexCohort {
    pub fn new(threshold: usize) -> Self {
        Self {
            pending: BTreeMap::new(),
            updates: 0,
            threshold: threshold.max(1),
        }
    }

    pub fn pending_updates(&self) -> usize {
        self.updates
    }

    pub fn pending_layers(&self) -> usize {
        self.pending.len()
    }

    /// Applies one block update. `load` is called only for a layer that is not
    /// already pinned in the cohort.
    pub fn apply<F>(
        &mut self,
        kv_name: String,
        layer_idx: usize,
        offset: usize,
        len: usize,
        file_name: String,
        load: F,
    ) -> Option<Vec<PendingIndex>>
    where
        F: FnOnce() -> LayerIndex,
    {
        let key = (kv_name.clone(), layer_idx);
        let index = self.pending.entry(key).or_insert_with(load);
        if !index.blocks.iter().any(|b| b.offset == offset) {
            index.blocks.push(LayerBlockInfo {
                offset,
                len,
                file: file_name,
            });
            index.blocks.sort_by_key(|b| b.offset);
            index.total_tokens = index.blocks.iter().map(|b| b.len).sum();
            self.updates += 1;
        }
        if self.updates >= self.threshold {
            Some(self.flush())
        } else {
            None
        }
    }

    pub fn flush(&mut self) -> Vec<PendingIndex> {
        self.updates = 0;
        std::mem::take(&mut self.pending)
            .into_iter()
            .map(|((kv_name, layer_idx), index)| PendingIndex {
                kv_name,
                layer_idx,
                index,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_index(layer_idx: usize) -> LayerIndex {
        LayerIndex {
            layer_idx,
            total_tokens: 0,
            blocks: Vec::new(),
        }
    }

    #[test]
    fn cohort_flushes_256_updates_in_at_most_100_layer_writes() {
        let mut cohort = LayerIndexCohort::default();
        let mut layer_writes = 0usize;
        let mut flushes = 0usize;
        for block in 0..256usize {
            let layer = block % 6;
            if let Some(batch) = cohort.apply(
                "session".into(),
                layer,
                block,
                4,
                format!("b{block}/l{layer}.st"),
                || empty_index(layer),
            ) {
                layer_writes += batch.len();
                flushes += 1;
            }
        }
        let tail = cohort.flush();
        if !tail.is_empty() {
            layer_writes += tail.len();
            flushes += 1;
        }
        assert_eq!(flushes, 16);
        assert!(layer_writes <= 100, "layer_writes={layer_writes}");
    }

    #[test]
    fn duplicate_offsets_are_idempotent_and_flush_is_ordered() {
        let mut cohort = LayerIndexCohort::new(100);
        for _ in 0..2 {
            cohort.apply("s".into(), 2, 7, 4, "b7/l2.st".into(), || empty_index(2));
        }
        cohort.apply("s".into(), 1, 3, 4, "b3/l1.st".into(), || empty_index(1));
        let batch = cohort.flush();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].layer_idx, 1);
        assert_eq!(batch[1].layer_idx, 2);
        assert_eq!(batch[1].index.blocks.len(), 1);
        assert_eq!(batch[1].index.total_tokens, 4);
    }
}