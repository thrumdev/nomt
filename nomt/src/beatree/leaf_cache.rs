//! The leaf cache stores recently accessed leaf nodes.

use crate::{
    beatree::{allocator::PageNumber, leaf::node::LeafNode},
    io::PAGE_SIZE,
    metrics::{Metric, Metrics},
};
use lru::LruCache;
use parking_lot::{Mutex, MutexGuard};
use std::{collections::hash_map::RandomState, hash::BuildHasher, sync::Arc};

/// A cache for leaf nodes.
///
/// This i cheap to clone.
#[derive(Clone)]
pub struct LeafCache {
    inner: Arc<Shared>,
}

impl LeafCache {
    /// Create a new cache with the given number of shards and the maximum number of items
    /// to hold. `shards` must be non-zero.
    pub fn new(shards: usize, leaf_cache_size: usize, metrics: Metrics) -> Self {
        let max_items = (leaf_cache_size * 1024 * 1024) / PAGE_SIZE;
        let items_per_shard = max_items / shards;
        LeafCache {
            inner: Arc::new(Shared {
                shards: (0..shards)
                    .map(|_| Shard {
                        cache: LruCache::unbounded(),
                        max_items: items_per_shard,
                    })
                    .map(Mutex::new)
                    .collect::<Vec<_>>(),
                shard_assigner: RandomState::new(),
                metrics,
            }),
        }
    }

    /// Get a cache entry, updating the LRU state.
    pub fn get(&self, page_number: PageNumber) -> Option<Arc<LeafNode>> {
        let leaf = self
            .inner
            .shard_for(page_number)
            .cache
            .get(&page_number)
            .cloned();

        self.inner.metrics.count(Metric::LeafCacheRequests);
        if leaf.is_none() {
            self.inner.metrics.count(Metric::LeafCacheMisses);
        }
        leaf
    }

    /// The maximum number of leaves the cache holds.
    pub fn capacity(&self) -> usize {
        self.inner
            .shards
            .iter()
            .map(|shard| shard.lock().max_items)
            .sum()
    }

    /// Insert a cache entry. This does not evict anything.
    pub fn insert(&self, page_number: PageNumber, node: Arc<LeafNode>) {
        let mut shard = self.inner.shard_for(page_number);

        shard.cache.put(page_number, node);
    }

    /// Remove a superseded page. Existing readers can still reload it from disk.
    pub(super) fn remove(&self, page_number: PageNumber) {
        self.inner.shard_for(page_number).cache.pop(&page_number);
    }

    /// Evict all excess items from the cache.
    pub fn evict(&self) {
        for shard in &self.inner.shards {
            let mut shard = shard.lock();
            while shard.cache.len() > shard.max_items {
                let _ = shard.cache.pop_lru();
            }
        }
    }
}

struct Shared {
    shards: Vec<Mutex<Shard>>,
    shard_assigner: RandomState,
    metrics: Metrics,
}

impl Shared {
    fn shard_for(&self, page_number: PageNumber) -> MutexGuard<'_, Shard> {
        self.shards[self.shard_index_for(page_number)].lock()
    }

    fn shard_index_for(&self, page_number: PageNumber) -> usize {
        (self.shard_assigner.hash_one(page_number.0) as usize) % self.shards.len()
    }
}

struct Shard {
    cache: LruCache<PageNumber, Arc<LeafNode>>,
    max_items: usize,
}
