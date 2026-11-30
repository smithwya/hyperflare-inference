/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Immutable terminal prefix metadata with explicit GPU readiness and retirement.

mod hash;

use std::collections::{BTreeMap, BTreeSet, HashMap};
#[cfg(test)]
use std::collections::HashSet;

use crate::Result;
pub use flare_selene::{CheckpointId, PageId};
pub use hash::{ConditioningEvent, PrefixHistory, PrefixKey, HASH_BLOCK_TOKENS};

trait BitIndex: Copy {
    fn bit_index(self) -> usize;
}

impl BitIndex for PageId {
    fn bit_index(self) -> usize {
        self.0 as usize
    }
}

impl BitIndex for SnapshotId {
    fn bit_index(self) -> usize {
        self.0 as usize
    }
}

/// Dense `u64`-word bitset for bounded non-negative resource identifiers.
#[derive(Clone, Debug, PartialEq, Eq)]
struct IdBitSet<I> {
    words: Vec<u64>,
    len: usize,
    marker: std::marker::PhantomData<I>,
}

impl<I> Default for IdBitSet<I> {
    fn default() -> Self {
        Self {
            words: Vec::new(),
            len: 0,
            marker: std::marker::PhantomData,
        }
    }
}

impl<I: BitIndex> IdBitSet<I> {
    fn len(&self) -> usize {
        self.len
    }

    fn contains(&self, id: &I) -> bool {
        let index = id.bit_index();
        self.words
            .get(index / 64)
            .is_some_and(|word| (*word & (1u64 << (index % 64))) != 0)
    }

    fn insert(&mut self, id: I) -> bool {
        let index = id.bit_index();
        let word = index / 64;
        let mask = 1u64 << (index % 64);
        if word >= self.words.len() {
            self.words.resize(word + 1, 0);
        }
        let slot = &mut self.words[word];
        if (*slot & mask) != 0 {
            return false;
        }
        *slot |= mask;
        self.len += 1;
        true
    }

    fn remove(&mut self, id: &I) -> bool {
        let index = id.bit_index();
        let word = index / 64;
        let mask = 1u64 << (index % 64);
        let Some(slot) = self.words.get_mut(word) else {
            return false;
        };
        if (*slot & mask) == 0 {
            return false;
        }
        *slot &= !mask;
        self.len -= 1;
        while self.words.last() == Some(&0) {
            self.words.pop();
        }
        true
    }
}

#[cfg(test)]
impl<I: BitIndex + Eq + std::hash::Hash> PartialEq<IdBitSet<I>> for HashSet<I> {
    fn eq(&self, other: &IdBitSet<I>) -> bool {
        self.len() == other.len() && self.iter().all(|id| other.contains(id))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SnapshotId(pub u32);

/// Completion on one ordered timeline covering every relevant GPU stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Fence(pub u64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum RetentionRole {
    #[default]
    Endpoint,
    Message,
    Anchor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RetentionRank {
    pub use_epoch: u64,
    pub role: RetentionRole,
    pub consumed_tokens: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct StateSnapshot {
    pub id: SnapshotId,
    pub consumed_tokens: u64,
}

#[derive(Clone, Debug)]
pub struct Publication {
    pub parent: Option<CheckpointId>,
    pub consumed_tokens: u64,
    pub tail_pages: Vec<PageId>,
    pub snapshot: StateSnapshot,
    pub ready_after: Fence,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublishResult {
    Created { id: CheckpointId, ready: bool },
    Existing { id: CheckpointId, ready: bool },
}

impl PublishResult {
    pub fn id(self) -> CheckpointId {
        match self {
            Self::Created { id, .. } | Self::Existing { id, .. } => id,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Checkpoint {
    id: CheckpointId,
    parent: Option<CheckpointId>,
    prefix: PrefixKey,
    bucket: [u8; 16],
    tail_pages: Vec<PageId>,
    snapshot: SnapshotId,
    ready_after: Fence,
    ready: bool,
    last_use: Fence,
    children: Vec<CheckpointId>,
    unready_subtree: usize,
    direct_pins: u64,
    pins: u64,
    accessed: u64,
    role: RetentionRole,
}

impl Checkpoint {
    pub fn retention_rank(&self) -> RetentionRank {
        RetentionRank {
            use_epoch: self.accessed,
            role: self.role,
            consumed_tokens: self.prefix.consumed_tokens,
        }
    }

    fn is_evictable(&self) -> bool {
        self.ready
            && ((self.pins == 0 && self.children.is_empty())
                || (self.direct_pins == 0 && self.children.len() == 1))
    }

    fn pages_evictable(&self) -> bool {
        self.pins == 0 && self.unready_subtree == 0
    }

    pub fn id(&self) -> CheckpointId {
        self.id
    }
    pub fn parent(&self) -> Option<CheckpointId> {
        self.parent
    }
    pub fn prefix(&self) -> PrefixKey {
        self.prefix
    }
    /// Digest of the aligned hash-block boundary at or below the endpoint, which
    /// keys host-store buckets.
    pub fn bucket(&self) -> [u8; 16] {
        self.bucket
    }
    pub fn tail_pages(&self) -> &[PageId] {
        &self.tail_pages
    }
    pub fn snapshot(&self) -> SnapshotId {
        self.snapshot
    }
    pub fn ready(&self) -> bool {
        self.ready
    }

    pub fn pin_count(&self) -> u64 {
        self.pins
    }
    pub fn child_count(&self) -> usize {
        self.children.len()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lookup {
    pub checkpoint: Option<CheckpointId>,
    pub consumed_tokens: u64,
    pub pages: Vec<PageId>,
    pub snapshot: Option<SnapshotId>,
}

/// Logically evicted resources, which are not yet permission to reuse storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetiredResources {
    pub checkpoint: CheckpointId,
    pub key: PrefixKey,
    /// The single child that took this checkpoint's pages when it was compacted.
    pub heir: Option<CheckpointId>,
    pub pages: Vec<PageId>,
    pub snapshot: SnapshotId,
    pub retire_after: Fence,
}

/// Storage that eviction could retire, as projected by `reclaimable_if_pinned`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reclaimable {
    pub pages: Vec<PageId>,
    pub snapshots: Vec<SnapshotId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReclaimedResources {
    pub pages: Vec<PageId>,
    pub snapshots: Vec<SnapshotId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompletionUpdate {
    pub published: Vec<CheckpointId>,
    pub reusable: ReclaimedResources,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvictionTarget {
    pub pages: usize,
    pub snapshots: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EvictionReport {
    pub retired: Vec<RetiredResources>,
    pub pages_scheduled: usize,
    pub snapshots_scheduled: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheStats {
    pub published_checkpoints: usize,
    pub pending_checkpoints: usize,
    pub cached_pages: usize,
    pub evictable_pages: usize,
    pub retired_pages: usize,
    pub retired_snapshots: usize,
    pub owned_pages: usize,
    pub owned_snapshots: usize,
}

/// CPU cache policy over externally allocated GPU storage.
///
/// A Created result transfers logical ownership of the proposal's private pages
/// and snapshot to this cache. Existing or error retains them with the caller;
/// pending writes to unused duplicate resources still require caller retirement.
/// Snapshot IDs cover the recipe's complete continuation state and saved hidden
/// vector. Page IDs cover every layer's corresponding immutable cache storage.
#[derive(Clone)]
pub struct PrefixCheckpointCache {
    identity: [u8; 32],
    page_tokens: usize,
    page_capacity: u32,
    snapshot_capacity: u32,
    nodes: BTreeMap<CheckpointId, Checkpoint>,
    prefixes: HashMap<PrefixKey, CheckpointId>,
    buckets: HashMap<[u8; 16], Vec<CheckpointId>>,
    evictable: BTreeSet<(RetentionRank, CheckpointId)>,
    unready: Vec<CheckpointId>,
    owned_pages: IdBitSet<PageId>,
    owned_snapshots: IdBitSet<SnapshotId>,
    retirement: Vec<RetiredResources>,
    completed: Fence,
    next_id: u64,
    clock: u64,
    /// Ready and unready checkpoints and their tail pages, kept as `nodes` changes so
    /// `stats` does not scan it. The runtime loop reads stats on every pass.
    ready_checkpoints: usize,
    unready_checkpoints: usize,
    tail_pages: usize,
    evictable_pages: usize,
    direct_pin_total: u64,
    mutation_epoch: u64,
}

impl PrefixCheckpointCache {
    pub fn new(
        identity: [u8; 32],
        page_capacity: u32,
        snapshot_capacity: u32,
        page_tokens: usize,
    ) -> Result<Self> {
        if page_tokens == 0 {
            return Err("physical cache pages require a positive token capacity".into());
        }
        Ok(Self {
            identity,
            page_tokens,
            page_capacity,
            snapshot_capacity,
            nodes: BTreeMap::new(),
            prefixes: HashMap::new(),
            buckets: HashMap::new(),
            evictable: BTreeSet::new(),
            unready: Vec::new(),
            owned_pages: IdBitSet::default(),
            owned_snapshots: IdBitSet::default(),
            retirement: Vec::new(),
            completed: Fence(0),
            next_id: 1,
            clock: 0,
            ready_checkpoints: 0,
            unready_checkpoints: 0,
            tail_pages: 0,
            evictable_pages: 0,
            direct_pin_total: 0,
            mutation_epoch: 0,
        })
    }

    /// Add a checkpoint entering `nodes` to the counts and eviction set `stats` and `evict` read.
    fn count(&mut self, node: &Checkpoint) {
        self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
        if node.ready {
            self.ready_checkpoints += 1;
        } else {
            self.unready_checkpoints += 1;
        }
        self.tail_pages += node.tail_pages.len();
        if node.pages_evictable() {
            self.evictable_pages += node.tail_pages.len();
        }
        if node.is_evictable() {
            self.evictable.insert((node.retention_rank(), node.id));
        }
    }

    /// Remove a checkpoint leaving `nodes` from the counts and eviction set.
    fn uncount(&mut self, node: &Checkpoint) {
        self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
        if node.ready {
            self.ready_checkpoints -= 1;
        } else {
            self.unready_checkpoints -= 1;
        }
        self.tail_pages -= node.tail_pages.len();
        if node.pages_evictable() {
            self.evictable_pages -= node.tail_pages.len();
        }
        if node.is_evictable() {
            self.evictable.remove(&(node.retention_rank(), node.id));
        }
    }

    fn mutate_node(&mut self, id: CheckpointId, f: impl FnOnce(&mut Checkpoint)) {
        self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
        let node = self.nodes.get_mut(&id).unwrap();
        let was_evictable = node.is_evictable();
        let old_rank = node.retention_rank();
        let was_pages_evictable = node.pages_evictable();
        let old_pages = node.tail_pages.len();
        f(node);
        let now_evictable = node.is_evictable();
        let new_rank = node.retention_rank();
        let now_pages_evictable = node.pages_evictable();
        let new_pages = node.tail_pages.len();
        if was_evictable && (!now_evictable || old_rank != new_rank) {
            self.evictable.remove(&(old_rank, id));
        }
        if now_evictable && (!was_evictable || old_rank != new_rank) {
            self.evictable.insert((new_rank, id));
        }
        if was_pages_evictable {
            self.evictable_pages -= old_pages;
        }
        if now_pages_evictable {
            self.evictable_pages += new_pages;
        }
    }

    fn insert_into_bucket(&mut self, bucket: [u8; 16], id: CheckpointId, consumed_tokens: u64) {
        let entries = self.buckets.entry(bucket).or_default();
        let pos = entries.partition_point(|&other| {
            (self.nodes[&other].prefix.consumed_tokens, other) > (consumed_tokens, id)
        });
        entries.insert(pos, id);
    }

    fn remove_from_bucket(&mut self, bucket: [u8; 16], id: CheckpointId) {
        if let std::collections::hash_map::Entry::Occupied(mut entry) = self.buckets.entry(bucket) {
            let entries = entry.get_mut();
            if let Some(pos) = entries.iter().position(|&other| other == id) {
                entries.remove(pos);
            }
            if entries.is_empty() {
                entry.remove();
            }
        }
    }

    pub fn completed(&self) -> Fence {
        self.completed
    }

    pub fn checkpoint(&self, id: CheckpointId) -> Result<&Checkpoint> {
        self.nodes.get(&id).ok_or_else(|| {
            crate::Error::execution(
                crate::ExecutionError::State,
                format!("unknown or retired checkpoint {}", id.value()),
            )
        })
    }

    pub(crate) fn has_pins(&self) -> bool {
        self.direct_pin_total != 0
    }

    pub(crate) fn mutation_epoch(&self) -> u64 {
        self.mutation_epoch
    }

    pub(crate) fn reclaimable_snapshots(&self) -> Vec<SnapshotId> {
        self.reclaimable(&[]).snapshots
    }

    pub(crate) fn single_child(&self, id: CheckpointId) -> Option<CheckpointId> {
        let children = &self.nodes.get(&id)?.children;
        (children.len() == 1).then(|| children[0])
    }

    /// The GPU-ready checkpoint published under `prefix`, if any.
    pub fn ready_by_prefix(&self, prefix: &PrefixKey) -> Option<CheckpointId> {
        let id = *self.prefixes.get(prefix)?;
        self.nodes[&id].ready.then_some(id)
    }

    /// Checkpoints from the root to `id`, each with its parent.
    pub(crate) fn chain(&self, id: CheckpointId) -> Result<Vec<CheckpointId>> {
        let mut chain = Vec::new();
        let mut next = Some(id);
        while let Some(id) = next {
            let checkpoint = self.checkpoint(id)?;
            chain.push(id);
            next = checkpoint.parent;
        }
        Ok(chain)
    }

    fn history_matches(&self, history: &PrefixHistory) -> Result<()> {
        if history.identity() != self.identity {
            return Err("prefix history belongs to a different model/recipe identity".into());
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn publish(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
    ) -> Result<PublishResult> {
        self.publish_with_retention(history, proposal, RetentionRole::Endpoint, 0)
    }

    pub fn new_use_epoch(&mut self) -> Result<u64> {
        self.clock = self
            .clock
            .checked_add(1)
            .ok_or("cache demand epoch exhausted")?;
        Ok(self.clock)
    }

    /// Refresh this snapshot's demand; sharing ancestor pages does not reuse their snapshots.
    pub fn touch(&mut self, id: CheckpointId, use_epoch: u64) -> Result<()> {
        self.checkpoint(id)?;
        self.mutate_node(id, |node| {
            node.accessed = node.accessed.max(use_epoch);
        });
        Ok(())
    }

    pub fn promote(&mut self, id: CheckpointId, role: RetentionRole, use_epoch: u64) -> Result<()> {
        self.checkpoint(id)?;
        self.mutate_node(id, |node| {
            node.accessed = node.accessed.max(use_epoch);
            node.role = node.role.max(role);
        });
        Ok(())
    }

    pub fn publish_with_retention(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
        role: RetentionRole,
        use_epoch: u64,
    ) -> Result<PublishResult> {
        self.history_matches(history)?;
        let prefix = history.key_at(proposal.consumed_tokens).ok_or(
            "checkpoint endpoint must be an existing nonempty prefix in the supplied history",
        )?;
        let bucket = history.bucket_at(proposal.consumed_tokens).ok_or(
            "checkpoint endpoint has no aligned hash-block boundary in the supplied history",
        )?;
        if proposal.consumed_tokens == 0
            || proposal.snapshot.consumed_tokens != proposal.consumed_tokens
        {
            return Err(
                "snapshot consumed-token length must exactly equal the checkpoint endpoint".into(),
            );
        }
        let parent_chain = match proposal.parent {
            Some(id) => self.chain(id)?,
            None => Vec::new(),
        };
        let parent_len = if let Some(id) = proposal.parent {
            let parent = self.checkpoint(id)?;
            if !parent.ready {
                return Err("checkpoint parent is not GPU-ready".into());
            }
            if history.key_at(parent.prefix.consumed_tokens) != Some(parent.prefix) {
                return Err("checkpoint parent does not match the supplied prefix history".into());
            }
            parent.prefix.consumed_tokens
        } else {
            0
        };
        let tail_tokens = proposal
            .consumed_tokens
            .checked_sub(parent_len)
            .ok_or("checkpoint endpoint precedes its parent")?;
        if tail_tokens == 0
            || proposal.consumed_tokens / self.page_tokens as u64
                - parent_len / self.page_tokens as u64
                != proposal.tail_pages.len() as u64
        {
            return Err(
                "checkpoint must extend its parent and transfer exactly the additional complete pages"
                    .into(),
            );
        }
        let mut candidate_pages = IdBitSet::default();
        for page in &proposal.tail_pages {
            if page.0 >= self.page_capacity
                || self.owned_pages.contains(page)
                || !candidate_pages.insert(*page)
            {
                return Err(
                    "checkpoint tail pages are out of capacity, duplicated, or already owned"
                        .into(),
                );
            }
        }
        if proposal.snapshot.id.0 >= self.snapshot_capacity
            || self.owned_snapshots.contains(&proposal.snapshot.id)
        {
            return Err("checkpoint snapshot is out of capacity or already owned".into());
        }
        if let Some(id) = self.prefixes.get(&prefix).copied() {
            let ready = self.nodes[&id].ready;
            self.mutate_node(id, |existing| {
                existing.accessed = existing.accessed.max(use_epoch);
                existing.role = existing.role.max(role);
            });
            for ancestor in parent_chain {
                let node = self.nodes.get_mut(&ancestor).unwrap();
                node.last_use = node.last_use.max(proposal.ready_after);
            }
            return Ok(PublishResult::Existing { id, ready });
        }
        let next_id = self
            .next_id
            .checked_add(1)
            .ok_or("checkpoint ID counter exhausted")?;
        let id = CheckpointId::new(self.next_id);
        let ready = proposal.ready_after <= self.completed;
        let node = Checkpoint {
            id,
            parent: proposal.parent,
            prefix,
            bucket,
            tail_pages: proposal.tail_pages.clone(),
            snapshot: proposal.snapshot.id,
            ready_after: proposal.ready_after,
            ready,
            last_use: proposal.ready_after,
            children: Vec::new(),
            unready_subtree: usize::from(!ready),
            direct_pins: 0,
            pins: 0,
            accessed: use_epoch,
            role,
        };
        self.next_id = next_id;
        for &page in &proposal.tail_pages {
            self.owned_pages.insert(page);
        }
        self.owned_snapshots.insert(proposal.snapshot.id);
        if let Some(parent) = proposal.parent {
            self.mutate_node(parent, |p| p.children.push(id));
        }
        for ancestor in parent_chain {
            if !ready {
                self.mutate_node(ancestor, |node| {
                    node.unready_subtree += 1;
                    node.last_use = node.last_use.max(proposal.ready_after);
                });
            } else {
                let node = self.nodes.get_mut(&ancestor).unwrap();
                node.last_use = node.last_use.max(proposal.ready_after);
            }
        }
        if !ready {
            self.unready.push(id);
        }
        self.prefixes.insert(prefix, id);
        self.count(&node);
        self.nodes.insert(id, node);
        self.insert_into_bucket(bucket, id, prefix.consumed_tokens);
        Ok(PublishResult::Created { id, ready })
    }

    pub fn lookup(&self, history: &PrefixHistory) -> Result<Lookup> {
        self.history_matches(history)?;
        let total = history.token_count();
        if self.ready_checkpoints == 0 || total == 0 {
            return Ok(Lookup {
                checkpoint: None,
                consumed_tokens: 0,
                pages: Vec::new(),
                snapshot: None,
            });
        }
        let root = history.key_at(0).expect("prefix history owns a root boundary");
        let mut selected = None;
        'probe: for boundary in history
            .aligned_boundaries()
            .iter()
            .rev()
            .chain(std::iter::once(&root))
        {
            let Some(entries) = self.buckets.get(&boundary.digest) else {
                continue;
            };
            for &id in entries {
                let node = &self.nodes[&id];
                let consumed = node.prefix.consumed_tokens;
                if !node.ready
                    || consumed > total
                    || consumed - consumed % HASH_BLOCK_TOKENS as u64 != boundary.consumed_tokens
                {
                    continue;
                }
                if history.key_at(consumed) == Some(node.prefix) {
                    selected = Some(id);
                    break 'probe;
                }
            }
        }
        #[cfg(test)]
        {
            let expected = self
                .nodes
                .values()
                .filter(|node| {
                    node.ready && history.key_at(node.prefix.consumed_tokens) == Some(node.prefix)
                })
                .max_by_key(|node| node.prefix.consumed_tokens)
                .map(|node| node.id);
            assert_eq!(selected, expected, "bucket lookup diverged from linear scan");
        }
        match selected {
            None => Ok(Lookup {
                checkpoint: None,
                consumed_tokens: 0,
                pages: Vec::new(),
                snapshot: None,
            }),
            Some(id) => {
                let node = &self.nodes[&id];
                Ok(Lookup {
                    checkpoint: Some(id),
                    consumed_tokens: node.prefix.consumed_tokens,
                    pages: self.page_chain(id)?,
                    snapshot: Some(node.snapshot),
                })
            }
        }
    }

    pub fn page_chain(&self, id: CheckpointId) -> Result<Vec<PageId>> {
        let mut pages = Vec::new();
        for ancestor in self.chain(id)?.into_iter().rev() {
            pages.extend_from_slice(&self.nodes[&ancestor].tail_pages);
        }
        Ok(pages)
    }

    pub fn pin(&mut self, id: CheckpointId) -> Result<()> {
        if !self.checkpoint(id)?.ready {
            return Err("cannot pin a checkpoint before GPU readiness".into());
        }
        let chain = self.chain(id)?;
        if self.nodes[&id].direct_pins == u64::MAX
            || self.direct_pin_total == u64::MAX
            || chain.iter().any(|id| self.nodes[id].pins == u64::MAX)
        {
            return Err("checkpoint reference count exhausted".into());
        }
        self.direct_pin_total += 1;
        for ancestor in chain {
            self.mutate_node(ancestor, |node| {
                if node.id == id {
                    node.direct_pins += 1;
                }
                node.pins += 1;
            });
        }
        Ok(())
    }

    pub fn unpin(&mut self, id: CheckpointId) -> Result<()> {
        if self.checkpoint(id)?.direct_pins == 0 {
            return Err("checkpoint has no direct pin to release".into());
        }
        let chain = self.chain(id)?;
        self.direct_pin_total -= 1;
        for ancestor in chain {
            self.mutate_node(ancestor, |node| {
                if node.id == id {
                    node.direct_pins -= 1;
                }
                node.pins -= 1;
            });
        }
        Ok(())
    }

    /// Record GPU reads before submission; pinning alone does not track GPU use.
    pub fn mark_used(&mut self, id: CheckpointId, through: Fence) -> Result<()> {
        if !self.checkpoint(id)?.ready {
            return Err("cannot use a checkpoint before GPU readiness".into());
        }
        for ancestor in self.chain(id)? {
            let node = self.nodes.get_mut(&ancestor).unwrap();
            node.last_use = node.last_use.max(through);
        }
        Ok(())
    }

    fn retire_leaf(&mut self, id: CheckpointId) -> RetiredResources {
        let parent_chain = if !self.nodes[&id].ready {
            match self.nodes[&id].parent {
                Some(parent) => self.chain(parent).unwrap(),
                None => Vec::new(),
            }
        } else {
            Vec::new()
        };
        let node = self.nodes.remove(&id).unwrap();
        self.uncount(&node);
        self.remove_from_bucket(node.bucket, id);
        self.prefixes.remove(&node.prefix);
        if !node.ready {
            if let Ok(pos) = self.unready.binary_search(&id) {
                self.unready.remove(pos);
            }
            for ancestor in parent_chain {
                self.mutate_node(ancestor, |a| a.unready_subtree -= 1);
            }
        }
        if let Some(parent) = node.parent {
            self.mutate_node(parent, |p| {
                if let Some(pos) = p.children.iter().position(|&c| c == id) {
                    p.children.swap_remove(pos);
                }
            });
        }
        let retired = RetiredResources {
            checkpoint: id,
            key: node.prefix,
            heir: None,
            pages: node.tail_pages,
            snapshot: node.snapshot,
            retire_after: node.last_use.max(node.ready_after),
        };
        self.retirement.push(retired.clone());
        retired
    }

    fn compact_ancestor(&mut self, id: CheckpointId) -> RetiredResources {
        let node = self.nodes.remove(&id).unwrap();
        // The ancestor leaves the counts, while its pages stay cached in its heir.
        self.uncount(&node);
        self.remove_from_bucket(node.bucket, id);
        self.prefixes.remove(&node.prefix);
        debug_assert_eq!(node.direct_pins, 0);
        debug_assert_eq!(node.children.len(), 1);
        let heir = node.children[0];
        if let Some(up) = node.parent {
            let siblings = &mut self.nodes.get_mut(&up).unwrap().children;
            *siblings
                .iter_mut()
                .find(|&&mut child_id| child_id == id)
                .unwrap() = heir;
        }
        let mut pages = node.tail_pages;
        let moved_len = pages.len();
        self.tail_pages += moved_len;
        let child = self.nodes.get_mut(&heir).unwrap();
        debug_assert_eq!(node.pins, child.pins);
        let child_pages_evictable = child.pages_evictable();
        pages.append(&mut child.tail_pages);
        child.tail_pages = pages;
        child.parent = node.parent;
        // Transferred pages retain outstanding reads from the removed ancestor.
        child.last_use = child.last_use.max(node.last_use).max(node.ready_after);
        if child_pages_evictable {
            self.evictable_pages += moved_len;
        }
        let retired = RetiredResources {
            checkpoint: id,
            key: node.prefix,
            heir: Some(heir),
            pages: Vec::new(),
            snapshot: node.snapshot,
            retire_after: node.last_use.max(node.ready_after),
        };
        self.retirement.push(retired.clone());
        retired
    }

    pub fn cancel_publication(&mut self, id: CheckpointId) -> Result<RetiredResources> {
        let node = self.checkpoint(id)?;
        if node.ready || node.pins != 0 || !node.children.is_empty() {
            return Err(
                "only an unpublished, unreferenced leaf publication can be cancelled".into(),
            );
        }
        Ok(self.retire_leaf(id))
    }

    /// Age-discounted protected token cost incurred if `node` is evicted by an optional capture
    /// of `rank`. Role-preserving single-child compactions (`child.role >= node.role`, or
    /// `node.role == Endpoint`) preserve all cached KV pages and reusable boundaries (0), and
    /// evicting a non-root `Endpoint` leaf preserves its parent prefix (0). Evicting a
    /// higher-role (`Anchor`, `Message`) leaf, a root leaf, or compacting a higher-role ancestor
    /// into a strictly lower-role child charges `leaf_tokens / (1 + age)` where `age =
    /// rank.use_epoch - node.accessed`.
    fn protected_eviction_tokens(&self, node: &Checkpoint, rank: RetentionRank) -> u64 {
        if !node.children.is_empty() {
            let child_preserves_role = node
                .children
                .first()
                .and_then(|child| self.nodes.get(child))
                .is_some_and(|child| child.role >= node.role);
            if child_preserves_role || node.role == RetentionRole::Endpoint {
                return 0;
            }
        } else if node.role == RetentionRole::Endpoint && node.parent.is_some() {
            return 0;
        }
        let parent_tokens = node
            .parent
            .and_then(|parent| self.nodes.get(&parent))
            .map_or(0, |parent| parent.prefix.consumed_tokens);
        let leaf_tokens = node.prefix.consumed_tokens.saturating_sub(parent_tokens);
        let age = rank.use_epoch.saturating_sub(node.accessed);
        leaf_tokens / age.saturating_add(1)
    }

    pub(crate) fn eviction_candidate_within_budget(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
    ) -> Option<(CheckpointId, u64)> {
        let within_budget = |node: &Checkpoint| -> Option<u64> {
            match (below, protected_token_budget) {
                (Some(rank), Some(budget)) => {
                    let tokens = self.protected_eviction_tokens(node, rank);
                    (tokens <= budget).then_some(tokens)
                }
                _ => Some(0),
            }
        };
        let selected = self
            .evictable
            .iter()
            .take_while(|&&(candidate_rank, id)| {
                below.is_none_or(|limit| (candidate_rank, id.value()) < (limit, self.next_id))
            })
            .find_map(|&(_, id)| {
                let node = &self.nodes[&id];
                if immediate && node.last_use.max(node.ready_after) > self.completed {
                    return None;
                }
                Some((id, within_budget(node)?))
            });
        #[cfg(test)]
        {
            let expected = self
                .nodes
                .values()
                .filter(|node| node.is_evictable())
                .filter(|node| {
                    below.is_none_or(|rank| {
                        (node.retention_rank(), node.id.value()) < (rank, self.next_id)
                    })
                })
                .filter(|node| !immediate || node.last_use.max(node.ready_after) <= self.completed)
                .filter_map(|node| Some((node, within_budget(node)?)))
                .min_by_key(|(node, _)| (node.retention_rank(), node.id))
                .map(|(node, cost)| (node.id, cost));
            assert_eq!(selected, expected, "eviction_candidate index diverged from scan");
        }
        selected
    }

    pub(crate) fn eviction_candidate(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
    ) -> Option<CheckpointId> {
        self.eviction_candidate_within_budget(below, immediate, None)
            .map(|(id, _)| id)
    }

    pub(crate) fn evict_checkpoint(&mut self, id: CheckpointId) -> Result<RetiredResources> {
        let Some(node) = self.nodes.get(&id).filter(|node| node.is_evictable()) else {
            return Err("checkpoint is pinned or required by cache branches".into());
        };
        Ok(if node.children.is_empty() {
            self.retire_leaf(id)
        } else {
            self.compact_ancestor(id)
        })
    }

    /// Retire removable checkpoints in demand-recency and retention-role order.
    /// Only advance_completed permits reuse of the returned storage.
    pub fn evict(&mut self, target: EvictionTarget) -> EvictionReport {
        let mut report = EvictionReport::default();
        while report.pages_scheduled < target.pages || report.snapshots_scheduled < target.snapshots
        {
            let Some(id) = self.eviction_candidate(None, false) else {
                break;
            };
            let retired = self.evict_checkpoint(id).unwrap();
            report.pages_scheduled += retired.pages.len();
            report.snapshots_scheduled += 1;
            report.retired.push(retired);
            if target.pages != 0 && report.snapshots_scheduled >= target.snapshots {
                break;
            }
        }
        report
    }

    /// What `evict` could retire if `pin(id)` had happened: both of its rules
    /// run to a fixpoint on the pin-adjusted counts, read-only. A node's
    /// unready children count as live; compaction keeps a node's pages (they
    /// move to its child and are reclaimed with it) and reclaims its snapshot.
    pub fn reclaimable_if_pinned(&self, id: CheckpointId) -> Result<Reclaimable> {
        Ok(self.reclaimable(&self.chain(id)?))
    }

    fn reclaimable(&self, chain: &[CheckpointId]) -> Reclaimable {
        let pinned = |node: &Checkpoint| node.pins + u64::from(chain.contains(&node.id));
        let direct =
            |node: &Checkpoint| node.direct_pins + u64::from(chain.first() == Some(&node.id));
        let mut live: HashMap<CheckpointId, usize> = HashMap::new();
        let mut kids: HashMap<CheckpointId, Vec<CheckpointId>> = HashMap::new();
        let mut parent: HashMap<CheckpointId, Option<CheckpointId>> = HashMap::new();
        for node in self.nodes.values() {
            live.insert(node.id, node.children.len());
            parent.insert(node.id, node.parent);
            if !node.children.is_empty() {
                kids.insert(node.id, node.children.clone());
            }
        }
        // Nodes whose pages a node now holds because they were compacted into it.
        let mut absorbed: HashMap<CheckpointId, Vec<CheckpointId>> = HashMap::new();
        let mut removed = BTreeSet::new();
        let mut out = Reclaimable::default();
        let mut work: Vec<_> = self.nodes.keys().copied().collect();
        while let Some(next) = work.pop() {
            if removed.contains(&next) {
                continue;
            }
            let node = &self.nodes[&next];
            if !node.ready {
                continue;
            }
            let children = live[&next];
            if pinned(node) == 0 && children == 0 {
                removed.insert(next);
                out.snapshots.push(node.snapshot);
                out.pages.extend_from_slice(&node.tail_pages);
                for from in absorbed.remove(&next).unwrap_or_default() {
                    out.pages.extend_from_slice(&self.nodes[&from].tail_pages);
                }
                if let Some(up) = parent[&next] {
                    *live.get_mut(&up).unwrap() -= 1;
                    work.push(up);
                }
            } else if direct(node) == 0 && children == 1 {
                let heir = kids[&next]
                    .iter()
                    .copied()
                    .find(|child| !removed.contains(child) && parent[child] == Some(next))
                    .unwrap();
                removed.insert(next);
                out.snapshots.push(node.snapshot);
                let mut moved = absorbed.remove(&next).unwrap_or_default();
                moved.push(next);
                absorbed.entry(heir).or_default().extend(moved);
                let up = parent[&next];
                parent.insert(heir, up);
                if let Some(up) = up {
                    kids.entry(up).or_default().push(heir);
                }
            }
        }
        out
    }

    pub(crate) fn pending_retirement(&self) -> &[RetiredResources] {
        &self.retirement
    }

    /// Publish completed snapshots and release retired IDs on an ordered fence.
    /// The caller must cover model work and asynchronous copies with this fence.
    pub fn advance_completed(&mut self, completed: Fence) -> Result<CompletionUpdate> {
        if completed < self.completed {
            return Err("completed GPU fence must not move backwards".into());
        }
        self.completed = completed;
        if self.unready_checkpoints == 0 && self.retirement.is_empty() {
            return Ok(CompletionUpdate::default());
        }
        let mut update = CompletionUpdate::default();
        if self.unready_checkpoints > 0 {
            let pending = std::mem::take(&mut self.unready);
            for id in pending {
                if self.nodes[&id].ready_after <= completed {
                    let chain = self.chain(id)?;
                    self.ready_checkpoints += 1;
                    self.unready_checkpoints -= 1;
                    for ancestor in chain {
                        self.mutate_node(ancestor, |node| {
                            if node.id == id {
                                node.ready = true;
                            }
                            node.unready_subtree -= 1;
                        });
                    }
                    update.published.push(id);
                } else {
                    self.unready.push(id);
                }
            }
        }
        if !self.retirement.is_empty() {
            self.retirement.retain(|record| {
                if record.retire_after > completed {
                    return true;
                }
                for page in &record.pages {
                    self.owned_pages.remove(page);
                }
                self.owned_snapshots.remove(&record.snapshot);
                update.reusable.pages.extend_from_slice(&record.pages);
                update.reusable.snapshots.push(record.snapshot);
                false
            });
        }
        Ok(update)
    }

    pub fn stats(&self) -> CacheStats {
        // Tests check the kept counts and indexes against a full scan on every read.
        #[cfg(test)]
        {
            assert_eq!(
                (
                    self.ready_checkpoints,
                    self.unready_checkpoints,
                    self.tail_pages,
                    self.evictable_pages,
                ),
                (
                    self.nodes.values().filter(|node| node.ready).count(),
                    self.nodes.values().filter(|node| !node.ready).count(),
                    self.nodes
                        .values()
                        .map(|node| node.tail_pages.len())
                        .sum::<usize>(),
                    self.reclaimable(&[]).pages.len(),
                ),
                "cache counts drifted from the checkpoints they count"
            );
            let expected_evictable: BTreeSet<_> = self
                .nodes
                .values()
                .filter(|node| node.is_evictable())
                .map(|node| (node.retention_rank(), node.id))
                .collect();
            assert_eq!(
                self.evictable, expected_evictable,
                "evictable index drifted from live checkpoints"
            );
        }
        CacheStats {
            published_checkpoints: self.ready_checkpoints,
            pending_checkpoints: self.unready_checkpoints,
            cached_pages: self.tail_pages,
            evictable_pages: self.evictable_pages,
            retired_pages: self
                .retirement
                .iter()
                .map(|record| record.pages.len())
                .sum(),
            retired_snapshots: self.retirement.len(),
            owned_pages: self.owned_pages.len(),
            owned_snapshots: self.owned_snapshots.len(),
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod lifecycle_tests;

#[cfg(test)]
mod index_equivalence_tests {
    use super::*;

    fn build_history(tokens: &[u32]) -> PrefixHistory {
        let mut h = PrefixHistory::new([7; 32]);
        h.append(tokens, &[]).unwrap();
        h
    }

    #[test]
    fn bucket_lookup_matches_linear_scan_across_short_roots_branches_and_unaligned_tails() {
        for page_tokens in [64usize, 128, 256] {
            let mut cache = PrefixCheckpointCache::new([7; 32], 256, 256, page_tokens).unwrap();
            let base: Vec<u32> = (0..600).collect();
            let main_hist = build_history(&base);
            let mut next_page = 0u32;
            let mut next_snap = 0u32;
            let mut alloc = |parent_len: u64, end: u64| {
                let count = end / page_tokens as u64 - parent_len / page_tokens as u64;
                let pages: Vec<_> = (0..count)
                    .map(|_| {
                        let p = PageId(next_page);
                        next_page += 1;
                        p
                    })
                    .collect();
                let snap = SnapshotId(next_snap);
                next_snap += 1;
                (pages, snap)
            };

            // Short root checkpoints (< 64 tokens, inside the zero-aligned root bucket)
            // plus multi-page aligned and unaligned tails and unready checkpoints.
            let mut parent = None;
            let mut parent_len = 0u64;
            for &(endpoint, fence) in &[
                (1u64, 0u64),
                (17, 0),
                (63, 0),
                (64, 0),
                (95, 0),
                (128, 0),
                (191, 0),
                (256, 0),
                (301, 0),
                (384, 5),
            ] {
                let (tail_pages, snap) = alloc(parent_len, endpoint);
                let id = cache
                    .publish_with_retention(
                        &main_hist,
                        &Publication {
                            parent,
                            consumed_tokens: endpoint,
                            tail_pages,
                            snapshot: StateSnapshot {
                                id: snap,
                                consumed_tokens: endpoint,
                            },
                            ready_after: Fence(fence),
                        },
                        RetentionRole::Message,
                        endpoint,
                    )
                    .unwrap()
                    .id();
                if fence == 0 {
                    parent = Some(id);
                    parent_len = endpoint;
                }
            }

            // Divergent branch sharing the 63-token root checkpoint and diverging inside block 0,
            // plus another branch sharing 128 tokens and diverging inside block 2.
            let root_63 = cache
                .ready_by_prefix(&main_hist.key_at(63).unwrap())
                .unwrap();
            let mut branch_short_tokens = base[..63].to_vec();
            branch_short_tokens.extend(9_000..9_100);
            let branch_short = build_history(&branch_short_tokens);
            let (pages, snap) = alloc(63, 63 + 10);
            cache
                .publish(
                    &branch_short,
                    &Publication {
                        parent: Some(root_63),
                        consumed_tokens: 73,
                        tail_pages: pages,
                        snapshot: StateSnapshot {
                            id: snap,
                            consumed_tokens: 73,
                        },
                        ready_after: Fence(0),
                    },
                )
                .unwrap();

            let node_128 = cache
                .ready_by_prefix(&main_hist.key_at(128).unwrap())
                .unwrap();
            let mut branch_mid_tokens = base[..128].to_vec();
            branch_mid_tokens.extend(5_000..5_100);
            let branch_mid = build_history(&branch_mid_tokens);
            let (pages, snap) = alloc(128, 160);
            cache
                .publish(
                    &branch_mid,
                    &Publication {
                        parent: Some(node_128),
                        consumed_tokens: 160,
                        tail_pages: pages,
                        snapshot: StateSnapshot {
                            id: snap,
                            consumed_tokens: 160,
                        },
                        ready_after: Fence(0),
                    },
                )
                .unwrap();

            for query_len in [1usize, 5, 17, 18, 62, 63, 64, 80, 95, 127, 128, 150, 256, 350, 500] {
                let q = build_history(&base[..query_len]);
                let hit = cache.lookup(&q).unwrap();
                let expected_tokens = [301u64, 256, 191, 128, 95, 64, 63, 17, 1]
                    .into_iter()
                    .find(|&c| c <= query_len as u64)
                    .unwrap_or(0);
                assert_eq!(hit.consumed_tokens, expected_tokens, "page_tokens={page_tokens} query_len={query_len}");
            }
            assert_eq!(cache.lookup(&build_history(&branch_short_tokens[..63])).unwrap().consumed_tokens, 63);
            assert_eq!(cache.lookup(&build_history(&branch_short_tokens[..72])).unwrap().consumed_tokens, 63);
            assert_eq!(cache.lookup(&branch_short).unwrap().consumed_tokens, 73);
            assert_eq!(cache.lookup(&build_history(&branch_mid_tokens[..159])).unwrap().consumed_tokens, 128);
            assert_eq!(cache.lookup(&branch_mid).unwrap().consumed_tokens, 160);

            cache.advance_completed(Fence(5)).unwrap();
            assert_eq!(cache.lookup(&main_hist).unwrap().consumed_tokens, 384);
        }
    }

    #[test]
    fn bitsets_evictable_pages_and_compaction_hierarchy_track_pins_and_retirements() {
        let mut cache = PrefixCheckpointCache::new([7; 32], 512, 64, 64).unwrap();
        let h = build_history(&(0..320).collect::<Vec<_>>());
        let a = cache
            .publish_with_retention(
                &h,
                &Publication {
                    parent: None,
                    consumed_tokens: 64,
                    tail_pages: vec![PageId(10)],
                    snapshot: StateSnapshot { id: SnapshotId(0), consumed_tokens: 64 },
                    ready_after: Fence(0),
                },
                RetentionRole::Endpoint,
                1,
            )
            .unwrap()
            .id();
        let b = cache
            .publish_with_retention(
                &h,
                &Publication {
                    parent: Some(a),
                    consumed_tokens: 192,
                    tail_pages: vec![PageId(200), PageId(201)],
                    snapshot: StateSnapshot { id: SnapshotId(1), consumed_tokens: 192 },
                    ready_after: Fence(0),
                },
                RetentionRole::Message,
                2,
            )
            .unwrap()
            .id();
        let c = cache
            .publish_with_retention(
                &h,
                &Publication {
                    parent: Some(b),
                    consumed_tokens: 256,
                    tail_pages: vec![PageId(499)],
                    snapshot: StateSnapshot { id: SnapshotId(63), consumed_tokens: 256 },
                    ready_after: Fence(2),
                },
                RetentionRole::Anchor,
                3,
            )
            .unwrap()
            .id();

        // While `c` is unready, none of the chain's 4 pages can be evicted; compacting `a`
        // updates parent-child links and preserves outstanding GPU reads through `Fence(2)`.
        cache.mark_used(a, Fence(2)).unwrap();
        assert_eq!(cache.stats().cached_pages, 4);
        assert_eq!(cache.stats().evictable_pages, 0);
        assert_eq!(cache.single_child(a), Some(b));
        assert_eq!(cache.single_child(b), Some(c));

        let compacted = cache.evict(EvictionTarget { pages: 0, snapshots: 1 });
        assert_eq!(compacted.retired[0].checkpoint, a);
        assert_eq!(compacted.retired[0].heir, Some(b));
        assert_eq!(cache.single_child(b), Some(c));
        assert_eq!(cache.stats().evictable_pages, 0);

        // Advancing before `Fence(2)` keeps both `c` and `a`'s retired snapshot pending;
        // reaching `Fence(2)` publishes `c` and reclaims `a`'s snapshot.
        assert_eq!(cache.advance_completed(Fence(1)).unwrap(), CompletionUpdate::default());
        let update = cache.advance_completed(Fence(2)).unwrap();
        assert_eq!(update.published, vec![c]);
        assert_eq!(update.reusable.snapshots, vec![SnapshotId(0)]);
        assert_eq!(cache.stats().evictable_pages, 4);
        assert_eq!(cache.advance_completed(Fence(3)).unwrap(), CompletionUpdate::default());

        // Pinning leaf `c` protects all 4 pages in the chain; unpinning restores evictability.
        cache.pin(c).unwrap();
        assert_eq!(cache.stats().evictable_pages, 0);
        cache.unpin(c).unwrap();
        assert_eq!(cache.stats().evictable_pages, 4);

        let report = cache.evict(EvictionTarget { pages: 4, snapshots: 4 });
        assert_eq!(report.pages_scheduled, 4);
        assert_eq!(cache.stats().evictable_pages, 0);
        let reclaimed = cache.advance_completed(Fence(3)).unwrap().reusable;
        assert_eq!(reclaimed.pages.len(), 4);
        assert_eq!(cache.stats().owned_pages, 0);
        assert_eq!(cache.stats().owned_snapshots, 0);
        assert!(cache.buckets.is_empty());
        assert!(cache.owned_pages.words.is_empty());
        assert!(cache.owned_snapshots.words.is_empty());
    }
}
