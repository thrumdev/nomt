//! Left-to-right walking and updating the page tree.
//!
//! The core usage is to create a [`PageWalker`] and make repeated called to `advance`,
//! `advance_and_replace`, and `advance_and_place_node`, followed by a single call to `conclude`.
//!
//! The [`PageWalker`], upon concluding, causes the same effect to the trie as a series of
//! standalone put and delete operations, but with a minimal amount of hashing and revisiting of
//! nodes.
//!
//! ## Multi-Update
//!
//! `advance_and_replace` is based off of the observation that a set of put and delete operations
//! can be partitioned into groups based on which terminal node their keys currently look up to.
//! Each terminal node is then replaced with the sub-trie resulting from the set of given updates,
//! and the trie is compacted into its smallest possible form, and hashed.
//!
//! For example,
//!   - Replacing a single leaf node with another leaf node in the case of the previous leaf
//!     being deleted and a new one with the same key or at least key prefix being put.
//!   - Replacing a single leaf node with a terminator, in the case of deleting the leaf which was
//!     there prior.
//!   - Replacing a terminator with a leaf, in the case of a single put operation with that prefix
//!   - Replacing a leaf node or terminator with a larger sub-trie in the case of multiple puts for
//!     keys beginning with that prefix, possibly preserving the initial leaf.
//!
//! We refer to this as sub-trie replacement.
//!
//! Any newly created terminator nodes must be "compacted" upwards as long as their sibling is a
//! terminator or a leaf node to create the most tractable representation. We combine this operation
//! with hashing up towards the root, described in the following paragraph.
//!
//! Any changes in the trie must be reflected in the hashes of the nodes above them, all the way
//! up to the root. When we replace a terminal node with a new sub-trie, we apply the compaction
//! and hashing operations up to the point where no subsequently altered terminal will affect its
//! result. The last terminal finishes hashing to the root. We refer to this as partial compaction.
//!
//! ## Partial Update
//!
//! The PageWalker can also perform a partial update of the trie. By providing a parent page in
//! [`PageWalker::new`], you can restrict the operation only to trie positions which land in pages
//! below the parent. In this mode, the changes which _would_ have been made to the parent page
//! are recorded as part of the output. This is useful for splitting the work of updating pages
//! across multiple threads.

use bitvec::prelude::*;
use nomt_core::{
    hasher::NodeHasher,
    page::DEPTH,
    page_id::{ChildPageIndex, PageId, ROOT_PAGE_ID},
    trie::{self, KeyPath, Node, NodeKind, ValueHash, TERMINATOR},
    trie_pos::TriePosition,
    update::WriteNode,
};

use crate::{
    merkle::{page_set::PageOrigin, BucketInfo, ElidedChildren, PAGE_ELISION_THRESHOLD},
    page_cache::{Page, PageMut, NODES_PER_PAGE},
    page_diff::PageDiff,
};

/// The output of the page walker.
pub enum Output {
    /// A new root node.
    ///
    /// This is always the output when no parent page is supplied to the walker.
    Root(Node, Vec<UpdatedPage>),
    /// Nodes to set in the bottom layer of the parent page, indexed by the position of the node
    /// to set.
    ///
    /// This is always the output when a parent page is supplied to the walker.
    ChildPageRoots(Vec<(TriePosition, Node)>, Vec<UpdatedPage>),
}

/// A page which was updated during the course of modifying the trie.
pub struct UpdatedPage {
    /// The ID of the page.
    pub page_id: PageId,
    /// The page, including the modified nodes.
    pub page: CowPage,
    /// A compact diff indicating all modified slots in the page.
    pub diff: PageDiff,
    /// The bucket info associated with the page.
    pub bucket_info: BucketInfo,
}

/// Everything of an [`UpdatedPage`] but its page data.
pub struct UpdatedPageMeta {
    /// The ID of the page.
    pub page_id: PageId,
    /// A compact diff indicating all modified slots in the page.
    pub diff: PageDiff,
    /// The bucket info associated with the page.
    pub bucket_info: BucketInfo,
}

impl UpdatedPage {
    /// Separate the page data from the rest.
    pub fn split(self) -> (UpdatedPageMeta, CowPage) {
        (
            UpdatedPageMeta {
                page_id: self.page_id,
                diff: self.diff,
                bucket_info: self.bucket_info,
            },
            self.page,
        )
    }
}

/// A page that currently stays in the stack of the page walker.
/// It contains not only data related to the page itself but also all
/// information related to respecting the [`PAGE_ELISION_THRESHOLD`].
struct StackPage {
    /// The ID of the page.
    page_id: PageId,
    /// The page, including the modified nodes.
    page: CowPage,
    /// A compact diff indicating all modified slots in the page.
    diff: PageDiff,
    /// The bucket info associated with the page.
    /// It can be None if the page was reconstructed.
    bucket_info: Option<BucketInfo>,
    /// Store the number of leaves contained within the page. There must be at least two.
    /// This is not needed for non-reconstructed pages.
    page_leaves_counter: Option<u64>,
    /// It contains a counter of all the leaves present in all child pages
    /// at the time of reconstruction. If this counter is above [`PAGE_ELISION_THRESHOLD`],
    /// then there is no need to keep track of it because all parent pages also exceed the threshold.
    prev_children_leaves_counter: Option<u64>,
    /// It contains an updated counter of all the leaves present in all child pages.
    /// This is initially None and is updated by the pages below this one in the stack.
    children_leaves_counter: Option<u64>,
    /// Bitfield used to keep track of which child pages have been elided.
    elided_children: ElidedChildren,
    /// A compact diff indicating all reconstructed slots in the page if the
    /// page was reconstructed.
    reconstruction_diff: Option<PageDiff>,
}

impl StackPage {
    fn new<H: NodeHasher>(
        page_id: PageId,
        page: CowPage,
        diff: PageDiff,
        page_origin: PageOrigin,
    ) -> Self {
        Self {
            elided_children: page.elided_children(),
            page_leaves_counter: page_origin.page_leaves_counter(),
            prev_children_leaves_counter: page_origin.children_leaves_counter(),
            children_leaves_counter: None,
            reconstruction_diff: page_origin.page_diff().cloned(),
            bucket_info: page_origin.bucket_info(),
            page_id,
            page,
            diff,
        }
    }

    /// Join both diffs associated with the reconstruction phase and
    /// those involved in the update process.
    fn total_diff(&self) -> PageDiff {
        self.reconstruction_diff
            .as_ref()
            .map(|reconstruction_diff| reconstruction_diff.join(&self.diff))
            .unwrap_or(self.diff.clone())
    }
}

/// A page being modified by the walker: either a fresh page, or a shared page plus the nodes
/// changed in it. A shared page is only copied when frozen, so the full-page copy happens when
/// the updated pages are consumed (`into_overlay` / commit) rather than while walking.
pub enum CowPage {
    /// A page owned by the walker.
    Owned(PageMut),
    /// An unmodified page with changes on top.
    Shared {
        base: Page,
        // `slots[i]` is one more than the index in `nodes` of the new value of node `i`, or zero.
        slots: Box<[u8; NODES_PER_PAGE]>,
        nodes: Vec<Node>,
        elided_children: Option<ElidedChildren>,
    },
}

impl CowPage {
    /// Changes on top of a shared page.
    pub fn shared(base: Page) -> Self {
        CowPage::Shared {
            base,
            slots: Box::new([0; NODES_PER_PAGE]),
            nodes: Vec::new(),
            elided_children: None,
        }
    }

    /// Read out the node at the given index.
    #[inline]
    pub fn node(&self, index: usize) -> Node {
        match self {
            CowPage::Owned(page) => page.node(index),
            CowPage::Shared {
                base, slots, nodes, ..
            } => match slots[index] {
                0 => base.node(index),
                i => nodes[i as usize - 1],
            },
        }
    }

    /// Write the node at the given index.
    #[inline]
    pub fn set_node(&mut self, index: usize, node: Node) {
        match self {
            CowPage::Owned(page) => page.set_node(index, node),
            CowPage::Shared { slots, nodes, .. } => match slots[index] {
                0 => {
                    nodes.push(node);
                    slots[index] = nodes.len() as u8;
                }
                i => nodes[i as usize - 1] = node,
            },
        }
    }

    /// Read out the bitfield representing which child page has been elided.
    pub fn elided_children(&self) -> ElidedChildren {
        match self {
            CowPage::Owned(page) => page.elided_children(),
            CowPage::Shared {
                base,
                elided_children,
                ..
            } => elided_children.unwrap_or_else(|| base.elided_children()),
        }
    }

    /// Write the bitfield representing which child page has been elided.
    pub fn set_elided_children(&mut self, new: &ElidedChildren) {
        match self {
            CowPage::Owned(page) => page.set_elided_children(new),
            CowPage::Shared {
                elided_children, ..
            } => *elided_children = Some(*new),
        }
    }

    /// Materialize the page, copying a shared page and applying the changes.
    pub fn freeze(self) -> Page {
        match self {
            CowPage::Owned(page) => page.freeze(),
            CowPage::Shared {
                base,
                slots,
                nodes,
                elided_children,
            } => {
                let mut page = base.deep_copy();
                for (index, slot) in slots.iter().enumerate() {
                    if *slot != 0 {
                        page.set_node(index, nodes[*slot as usize - 1]);
                    }
                }
                if let Some(elided_children) = elided_children {
                    page.set_elided_children(&elided_children);
                }
                page.freeze()
            }
        }
    }
}

/// A set of pages that the page walker draws upon.
pub trait PageSet {
    /// Get a page from the set. `None` if it isn't exist.
    fn get(&self, page_id: &PageId) -> Option<(Page, PageOrigin)>;
    /// Checks if a `page_id` is already present.
    fn contains(&self, page_id: &PageId) -> bool;
    /// Create a new fresh page.
    fn fresh(&self, page_id: &PageId) -> PageMut;
    /// Insert a page into the set along with its origin.
    fn insert(&mut self, page_id: PageId, page: Page, page_origin: PageOrigin);
}

/// Left-to-right updating walker over the page tree.
pub struct PageWalker<H> {
    // last position `advance` was invoked with.
    last_position: Option<TriePosition>,
    // actual position
    position: TriePosition,
    parent_page: Option<PageId>,
    child_page_roots: Vec<(TriePosition, Node)>,
    root: Node,
    output_pages: Vec<UpdatedPage>,

    // the stack contains pages (ascending) which are descendants of the parent page, if any.
    stack: Vec<StackPage>,

    // the sibling stack contains the previous node values of siblings on the path to the current
    // position, annotated with their depths.
    sibling_stack: Vec<(Node, usize)>,
    prev_node: Option<Node>, // the node at `self.position` which was replaced in a previous call

    _marker: std::marker::PhantomData<H>,

    #[cfg(test)]
    inhibit_elision: bool,
}

impl<H: NodeHasher> PageWalker<H> {
    /// Create a new [`PageWalker`], with an optional parent page for constraining operations
    /// to a subsection of the page tree.
    pub fn new(root: Node, parent_page: Option<PageId>) -> Self {
        PageWalker {
            last_position: None,
            position: TriePosition::new(),
            parent_page,
            child_page_roots: Vec::new(),
            root,
            output_pages: Vec::new(),
            stack: Vec::new(),
            sibling_stack: Vec::new(),
            prev_node: None,
            _marker: std::marker::PhantomData,
            #[cfg(test)]
            inhibit_elision: false,
        }
    }

    #[cfg(test)]
    fn set_inhibit_elision(&mut self) {
        self.inhibit_elision = true;
    }

    /// Advance to a given trie position and replace the terminal node there with a trie
    /// based on the provided key-value pairs.
    ///
    /// The key-value pairs should be sorted and should all be suffixes of the given position.
    ///
    /// An empty vector deletes any existing terminal node.
    ///
    /// # Panics
    ///
    /// Panics if the current trie position is not a terminal node.
    ///
    /// Panics if this falls in a page which is not a descendant of the parent page, if any.
    /// Panics if this is not greater than the previous trie position.
    pub fn advance_and_replace(
        &mut self,
        page_set: &impl PageSet,
        new_pos: TriePosition,
        ops: impl IntoIterator<Item = (KeyPath, ValueHash)>,
    ) {
        if let Some(ref pos) = self.last_position {
            assert!(new_pos.path() > pos.path());
            self.compact_up(Some(new_pos.clone()));
        }
        self.last_position = Some(new_pos.clone());
        self.build_stack(page_set, new_pos);
        self.replace_terminal(page_set, ops);
    }

    /// Advance to a given trie position and place the given node at that position.
    ///
    /// It is the responsibility of the user to ensure that:
    ///   - if this is an internal node, the two child positions hashed together create this node.
    ///   - if this is a terminal node, then nothing exists in the two child positions.
    ///
    /// The expected usage of this function is to be called with the values of
    /// `Output::ChildPageRoots`.
    ///
    /// # Panics
    ///
    /// Panics if the current trie position is not a terminal node.
    ///
    /// Panics if this falls in a page which is not a descendant of the parent page, if any.
    /// Panics if this is not greater than the previous trie position.
    pub fn advance_and_place_node(
        &mut self,
        page_set: &impl PageSet,
        new_pos: TriePosition,
        node: Node,
    ) {
        if let Some(ref pos) = self.last_position {
            assert!(new_pos.path() > pos.path());
            self.compact_up(Some(new_pos.clone()));
        }
        self.last_position = Some(new_pos.clone());
        self.build_stack(page_set, new_pos);
        self.place_node(node);
    }

    /// Advance to a given trie position without updating.
    ///
    /// # Panics
    ///
    /// Panics if this falls in a page which is not a descendant of the parent page, if any.
    /// Panics if this is not greater than the previous trie position.
    pub fn advance(&mut self, new_pos: TriePosition) {
        if let Some(ref pos) = self.last_position {
            assert!(new_pos.path() > pos.path());
            self.compact_up(Some(new_pos.clone()));
        }

        let page_id = new_pos.page_id();
        self.assert_page_in_scope(page_id.as_ref());
        self.last_position = Some(new_pos);
    }

    fn place_node(&mut self, node: Node) {
        if self.position.is_root() {
            self.prev_node = Some(self.root);
            self.root = node;
        } else {
            self.prev_node = Some(self.node());
            self.set_node(node);
        }
    }

    fn replace_terminal(
        &mut self,
        page_set: &impl PageSet,
        ops: impl IntoIterator<Item = (KeyPath, ValueHash)>,
    ) {
        let node = if self.position.is_root() {
            self.root
        } else {
            self.node()
        };

        self.prev_node = Some(node);

        assert!(!trie::is_internal::<H>(&node));

        let start_position = self.position.clone();

        // replace sub-trie at the given position
        nomt_core::update::build_trie::<H>(self.position.depth() as usize, ops, |control| {
            let node = control.node();
            let up = control.up();
            let mut down = control.down();

            if let WriteNode::Internal {
                ref internal_data, ..
            } = control
            {
                // we assume pages are not necessarily zeroed. therefore, there might be
                // some garbage in the sibling slot we need to clear out.
                let zero_sibling = if self.position.peek_last_bit() {
                    trie::is_terminator::<H>(&internal_data.left)
                } else {
                    trie::is_terminator::<H>(&internal_data.right)
                };

                if zero_sibling {
                    self.set_sibling(trie::TERMINATOR);
                }
            };

            // avoid popping pages off the stack if we are jumping to a sibling.
            if up && !down.is_empty() {
                if down[0] == !self.position.peek_last_bit() {
                    // UNWRAP: checked above
                    self.position.sibling();
                    down = &down[1..];
                } else {
                    self.up();
                }
            } else if up {
                self.up()
            }

            let fresh = self.position.depth() > start_position.depth();

            if !fresh && !down.is_empty() {
                // first bit is only fresh if we are at the start position and the start is at the
                // end of its page (or at the root). after that, definitely is.
                self.down(
                    page_set,
                    &down[..1],
                    self.position.depth_in_page() == DEPTH || self.position.is_root(),
                );
                self.down(page_set, &down[1..], true);
            } else {
                self.down(page_set, &down, true);
            }

            if self.position.is_root() {
                self.root = node;
            } else {
                self.set_node(node);
            }
        });

        // build_trie should always return us to the original position.
        if !self.position.is_root() {
            assert_eq!(
                self.stack.last().unwrap().page_id,
                self.position.page_id().unwrap()
            );
        } else {
            assert!(self.stack.is_empty());
        }
    }

    // move the current position up.
    fn up(&mut self) {
        if self.position.depth_in_page() == 1 {
            self.handle_elision_threshold();
        }
        self.position.up(1);
    }

    // move the current position down, hinting whether the location is guaranteed to be fresh.
    fn down(&mut self, page_set: &impl PageSet, bit_path: &BitSlice<u8, Msb0>, fresh: bool) {
        for bit in bit_path.iter().by_vals() {
            if self.position.is_root() {
                let (page, page_origin) = if fresh {
                    (
                        CowPage::Owned(page_set.fresh(&ROOT_PAGE_ID)),
                        PageOrigin::Reconstructed {
                            page_leaves_counter: 0,
                            children_leaves_counter: 0,
                            diff: PageDiff::default(),
                        },
                    )
                } else {
                    // UNWRAP: all pages on the path to the node should be in the cache.
                    page_set
                        .get(&ROOT_PAGE_ID)
                        .map(|(p, b)| (CowPage::shared(p), b))
                        .unwrap()
                };

                self.stack.push(StackPage::new::<H>(
                    ROOT_PAGE_ID,
                    page,
                    PageDiff::default(),
                    page_origin,
                ));
            } else if self.position.depth_in_page() == DEPTH {
                // UNWRAP: the only legal positions are below the "parent" (root or parent_page)
                //         and stack always contains all pages to position.
                let parent_stack_page = &self.stack.last().unwrap();
                let child_page_index = self.position.child_page_index();

                // UNWRAP: we never overflow the page stack.
                let child_page_id = parent_stack_page
                    .page_id
                    .child_page_id(child_page_index.clone())
                    .unwrap();

                let (page_id, page, diff, page_origin) = if fresh {
                    let page = CowPage::Owned(page_set.fresh(&child_page_id));
                    (
                        child_page_id,
                        page,
                        PageDiff::default(),
                        PageOrigin::Reconstructed {
                            page_leaves_counter: 0,
                            children_leaves_counter: 0,
                            diff: PageDiff::default(),
                        },
                    )
                } else {
                    // UNWRAP: all pages on the path to the node should be in the cache.
                    let (page, page_origin) = page_set.get(&child_page_id).unwrap();
                    (
                        child_page_id,
                        CowPage::shared(page),
                        PageDiff::default(),
                        page_origin,
                    )
                };

                self.stack
                    .push(StackPage::new::<H>(page_id, page, diff, page_origin));
            }
            self.position.down(bit);
        }
    }

    /// Get the previous values of any siblings on the path to the current node, along with their depth.
    pub fn siblings(&self) -> &[(Node, usize)] {
        &self.sibling_stack
    }

    /// Conclude walking and updating and return an output - either a new root, or a list
    /// of node changes to apply to the parent page.
    pub fn conclude(mut self) -> Output {
        self.compact_up(None);
        let updated_pages = self.output_pages;

        if self.parent_page.is_none() {
            Output::Root(self.root, updated_pages)
        } else {
            Output::ChildPageRoots(self.child_page_roots, updated_pages)
        }
    }

    fn compact_up(&mut self, target_pos: Option<TriePosition>) {
        // This serves as a check to see if we have anything to compact.
        if self.stack.is_empty() {
            return;
        }

        let compact_layers = if let Some(target_pos) = target_pos {
            let current_depth = self.position.depth() as usize;
            let shared_depth = self.position.shared_depth(&target_pos);

            // prune all siblings after shared depth. this function will push one more pending
            // sibling at `shared_depth + 1`.
            let keep_sibling_depth = shared_depth;
            let keep_sibling_len = self
                .sibling_stack
                .iter()
                .take_while(|s| s.1 <= keep_sibling_depth)
                .count();
            self.sibling_stack.truncate(keep_sibling_len);

            // shared_depth is guaranteed less than current_depth because the full prefix isn't
            // shared.
            // we want to compact up (inclusive) to the depth `shared_depth + 1`
            let compact_layers = current_depth - (shared_depth + 1);

            if compact_layers == 0 {
                if let Some(prev_node) = self.prev_node.take() {
                    self.sibling_stack.push((prev_node, current_depth));
                }
            } else {
                self.prev_node = None;
            }

            compact_layers
        } else {
            self.sibling_stack.clear();
            self.position.depth() as usize
        };

        for i in 0..compact_layers {
            let next_node = self.compact_step();
            self.up();

            if self.stack.is_empty() {
                if self.parent_page.is_none() {
                    self.root = next_node;
                } else {
                    // though there are more layers to compact, we are all done. track the node
                    // to place into the parent page and stop compacting.
                    self.child_page_roots
                        .push((self.position.clone(), next_node));
                }

                break;
            } else {
                // save the final relevant sibling.
                if i == compact_layers - 1 {
                    self.sibling_stack
                        .push((self.node(), self.position.depth() as usize));
                }

                self.set_node(next_node);
            }
        }
    }

    fn compact_step(&mut self) -> Node {
        let node = self.node();
        let sibling = self.sibling_node();
        let bit = self.position.peek_last_bit();

        match (NodeKind::of::<H>(&node), NodeKind::of::<H>(&sibling)) {
            (NodeKind::Terminator, NodeKind::Terminator) => {
                // compact terminators.
                trie::TERMINATOR
            }
            (NodeKind::Leaf, NodeKind::Terminator) => {
                // compact: clear this node, move leaf up.
                self.set_node(trie::TERMINATOR);

                node
            }
            (NodeKind::Terminator, NodeKind::Leaf) => {
                // compact: clear sibling node, move leaf up.
                self.position.sibling();
                self.set_node(trie::TERMINATOR);

                sibling
            }
            _ => {
                // otherwise, internal
                let node_data = if bit {
                    trie::InternalData {
                        left: sibling,
                        right: node,
                    }
                } else {
                    trie::InternalData {
                        left: node,
                        right: sibling,
                    }
                };

                H::hash_internal(&node_data)
            }
        }
    }

    // read the node at the current position. panics if no current page.
    fn node(&self) -> Node {
        let node_index = self.position.node_index();
        // UNWRAP: if a node is being read, then a page in the stack must be present.
        let stack_top = self.stack.last().unwrap();
        stack_top.page.node(node_index)
    }

    // read the sibling node at the current position. panics if no current page.
    fn sibling_node(&self) -> Node {
        let node_index = self.position.sibling_index();
        // UNWRAP: if a sibling node is being read, then a page in the stack must be present.
        let stack_top = self.stack.last().unwrap();
        stack_top.page.node(node_index)
    }

    // set a node in the current page at the given index. panics if no current page.
    fn set_node(&mut self, node: Node) {
        let node_index = self.position.node_index();
        let sibling_node = self.sibling_node();

        // UNWRAP: if a node is being set, then a page in the stack must be present.
        let stack_top = self.stack.last_mut().unwrap();
        stack_top.page.set_node(node_index, node);

        // Record the node even when the page becomes empty: a later write to this page erases
        // the clear bit, and the diff must then still say that this node changed.
        stack_top.diff.set_changed(node_index);
        if self.position.is_first_layer_in_page()
            && node == TERMINATOR
            && sibling_node == TERMINATOR
        {
            stack_top.diff.set_cleared();
        }
    }

    // set the sibling node in the current page at the given index. panics if no current page.
    fn set_sibling(&mut self, node: Node) {
        let node_index = self.position.sibling_index();
        // UNWRAP: if a sibling node is being set, then a page in the stack must be present.
        let stack_top = self.stack.last_mut().unwrap();
        stack_top.page.set_node(node_index, node);

        stack_top.diff.set_changed(node_index);
    }

    fn assert_page_in_scope(&self, page_id: Option<&PageId>) {
        match page_id {
            Some(page_id) => {
                if let Some(ref parent_page) = self.parent_page {
                    assert!(&page_id != &parent_page);
                    assert!(page_id.is_descendant_of(&parent_page));
                }
            }
            None => assert!(self.parent_page.is_none()),
        }
    }

    // Build the stack to target a particular position.
    //
    // Precondition: the stack is either empty or contains an ancestor of the page ID the position
    // lands in.
    fn build_stack(&mut self, page_set: &impl PageSet, position: TriePosition) {
        let new_page_id = position.page_id();
        self.assert_page_in_scope(new_page_id.as_ref());

        self.position = position;
        let Some(page_id) = new_page_id else {
            while !self.stack.is_empty() {
                self.handle_elision_threshold();
            }
            return;
        };

        // push all pages from the given page down to (not including) the target onto the stack.
        // target is either:
        //   - last item in stack (guaranteed ancestor)
        //   - the over-arching parent page (if any)
        //   - or `None`, if we need to push the root page as well.
        let target = self
            .stack
            .last()
            .map(|item| item.page_id.clone())
            .or(self.parent_page.as_ref().map(|p| p.clone()));

        let start_len = self.stack.len();
        let mut cur_ancestor = page_id;
        let mut push_count = 0;
        while Some(&cur_ancestor) != target.as_ref() {
            // UNWRAP: all pages on the path to the terminal are present in the page set.
            let (page, page_origin) = page_set.get(&cur_ancestor).unwrap();

            self.stack.push(StackPage::new::<H>(
                cur_ancestor.clone(),
                CowPage::shared(page),
                PageDiff::default(),
                page_origin,
            ));
            push_count += 1;

            // stop pushing once we reach the root page.
            if cur_ancestor == ROOT_PAGE_ID {
                break;
            }
            cur_ancestor = cur_ancestor.parent_page_id();
        }

        // we pushed onto the stack in descending, so now reverse everything we just pushed to
        // make it ascending.
        self.stack[start_len..start_len + push_count].reverse();
    }

    fn handle_elision_threshold(&mut self) {
        let Some(mut stack_page) = self.stack.pop() else {
            // Nothing to handle.
            return;
        };

        if stack_page.page_id != ROOT_PAGE_ID {
            // Store the updated elided_children field into the page.
            stack_page
                .page
                .set_elided_children(&stack_page.elided_children);
        }

        let push_updated = |output_pages: &mut Vec<_>, updated: StackPage| {
            output_pages.push(UpdatedPage {
                diff: updated.total_diff(),
                page_id: updated.page_id,
                page: updated.page,
                bucket_info: updated.bucket_info.unwrap_or(BucketInfo::Fresh),
            });
        };

        // If the stack is empty or the page is a child of the root,
        // elision and the carrying of elided children do not occur.
        if self.stack.is_empty() || stack_page.page_id.parent_page_id() == ROOT_PAGE_ID {
            push_updated(&mut self.output_pages, stack_page);
            return;
        }

        if let Some(children_leaves_counter) = stack_page
            .children_leaves_counter
            .or(stack_page.prev_children_leaves_counter)
        {
            let page_leaves_counter = count_leaves::<H>(&stack_page.page);

            #[cfg(not(test))]
            let elide = page_leaves_counter + children_leaves_counter < PAGE_ELISION_THRESHOLD;
            #[cfg(test)]
            let elide = page_leaves_counter + children_leaves_counter < PAGE_ELISION_THRESHOLD
                && !self.inhibit_elision;

            if elide {
                // The total number of leaves in the subtree of this pages is lower than the threshold.
                // UNWRAP: The stack has been checked to not be empty.
                let parent_stack_page = self.stack.last_mut().unwrap();

                if let Some(ref mut parent_children_leaves_counter) = parent_stack_page
                    .children_leaves_counter
                    .or(parent_stack_page.prev_children_leaves_counter)
                {
                    let prev_page_leaves_counter = stack_page.page_leaves_counter.unwrap_or(0);
                    let page_delta = page_leaves_counter as i64 - prev_page_leaves_counter as i64;

                    let prev_children_leaves_counter =
                        stack_page.prev_children_leaves_counter.unwrap();
                    let children_delta =
                        children_leaves_counter as i64 - prev_children_leaves_counter as i64;
                    let new_parent_children_leaves_counter =
                        *parent_children_leaves_counter as i64 + page_delta + children_delta;

                    // UNWRAP: page_delta and children_delta, if negative, will always be smaller than
                    // parent_children_leaves_counter. More leaves that what was previously present
                    // cannot be removed.
                    parent_stack_page
                        .children_leaves_counter
                        .replace(new_parent_children_leaves_counter.try_into().unwrap());
                }

                // Elide current page from parent.
                let page_id = &stack_page.page_id;

                // This will never underflow because page_id.depth() would be 0
                // only if page_id is the root and it cannot happen because the stack
                // would have been empty if the last stack item pop was the root.
                let child_index = page_id.child_index_at_level(page_id.depth() - 1);
                parent_stack_page
                    .elided_children
                    .set_elide(child_index.clone(), true);

                // If the page was previously resident in memory we need to clear it.
                // While reconstructed pages do not need this.
                if stack_page.bucket_info.is_some() {
                    stack_page.diff.set_cleared();
                    push_updated(&mut self.output_pages, stack_page);
                }
                return;
            }
        };

        // If either `children_leaves_counter` and its previous value were already `None`
        // or the total number of leaves exceeded the threshold, this needs to be propagated.
        // UNWRAP: The stack has beed checked to not being empty.
        let parent_stack_page = self.stack.last_mut().unwrap();
        parent_stack_page.children_leaves_counter = None;
        parent_stack_page.prev_children_leaves_counter = None;

        // Toggle as not elide the current page from the parent page.
        let page_id = &stack_page.page_id;
        // It does not overflow for the same reason as above.
        let child_index = page_id.child_index_at_level(page_id.depth() - 1);
        parent_stack_page
            .elided_children
            .set_elide(child_index.clone(), false);

        push_updated(&mut self.output_pages, stack_page);
    }
}

/// Index of the first node in the bottom layer of a page.
const BOTTOM_LAYER_START: usize = (1 << DEPTH) - 2;

/// Visit the nodes of a page reachable from its two top nodes, without jumping into child pages.
/// Unused slots can contain garbage, so only reachable nodes are visited.
fn for_each_reachable<H: NodeHasher>(
    node_at: impl Fn(usize) -> Node,
    mut visit: impl FnMut(usize, &Node),
) {
    // A page has DEPTH levels, so depth-first traversal needs at most DEPTH + 1 pending nodes.
    let mut pending = [0usize; DEPTH + 1];
    pending[1] = 1;
    let mut len = 2;
    while len != 0 {
        len -= 1;
        let index = pending[len];
        let node = node_at(index);
        visit(index, &node);
        if index < BOTTOM_LAYER_START && trie::is_internal::<H>(&node) {
            pending[len] = index * 2 + 2;
            pending[len + 1] = index * 2 + 3;
            len += 2;
        }
    }
}

/// Count the number of leaves present *only* in the provided page,
/// without jumping into child pages.
fn count_leaves<H: NodeHasher>(page: &CowPage) -> u64 {
    let mut counter = 0;
    for_each_reachable::<H>(
        |index| page.node(index),
        |_, node| {
            if trie::is_leaf::<H>(node) {
                counter += 1;
            }
        },
    );
    counter
}

/// Reconstruct the elided pages below `position` in `page` (with id `page_id`) from all the
/// key-value pairs present in the elided subtree, sorted by key.
///
/// Returns None if the pages that should be reconstructed are already in the `PageSet`,
/// otherwise, for each reconstructed page: its page_id, the page, the PageDiff of all nodes
/// written, the number of leaves in the page and the number in its child pages.
/// Every reconstructed page records its child pages as elided.
pub fn reconstruct_pages<H: NodeHasher>(
    page: &Page,
    page_id: PageId,
    position: TriePosition,
    page_set: &impl PageSet,
    leaves: &[(KeyPath, ValueHash)],
) -> Option<Vec<(PageId, Page, PageDiff, u64, u64)>> {
    debug_assert!(leaves.windows(2).all(|w| w[0].0 < w[1].0));
    let subtree_root = page.node(position.node_index());
    // UNWRAP: `position` is at the bottom layer of `page_id`, which has child pages.
    let first_page_id = page_id.child_page_id(position.child_page_index()).unwrap();
    if page_set.contains(&first_page_id) {
        return None;
    }

    let mut builder = DirectReconstruction {
        page_set,
        output: Vec::new(),
    };
    let (root, _) = builder.child_page::<H>(first_page_id, position.depth() as usize, leaves);
    assert_eq!(root, subtree_root);
    Some(builder.output)
}

struct DirectReconstruction<'a, P> {
    page_set: &'a P,
    output: Vec<(PageId, Page, PageDiff, u64, u64)>,
}

struct WipPage {
    page_id: PageId,
    page: PageMut,
    diff: PageDiff,
    elided_children: ElidedChildren,
    leaves: u64,
    children_leaves: u64,
}

impl<P: PageSet> DirectReconstruction<'_, P> {
    // Build the page below the node at `base_depth` (which lies in the parent page) from `leaves`,
    // which share the first `base_depth` bits and number at least two. Returns that node and the
    // number of leaves in the new page and its descendants.
    fn child_page<H: NodeHasher>(
        &mut self,
        page_id: PageId,
        base_depth: usize,
        leaves: &[(KeyPath, ValueHash)],
    ) -> (Node, u64) {
        let mut wip = WipPage {
            page: self.page_set.fresh(&page_id),
            page_id,
            diff: PageDiff::default(),
            elided_children: ElidedChildren::new(),
            leaves: 0,
            children_leaves: 0,
        };
        let split = leaves.partition_point(|(k, _)| !k.view_bits::<Msb0>()[base_depth]);
        let left = self.node::<H>(&mut wip, base_depth + 1, 0, &leaves[..split]);
        let right = self.node::<H>(&mut wip, base_depth + 1, 1, &leaves[split..]);
        let root = H::hash_internal(&trie::InternalData { left, right });

        let total = wip.leaves + wip.children_leaves;
        // The parent elided this page, so the leaves below it must be under the threshold.
        assert!(
            total < PAGE_ELISION_THRESHOLD,
            "{total} leaves below an elided page"
        );
        wip.page.set_elided_children(&wip.elided_children);
        self.output.push((
            wip.page_id,
            wip.page.freeze(),
            wip.diff,
            wip.leaves,
            wip.children_leaves,
        ));
        (root, total)
    }

    // Compute and write the node at `depth`, slot `index` of `wip`, over `leaves`.
    fn node<H: NodeHasher>(
        &mut self,
        wip: &mut WipPage,
        depth: usize,
        index: usize,
        leaves: &[(KeyPath, ValueHash)],
    ) -> Node {
        let node = match leaves {
            [] => TERMINATOR,
            [(key_path, value_hash)] => {
                wip.leaves += 1;
                H::hash_leaf(&trie::LeafData {
                    key_path: *key_path,
                    value_hash: *value_hash,
                })
            }
            _ if index >= BOTTOM_LAYER_START => {
                let child_index = ChildPageIndex::new((index - BOTTOM_LAYER_START) as u8)
                    .expect("bottom layer index");
                // UNWRAP: a bottom-layer node with two leaves below it never exceeds the page depth.
                let child_page_id = wip.page_id.child_page_id(child_index.clone()).unwrap();
                let (node, total) = self.child_page::<H>(child_page_id, depth, leaves);
                wip.elided_children.set_elide(child_index, true);
                wip.children_leaves += total;
                node
            }
            _ => {
                let split = leaves.partition_point(|(k, _)| !k.view_bits::<Msb0>()[depth]);
                let left = self.node::<H>(wip, depth + 1, index * 2 + 2, &leaves[..split]);
                let right = self.node::<H>(wip, depth + 1, index * 2 + 3, &leaves[split..]);
                H::hash_internal(&trie::InternalData { left, right })
            }
        };
        wip.page.set_node(index, node);
        wip.diff.set_changed(index);
        node
    }
}

#[cfg(test)]
mod tests {
    use super::{
        trie, Node, NodeHasher, Output, PageSet, PageWalker, TriePosition, UpdatedPage,
        ROOT_PAGE_ID,
    };
    use crate::{
        hasher::Blake3Hasher,
        io::PagePool,
        merkle::{page_set::PageOrigin, ElidedChildren},
        page_cache::{Page, PageMut, NODES_PER_PAGE},
        page_diff::PageDiff,
    };
    use bitvec::prelude::*;
    use imbl::HashMap;
    use nomt_core::page_id::{ChildPageIndex, PageId, PageIdsIterator};

    macro_rules! trie_pos {
        ($($t:tt)+) => {
            TriePosition::from_bitslice(bits![u8, Msb0; $($t)+])
        }
    }

    macro_rules! key_path {
        ($($t:tt)+) => {{
            let mut path = [0u8; 32];
            let slice = bits![u8, Msb0; $($t)+];
            path.view_bits_mut::<Msb0>()[..slice.len()].copy_from_bitslice(&slice);
            path
        }}
    }

    fn val(i: u8) -> [u8; 32] {
        [i; 32]
    }

    struct MockPageSet {
        page_pool: PagePool,
        inner: HashMap<PageId, Page>,
        reconstructed: HashMap<PageId, (Page, PageOrigin)>,
        // Fill fresh pages with internal-looking nodes, like unzeroed pool pages.
        garbage_fresh: bool,
    }

    impl Default for MockPageSet {
        fn default() -> Self {
            let page_pool = PagePool::new();
            let mut inner = HashMap::new();
            let reconstructed = HashMap::new();
            inner.insert(
                ROOT_PAGE_ID,
                PageMut::pristine_empty(&page_pool, &ROOT_PAGE_ID).freeze(),
            );
            MockPageSet {
                page_pool,
                inner,
                reconstructed,
                garbage_fresh: false,
            }
        }
    }

    impl MockPageSet {
        fn apply(&mut self, updates: Vec<UpdatedPage>) {
            for page in updates {
                self.inner.insert(page.page_id, page.page.freeze());
            }
        }

        fn insert_reconstructed(&mut self, pages: Vec<(PageId, Page, PageDiff, u64, u64)>) {
            for (page_id, page, diff, page_leaves_counter, children_leaves_counter) in pages {
                let origin = PageOrigin::Reconstructed {
                    page_leaves_counter,
                    children_leaves_counter,
                    diff,
                };
                self.reconstructed.insert(page_id, (page, origin));
            }
        }
    }

    impl PageSet for MockPageSet {
        fn fresh(&self, page_id: &PageId) -> PageMut {
            let mut page = PageMut::pristine_empty(&self.page_pool, page_id);
            if self.garbage_fresh {
                for index in 0..NODES_PER_PAGE {
                    page.set_node(index, [0x01; 32]);
                }
            }
            page
        }

        fn contains(&self, page_id: &PageId) -> bool {
            self.inner.contains_key(page_id)
        }

        fn get(&self, page_id: &PageId) -> Option<(Page, PageOrigin)> {
            if let Some(res) = self.reconstructed.get(page_id) {
                return Some(res.clone());
            };

            self.inner.get(page_id).map(|p| {
                (
                    p.clone(),
                    PageOrigin::Reconstructed {
                        page_leaves_counter: 0,
                        children_leaves_counter: 0,
                        diff: PageDiff::default(),
                    },
                )
            })
        }

        fn insert(&mut self, page_id: PageId, page: Page, _page_origin: PageOrigin) {
            self.inner.insert(page_id, page);
        }
    }

    #[test]
    #[should_panic]
    fn advance_backwards_panics() {
        let root = trie::TERMINATOR;
        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);

        let trie_pos_a = trie_pos![1];
        let trie_pos_b = trie_pos![0];
        walker.advance(trie_pos_a);
        walker.advance(trie_pos_b);
    }

    #[test]
    #[should_panic]
    fn advance_same_panics() {
        let root = trie::TERMINATOR;
        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        let trie_pos_a = trie_pos![0];
        walker.advance(trie_pos_a.clone());
        walker.advance(trie_pos_a);
    }

    #[test]
    #[should_panic]
    fn advance_to_parent_page_panics() {
        let root = trie::TERMINATOR;
        let mut walker = PageWalker::<Blake3Hasher>::new(root, Some(ROOT_PAGE_ID));
        let trie_pos_a = trie_pos![0, 0, 0, 0, 0, 0];
        walker.advance(trie_pos_a);
    }

    #[test]
    #[should_panic]
    fn advance_to_root_with_parent_page_panics() {
        let root = trie::TERMINATOR;
        let mut walker = PageWalker::<Blake3Hasher>::new(root, Some(ROOT_PAGE_ID));
        walker.advance(TriePosition::new());
    }

    #[test]
    fn compacts_and_updates_root_single_page() {
        let root = trie::TERMINATOR;
        let page_set = MockPageSet::default();

        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        let trie_pos_a = trie_pos![0, 0];
        walker.advance_and_replace(
            &page_set,
            trie_pos_a,
            vec![
                (key_path![0, 0, 1, 0], val(1)),
                (key_path![0, 0, 1, 1], val(2)),
            ],
        );

        let trie_pos_b = trie_pos![0, 1];
        walker.advance(trie_pos_b);

        let trie_pos_c = trie_pos![1];
        walker.advance_and_replace(
            &page_set,
            trie_pos_c,
            vec![(key_path![1, 0], val(3)), (key_path![1, 1], val(4))],
        );

        match walker.conclude() {
            Output::Root(new_root, diffs) => {
                assert_eq!(
                    new_root,
                    nomt_core::update::build_trie::<Blake3Hasher>(
                        0,
                        vec![
                            (key_path![0, 0, 1, 0], val(1)),
                            (key_path![0, 0, 1, 1], val(2)),
                            (key_path![1, 0], val(3)),
                            (key_path![1, 1], val(4))
                        ],
                        |_| {}
                    )
                );
                assert_eq!(diffs.len(), 1);
                assert_eq!(&diffs[0].page_id, &ROOT_PAGE_ID);
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn compacts_and_updates_root_multiple_pages() {
        let root = trie::TERMINATOR;
        let mut page_set = MockPageSet::default();

        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        walker.set_inhibit_elision();

        walker.advance_and_replace(
            &page_set,
            TriePosition::new(),
            vec![
                (key_path![0, 1, 0, 1, 1, 0], val(1)),
                (key_path![0, 1, 0, 1, 1, 1], val(2)),
            ],
        );

        match walker.conclude() {
            Output::Root(_, updates) => {
                page_set.apply(updates);
            }
            _ => unreachable!(),
        }

        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        walker.set_inhibit_elision();

        walker.advance_and_replace(
            &page_set,
            trie_pos![0, 1, 0, 1, 1, 0],
            vec![
                (key_path![0, 1, 0, 1, 1, 0], val(1)),
                (key_path![0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0], val(3)),
                (key_path![0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1], val(4)),
            ],
        );

        match walker.conclude() {
            Output::Root(new_root, updates) => {
                assert_eq!(
                    new_root,
                    nomt_core::update::build_trie::<Blake3Hasher>(
                        0,
                        vec![
                            (key_path![0, 1, 0, 1, 1, 0], val(1)),
                            (key_path![0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0], val(3)),
                            (key_path![0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1], val(4)),
                            (key_path![0, 1, 0, 1, 1, 1], val(2)),
                        ],
                        |_| {}
                    )
                );
                assert_eq!(updates.len(), 3);
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn multiple_pages_compacts_up_to_root() {
        let root = trie::TERMINATOR;
        let mut page_set = MockPageSet::default();

        let leaf_a_key_path = key_path![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let leaf_b_pos = trie_pos![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        let leaf_b_key_path = key_path![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        let leaf_c_pos = trie_pos![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0];
        let leaf_c_key_path = key_path![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0];
        let leaf_d_pos = trie_pos![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
        let leaf_d_key_path = key_path![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
        let leaf_e_pos = trie_pos![0, 1, 0, 1, 0, 1, 0, 0, 0, 0];
        let leaf_e_key_path = key_path![0, 1, 0, 1, 0, 1, 0, 0, 0, 0];
        let leaf_f_pos = trie_pos![0, 1, 0, 1, 0, 1, 0, 0, 0, 1];
        let leaf_f_key_path = key_path![0, 1, 0, 1, 0, 1, 0, 0, 0, 1];

        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        walker.set_inhibit_elision();
        walker.advance_and_replace(
            &page_set,
            TriePosition::new(),
            vec![
                (leaf_a_key_path, val(1)),
                (leaf_b_key_path, val(2)),
                (leaf_c_key_path, val(3)),
                (leaf_d_key_path, val(4)),
                (leaf_e_key_path, val(5)),
                (leaf_f_key_path, val(6)),
            ],
        );

        let new_root = match walker.conclude() {
            Output::Root(new_root, diffs) => {
                page_set.apply(diffs);
                new_root
            }
            _ => unreachable!(),
        };

        let mut walker = PageWalker::<Blake3Hasher>::new(new_root, None);
        walker.set_inhibit_elision();

        walker.advance_and_replace(&page_set, leaf_b_pos, vec![]);
        walker.advance_and_replace(&page_set, leaf_c_pos, vec![]);
        walker.advance_and_replace(&page_set, leaf_d_pos, vec![]);
        walker.advance_and_replace(&page_set, leaf_e_pos, vec![]);
        walker.advance_and_replace(&page_set, leaf_f_pos, vec![]);

        match walker.conclude() {
            Output::Root(new_root, diffs) => {
                assert_eq!(
                    new_root,
                    nomt_core::update::build_trie::<Blake3Hasher>(
                        0,
                        vec![(leaf_a_key_path, val(1)),],
                        |_| {}
                    )
                );
                assert_eq!(diffs.len(), 7);
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn sets_child_page_roots() {
        let root = trie::TERMINATOR;
        let mut page_set = MockPageSet::default();

        let mut walker = PageWalker::<Blake3Hasher>::new(root, Some(ROOT_PAGE_ID));
        let trie_pos_a = trie_pos![0, 0, 0, 0, 0, 0, 0];
        let trie_pos_b = trie_pos![0, 0, 0, 0, 0, 0, 1];
        let trie_pos_c = trie_pos![0, 0, 0, 0, 0, 1, 0];
        let trie_pos_d = trie_pos![0, 0, 0, 0, 0, 1, 1];
        let page_id_a = trie_pos![0, 0, 0, 0, 0, 0, 0].page_id().unwrap();
        let page_id_b = trie_pos![0, 0, 0, 0, 0, 1, 0].page_id().unwrap();
        page_set.inner.insert(
            page_id_a.clone(),
            PageMut::pristine_empty(&page_set.page_pool, &page_id_a).freeze(),
        );
        page_set.inner.insert(
            page_id_b.clone(),
            PageMut::pristine_empty(&page_set.page_pool, &page_id_b).freeze(),
        );

        walker.advance_and_replace(
            &page_set,
            trie_pos_a,
            vec![(key_path![0, 0, 0, 0, 0, 0, 0], val(1))],
        );

        walker.advance_and_replace(
            &page_set,
            trie_pos_b,
            vec![(key_path![0, 0, 0, 0, 0, 0, 1], val(2))],
        );

        walker.advance_and_replace(
            &page_set,
            trie_pos_c,
            vec![(key_path![0, 0, 0, 0, 0, 1, 0], val(3))],
        );

        walker.advance_and_replace(
            &page_set,
            trie_pos_d,
            vec![(key_path![0, 0, 0, 0, 0, 1, 1], val(4))],
        );

        match walker.conclude() {
            Output::ChildPageRoots(page_roots, diffs) => {
                assert_eq!(page_roots.len(), 2);
                assert_eq!(diffs.len(), 2);
                let left_page_id = ROOT_PAGE_ID
                    .child_page_id(ChildPageIndex::new(0).unwrap())
                    .unwrap();
                let right_page_id = ROOT_PAGE_ID
                    .child_page_id(ChildPageIndex::new(1).unwrap())
                    .unwrap();

                let diffed_ids = diffs.iter().map(|p| p.page_id.clone()).collect::<Vec<_>>();
                assert!(diffed_ids.contains(&left_page_id));
                assert!(diffed_ids.contains(&right_page_id));
                assert_eq!(page_roots[0].0, trie_pos![0, 0, 0, 0, 0, 0]);
                assert_eq!(page_roots[1].0, trie_pos![0, 0, 0, 0, 0, 1]);

                assert_eq!(
                    page_roots[0].1,
                    nomt_core::update::build_trie::<Blake3Hasher>(
                        6,
                        vec![
                            (key_path![0, 0, 0, 0, 0, 0, 0], val(1)),
                            (key_path![0, 0, 0, 0, 0, 0, 1], val(2)),
                        ],
                        |_| {}
                    )
                );

                assert_eq!(
                    page_roots[1].1,
                    nomt_core::update::build_trie::<Blake3Hasher>(
                        6,
                        vec![
                            (key_path![0, 0, 0, 0, 0, 1, 0], val(3)),
                            (key_path![0, 0, 0, 0, 0, 1, 1], val(4)),
                        ],
                        |_| {}
                    )
                );
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn tracks_sibling_prev_values() {
        let root = trie::TERMINATOR;
        let mut page_set = MockPageSet::default();

        let path_1 = key_path![0, 0, 0, 0];
        let path_2 = key_path![1, 0, 0, 0];
        let path_3 = key_path![1, 1, 0, 0];
        let path_4 = key_path![1, 1, 1, 0];
        let path_5 = key_path![1, 1, 1, 1];

        // first build a trie with these 5 key-value pairs. it happens to have the property that
        // all the "left" nodes are leaves.
        let root = {
            let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
            walker.advance_and_replace(
                &page_set,
                TriePosition::new(),
                vec![
                    (path_1, val(1)),
                    (path_2, val(2)),
                    (path_3, val(3)),
                    (path_4, val(4)),
                    (path_5, val(5)),
                ],
            );

            match walker.conclude() {
                Output::Root(new_root, diffs) => {
                    page_set.apply(diffs);
                    new_root
                }
                _ => unreachable!(),
            }
        };

        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);

        let node_hash = |key_path, val| {
            Blake3Hasher::hash_leaf(&trie::LeafData {
                key_path,
                value_hash: val,
            })
        };

        let expected_siblings = vec![
            (node_hash(path_1, val(1)), 1),
            (node_hash(path_2, val(2)), 2),
            (node_hash(path_3, val(3)), 3),
            (node_hash(path_4, val(4)), 4),
        ];

        // replace those leaf nodes one at a time.
        // the sibling stack will be populated as we go.

        walker.advance_and_replace(
            &page_set,
            TriePosition::from_path_and_depth(path_1, 4),
            vec![(path_1, val(11))],
        );
        assert_eq!(walker.siblings(), &expected_siblings[..0]);

        walker.advance_and_replace(
            &page_set,
            TriePosition::from_path_and_depth(path_2, 4),
            vec![(path_2, val(12))],
        );
        assert_eq!(walker.siblings(), &expected_siblings[..1]);

        walker.advance_and_replace(
            &page_set,
            TriePosition::from_path_and_depth(path_3, 4),
            vec![(path_3, val(13))],
        );
        assert_eq!(walker.siblings(), &expected_siblings[..2]);

        walker.advance_and_replace(
            &page_set,
            TriePosition::from_path_and_depth(path_4, 4),
            vec![(path_4, val(14))],
        );
        assert_eq!(walker.siblings(), &expected_siblings[..3]);

        walker.advance_and_replace(
            &page_set,
            TriePosition::from_path_and_depth(path_5, 4),
            vec![(path_5, val(15))],
        );
        assert_eq!(walker.siblings(), &expected_siblings[..4]);
    }

    #[test]
    fn internal_node_zeroes_sibling() {
        let root = trie::TERMINATOR;
        let mut page_set = MockPageSet::default();

        // this is going to create new leaves, with internal nodes going up to the root.
        let leaf_1 = key_path![0, 0, 0, 0, 0, 0, 0, 0];
        let leaf_2 = key_path![0, 0, 0, 0, 0, 0, 0, 1];

        let terminator_1 = TriePosition::from_path_and_depth(key_path![1], 1);
        let terminator_2 = TriePosition::from_path_and_depth(key_path![0, 1], 2);
        let terminator_3 = TriePosition::from_path_and_depth(key_path![0, 0, 1], 3);
        let terminator_4 = TriePosition::from_path_and_depth(key_path![0, 0, 0, 1], 4);
        let terminator_5 = TriePosition::from_path_and_depth(key_path![0, 0, 0, 0, 1], 5);
        let terminator_6 = TriePosition::from_path_and_depth(key_path![0, 0, 0, 0, 0, 1], 6);
        let terminator_7 = TriePosition::from_path_and_depth(key_path![0, 0, 0, 0, 0, 0, 1], 7);

        let mut root_page = PageMut::pristine_empty(&page_set.page_pool, &ROOT_PAGE_ID);
        let mut page1 =
            PageMut::pristine_empty(&page_set.page_pool, &terminator_7.page_id().unwrap());

        // we place garbage in all the sibling positions for those internal  nodes.
        {
            let garbage: Node = val(69);

            root_page.set_node(terminator_1.node_index(), garbage);
            root_page.set_node(terminator_2.node_index(), garbage);
            root_page.set_node(terminator_3.node_index(), garbage);
            root_page.set_node(terminator_4.node_index(), garbage);
            root_page.set_node(terminator_5.node_index(), garbage);
            root_page.set_node(terminator_6.node_index(), garbage);
            page1.set_node(terminator_7.node_index(), garbage);
        }

        page_set.inner.insert(ROOT_PAGE_ID, root_page.freeze());
        page_set
            .inner
            .insert(terminator_7.page_id().unwrap(), page1.freeze());

        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);

        walker.advance_and_replace(
            &page_set,
            TriePosition::new(),
            vec![(leaf_1, val(1)), (leaf_2, val(2))],
        );

        match walker.conclude() {
            Output::Root(_, diffs) => {
                page_set.apply(diffs);
            }
            _ => panic!(),
        }

        let root_page = page_set.inner.get(&ROOT_PAGE_ID).unwrap();
        let page1 = page_set
            .inner
            .get(&terminator_7.page_id().unwrap())
            .unwrap();

        // building the internal nodes must zero the garbage slots, now, anything reachable from the
        // root is consistent.
        {
            assert_eq!(root_page.node(terminator_1.node_index()), trie::TERMINATOR);
            assert_eq!(root_page.node(terminator_2.node_index()), trie::TERMINATOR);
            assert_eq!(root_page.node(terminator_3.node_index()), trie::TERMINATOR);
            assert_eq!(root_page.node(terminator_4.node_index()), trie::TERMINATOR);
            assert_eq!(root_page.node(terminator_5.node_index()), trie::TERMINATOR);
            assert_eq!(root_page.node(terminator_6.node_index()), trie::TERMINATOR);
            assert_eq!(page1.node(terminator_7.node_index()), trie::TERMINATOR);
        }
    }

    #[test]
    fn clear_bit_set_on_erased_page() {
        let root = trie::TERMINATOR;
        let mut page_set = MockPageSet::default();

        let leaf_a_key_path = key_path![0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0];
        let leaf_b_key_path = key_path![0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
        let leaf_c_key_path = key_path![0, 0, 1, 0, 0, 0, 0];

        let leaf_b_pos = trie_pos![0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
        let leaf_c_pos = trie_pos![0, 0, 1, 0, 0, 0, 0];

        let mut page_id_iter = PageIdsIterator::new(leaf_a_key_path);
        let root_page = page_id_iter.next().unwrap();
        let page_id_1 = page_id_iter.next().unwrap();
        let page_id_2 = page_id_iter.next().unwrap();

        let root = {
            let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
            walker.set_inhibit_elision();
            walker.advance_and_replace(
                &page_set,
                TriePosition::new(),
                vec![
                    (leaf_a_key_path, val(1)),
                    (leaf_b_key_path, val(2)),
                    (leaf_c_key_path, val(3)),
                ],
            );

            match walker.conclude() {
                Output::Root(new_root, diffs) => {
                    page_set.apply(diffs);
                    new_root
                }
                _ => unreachable!(),
            }
        };

        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        walker.set_inhibit_elision();

        // Remove leaf B. This should clear page 2.
        walker.advance_and_replace(&page_set, leaf_b_pos, vec![]);

        let root = match walker.conclude() {
            Output::Root(new_root, updates) => {
                let diffs: HashMap<PageId, PageDiff> = updates
                    .iter()
                    .map(|p| (p.page_id.clone(), p.diff.clone()))
                    .collect();
                assert!(diffs.get(&page_id_2).unwrap().cleared());
                page_set.apply(updates);
                new_root
            }
            _ => unreachable!(),
        };

        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);

        // Now removing leaf C will clear page 1 and the root page.
        walker.advance_and_replace(&page_set, leaf_c_pos, vec![]);

        match walker.conclude() {
            Output::Root(_new_root, updates) => {
                let diffs: HashMap<PageId, PageDiff> = updates
                    .iter()
                    .map(|p| (p.page_id.clone(), p.diff.clone()))
                    .collect();
                assert!(diffs.get(&root_page).unwrap().cleared());
                assert!(diffs.get(&page_id_1).unwrap().cleared());
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn clear_bit_updated_correctly_within_same_page_walker_pass() {
        let root = trie::TERMINATOR;
        let mut page_set = MockPageSet::default();

        // Leaves a and b are siblings at positions 2 and 3 on page `page_id_1`.
        // Upon deletion, the page walker will compact up, clearing the page diff
        // at the top of the stack. The insertion of leaves c and d will populate
        // page_id_1 with internal nodes, expecting to erase the clear bit.
        // Finally, leaves will be placed on `page_id_2`.
        let leaf_a_key_path = key_path![0, 0, 1, 0, 1, 0, 0, 0];
        let leaf_b_key_path = key_path![0, 0, 1, 0, 1, 0, 0, 1];
        let a_pos = trie_pos![0, 0, 1, 0, 1, 0, 0, 0];
        let b_pos = trie_pos![0, 0, 1, 0, 1, 0, 0, 1];
        let leaf_c_key_path = key_path![0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0];
        let leaf_d_key_path = key_path![0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1];
        let cd_pos = trie_pos![0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1];

        let mut page_id_iter = PageIdsIterator::new(leaf_c_key_path);
        page_id_iter.next(); // root
        let page_id_1 = page_id_iter.next().unwrap();
        let page_id_2 = page_id_iter.next().unwrap();

        let root = {
            let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
            walker.set_inhibit_elision();
            walker.advance_and_replace(
                &page_set,
                TriePosition::new(),
                vec![(leaf_a_key_path, val(1)), (leaf_b_key_path, val(2))],
            );

            let Output::Root(new_root, updates) = walker.conclude() else {
                panic!();
            };

            let diffs: HashMap<PageId, PageDiff> = updates
                .iter()
                .map(|p| (p.page_id.clone(), p.diff.clone()))
                .collect();
            let diff = diffs.get(&page_id_1).unwrap().clone();
            let mut expected_diff = PageDiff::default();
            expected_diff.set_changed(0);
            expected_diff.set_changed(1); // the sibling is zeroed
            expected_diff.set_changed(2);
            expected_diff.set_changed(3);
            assert_eq!(diff, expected_diff);

            page_set.apply(updates);
            new_root
        };

        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        walker.set_inhibit_elision();

        walker.advance_and_replace(&page_set, a_pos, vec![]);
        walker.advance_and_replace(&page_set, b_pos, vec![]);
        // During this step, the clear bit is set during the first compaction
        // and later it is expected to be removed.
        walker.advance_and_replace(
            &page_set,
            cd_pos,
            vec![(leaf_c_key_path, val(3)), (leaf_d_key_path, val(4))],
        );

        let Output::Root(_new_root, updates) = walker.conclude() else {
            panic!();
        };
        // No page is expected to be cleared.
        let diffs: HashMap<PageId, PageDiff> = updates
            .iter()
            .map(|p| (p.page_id.clone(), p.diff.clone()))
            .collect();
        assert!(!diffs.get(&page_id_1).unwrap().cleared());
        assert!(!diffs.get(&page_id_2).unwrap().cleared());
    }

    #[test]
    fn count_leaves() {
        let root = trie::TERMINATOR;
        let page_set = MockPageSet::default();

        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        walker.advance_and_replace(
            &page_set,
            TriePosition::new(),
            vec![
                (key_path![0, 0, 0, 0, 0], val(1)),
                (key_path![0, 0, 0, 1], val(2)),
                (key_path![0, 0, 1, 0, 0], val(3)),
                (key_path![0, 0, 1, 0, 1, 0], val(4)),
                (key_path![0, 0, 1, 0, 1, 1], val(5)),
                (key_path![0, 1, 0, 0], val(6)),
                (key_path![0, 1, 0, 1], val(7)),
                (key_path![1, 0], val(8)),
                (key_path![1, 1, 0, 0], val(9)),
                (key_path![1, 1, 0, 1, 0], val(10)),
                (key_path![1, 1, 0, 1, 1, 0], val(11)),
                (key_path![1, 1, 0, 1, 1, 1], val(12)),
                (key_path![1, 1, 1, 0], val(13)),
            ],
        );

        match walker.conclude() {
            Output::Root(_, diffs) => {
                assert_eq!(diffs.len(), 1);
                let n_leaves = super::count_leaves::<Blake3Hasher>(&diffs[0].page);
                assert_eq!(13, n_leaves);
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn count_cumulative_leaves() {
        let root = trie::TERMINATOR;
        let mut page_set = MockPageSet::default();

        // Build pages in the first two layers.
        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        walker.set_inhibit_elision();

        #[rustfmt::skip]
        walker.advance_and_replace(
            &page_set,
            TriePosition::new(),
            vec![
                (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0], val(1),),
                (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1], val(2),),
            ],
        );

        let Output::Root(root, updates) = walker.conclude() else {
            unreachable!();
        };

        page_set.apply(updates);

        // Construct leaves in multiple pages and make sure the parent page's leaves counter has been updated correctly.
        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        #[rustfmt::skip]
        walker.advance_and_replace(
            &page_set,
            trie_pos![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
            vec![
                // [8, 8, 8, 16] 2 leaves
                (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], val(1),),
                (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1], val(2),),

                // [8, 8, 8, 17] 3 leaves
                (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0], val(3),),
                (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0], val(3),),
                (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1], val(4),),

                // [8, 8, 8] 1 leaf
                (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1], val(5),),

                // [8, 8, 8, 49] 3 leaves
                (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0], val(6),),
                (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0], val(7),),
                (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1], val(8),),
            ],
        );

        let stack_top = walker.stack.last().unwrap();
        assert_eq!(stack_top.children_leaves_counter, Some(9));
    }

    #[test]
    fn cumulative_delta_leaves() {
        let root = trie::TERMINATOR;
        let mut page_set = MockPageSet::default();

        // Build pages in the first two layers.
        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);

        #[rustfmt::skip]
        let ops1 = vec![
            // [8] 2 leaves
            (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0], val(1),),
            (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1], val(2),),
        ];

        #[rustfmt::skip]
        let ops2 = vec![
            // [8, 8, 16] 2 leaves
            (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], val(1),),
            (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1], val(2),),
            // [8, 8, 17] 3 leaves
            (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0], val(3),),
            (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0], val(3),),
            (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1], val(4),),
            // [8, 8] 1 leaf
            (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1], val(5),),
            // [8, 8, 49] 3 leaves
            (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0], val(6),),
            (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0], val(7),),
            (key_path![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1], val(8),),
        ];

        walker.advance_and_replace(
            &page_set,
            TriePosition::new(),
            [ops1.clone(), ops2.clone()].concat(),
        );

        let Output::Root(root, updates) = walker.conclude() else {
            unreachable!();
        };

        page_set.apply(updates);

        let page_id = trie_pos![0, 0, 1, 0, 0, 0, 0].page_id().unwrap();
        let (page, _) = page_set.get(&page_id).unwrap();
        let position = trie_pos![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0];
        let pages =
            super::reconstruct_pages::<Blake3Hasher>(&page, page_id, position, &page_set, &ops2)
                .unwrap();
        page_set.insert_reconstructed(pages);

        // Construct leaves in multiple pages and make sure the parent page's leaves counter has been updated correctly.
        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        #[rustfmt::skip]
        walker.advance_and_replace(
            &page_set,
            // [8, 8, 16] 0 leaf
            trie_pos![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            vec![],
        );
        #[rustfmt::skip]
        walker.advance_and_replace(
            &page_set,
            // [8, 8, 16] 0 leaf
            trie_pos![ 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1],
            vec![],
        );
        walker.advance_and_replace(
            &page_set,
            // [8, 8, 17] 2 leaf
            trie_pos![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
            vec![],
        );
        #[rustfmt::skip]
        walker.advance_and_replace(
            &page_set,
            trie_pos![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0],
            vec![
                // [8, 8, 49] 4 leaf
                (key_path![ 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0], val(11),),
                (key_path![ 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1], val(12),),
            ],
        );
        #[rustfmt::skip]
        walker.advance(
            trie_pos![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1],
        );

        let stack_top = walker.stack.last().unwrap();
        assert_eq!(stack_top.children_leaves_counter, Some(6));
    }

    #[test]
    fn cumulative_delta_children() {
        let root = trie::TERMINATOR;
        let mut page_set = MockPageSet::default();

        // Build pages in the first two layers.
        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);

        #[rustfmt::skip]
        let ops = vec![
            // [21, 21] 1 leaves
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0], val(1),),
            //(key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], val(2),),

            // [21, 21, 21, 0] 4 leaves
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], val(2),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0], val(3),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0], val(4),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1], val(4),),

            // [21, 21, 21] 1 leaves
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], val(8),),

            // [21, 21, 21, 63] 3 leaves
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0], val(5),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1], val(6),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1], val(7),),
        ];

        walker.advance_and_replace(&page_set, TriePosition::new(), ops.clone());

        let Output::Root(root, updates) = walker.conclude() else {
            unreachable!();
        };
        page_set.apply(updates);

        let page_id = trie_pos![0, 1, 0, 1, 0, 1, 0].page_id().unwrap();
        let (page, _) = page_set.get(&page_id).unwrap();
        let position = trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
        let pages =
            super::reconstruct_pages::<Blake3Hasher>(&page, page_id, position, &page_set, &ops)
                .unwrap();
        page_set.insert_reconstructed(pages);

        // Construct leaves in multiple pages and make sure the parent page's leaves counter has been updated correctly.
        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        #[rustfmt::skip]
        walker.advance_and_replace(
            &page_set,
            // [21, 21, 21, 0] 3 leaves
            trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0],
            vec![],
        );
        #[rustfmt::skip]
        walker.advance_and_replace(
            &page_set,
            trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            vec![
                // [21, 21, 21] 2 leaves
                (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0], val(11),),
                (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1], val(12),),
            ],
        );
        #[rustfmt::skip]
        walker.advance_and_replace(
            &page_set,
            trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1],
            vec![
                // [21, 21, 21, 63] 5 leaves
                (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0], val(11),),
                (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1 ,0], val(12),),
                (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1], val(12),),
            ],
        );
        #[rustfmt::skip]
        walker.advance(
            trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1],
        );

        let stack_top = walker.stack.last().unwrap();
        assert_eq!(stack_top.children_leaves_counter, Some(10));
    }

    #[test]
    fn delete_chain_of_elided_pages() {
        let root = trie::TERMINATOR;
        let mut page_set = MockPageSet::default();

        // Build pages in the first two layers.
        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);

        #[rustfmt::skip]
        let ops = vec![
            // [21, 21] 1 leaves
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0], val(1),),

            // [21, 21, 21, 21, 0] 4 leaves
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], val(2),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0], val(3),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0], val(4),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1], val(4),),

            // [21, 21, 21, 21] 1 leaves
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], val(8),),

            // [21, 21, 21, 21, 63] 3 leaves
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0], val(5),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1], val(6),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1], val(7),),
        ];

        walker.advance_and_replace(&page_set, TriePosition::new(), ops.clone());

        let Output::Root(root, updates) = walker.conclude() else {
            unreachable!();
        };
        page_set.apply(updates);

        let page_id = trie_pos![0, 1, 0, 1, 0, 1, 0].page_id().unwrap();
        let (page, _) = page_set.get(&page_id).unwrap();
        let position = trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
        let pages =
            super::reconstruct_pages::<Blake3Hasher>(&page, page_id, position, &page_set, &ops)
                .unwrap();
        page_set.insert_reconstructed(pages);

        // Construct leaves in multiple pages and make sure the parent page's leaves counter has been updated correctly.
        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        let mut delete_leaf = |trie_pos| {
            walker.advance_and_replace(&page_set, trie_pos, vec![]);
        };

        #[rustfmt::skip]
        let leaf_positions = vec![
            trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0],
            trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0],
            trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1],
            trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0],
            trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1],
            trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        ];

        for trie_pos in leaf_positions {
            delete_leaf(trie_pos);
        }

        #[rustfmt::skip]
        walker.advance(
            trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1],
        );

        let stack_top = walker.stack.last().unwrap();
        assert_eq!(stack_top.children_leaves_counter, Some(0));
    }

    // Slots below a leaf of a reconstructed page are never written. Updating the trie after
    // reconstruction must not depend on what they hold.
    #[test]
    fn update_after_reconstruction_ignores_unused_slots() {
        #[rustfmt::skip]
        let ops = vec![
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0], val(1),),
            // Leaf at depth 31.
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], val(2),),
            // Leaf at depth 32.
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0], val(3),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0], val(4),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1], val(5),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], val(6),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0], val(7),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1], val(8),),
            (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1], val(9),),
        ];
        #[rustfmt::skip]
        let new_key = (key_path![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1], val(10));

        let mut page_set = MockPageSet::default();
        let mut walker = PageWalker::<Blake3Hasher>::new(trie::TERMINATOR, None);
        walker.advance_and_replace(&page_set, TriePosition::new(), ops.clone());
        let Output::Root(root, updates) = walker.conclude() else {
            unreachable!();
        };
        page_set.apply(updates);

        page_set.garbage_fresh = true;
        let page_id = trie_pos![0, 1, 0, 1, 0, 1, 0].page_id().unwrap();
        let (page, _) = page_set.get(&page_id).unwrap();
        let position = trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
        let pages =
            super::reconstruct_pages::<Blake3Hasher>(&page, page_id, position, &page_set, &ops)
                .unwrap();
        page_set.insert_reconstructed(pages);

        // Delete the depth-31 leaf, and split the depth-32 leaf into two leaves at depth 33,
        // which lands in slots that were never written.
        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        #[rustfmt::skip]
        walker.advance_and_replace(
            &page_set,
            trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            vec![],
        );
        #[rustfmt::skip]
        walker.advance_and_replace(
            &page_set,
            trie_pos![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0],
            vec![ops[2], new_key],
        );
        let Output::Root(updated_root, _) = walker.conclude() else {
            unreachable!();
        };

        let mut expected_ops = ops.clone();
        expected_ops.remove(1);
        expected_ops.insert(2, new_key);
        let mut walker = PageWalker::<Blake3Hasher>::new(trie::TERMINATOR, None);
        walker.advance_and_replace(&MockPageSet::default(), TriePosition::new(), expected_ops);
        let Output::Root(expected_root, _) = walker.conclude() else {
            unreachable!();
        };
        assert_eq!(updated_root, expected_root);
    }

    #[test]
    #[should_panic(expected = "leaves below an elided page")]
    fn reconstruct_rejects_subtree_over_threshold() {
        let leaves: Vec<_> = (0..super::PAGE_ELISION_THRESHOLD as u8)
            .map(|i| {
                let mut key_path = [0u8; 32];
                key_path[1] = i;
                (key_path, val(i))
            })
            .collect();
        let page_set = MockPageSet::default();
        let mut walker = PageWalker::<Blake3Hasher>::new(trie::TERMINATOR, None);
        walker.advance_and_replace(&page_set, TriePosition::new(), leaves.clone());
        let Output::Root(_, updates) = walker.conclude() else {
            unreachable!();
        };
        let root_page = updates
            .into_iter()
            .find(|update| update.page_id == ROOT_PAGE_ID)
            .unwrap()
            .page
            .freeze();

        super::reconstruct_pages::<Blake3Hasher>(
            &root_page,
            ROOT_PAGE_ID,
            trie_pos![0, 0, 0, 0, 0, 0],
            &page_set,
            &leaves,
        );
    }

    #[test]
    fn reconstruct_pages() {
        let root = trie::TERMINATOR;
        let mut page_set = MockPageSet::default();

        #[rustfmt::skip]
        let ops = vec![
                (key_path![0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], val(1),),
                (key_path![0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], val(2),),
                (key_path![0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0], val(3),),
                (key_path![0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1], val(4),),
                (key_path![0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0], val(5),),
                (key_path![0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1], val(6),),
                (key_path![0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0], val(7),),
                (key_path![0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1], val(8),),
            ];

        // Build all correct pages:
        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        walker.set_inhibit_elision();
        walker.advance_and_replace(&page_set, TriePosition::new(), ops.clone());
        let Output::Root(_root, mut correct_pages) = walker.conclude() else {
            unreachable!();
        };

        // Build pages in the first two layers.
        let mut walker = PageWalker::<Blake3Hasher>::new(root, None);
        walker.advance_and_replace(&page_set, TriePosition::new(), ops.clone());
        let Output::Root(_root, updates) = walker.conclude() else {
            unreachable!();
        };
        assert_eq!(updates.len(), 2);
        updates.iter().find(|update| update.page_id == ROOT_PAGE_ID);
        updates
            .iter()
            .find(|update| update.page_id.length_dependent_encoding() == &[24]);
        page_set.apply(updates);

        let mut page_id = ROOT_PAGE_ID;
        page_id = page_id
            .child_page_id(ChildPageIndex::new(24).unwrap())
            .unwrap();
        let page = page_set.get(&page_id).unwrap().0;

        // Reconstruct pages which are expected to be elided.
        let position = trie_pos![0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0];
        let reconstructed_pages: Vec<_> = super::reconstruct_pages::<Blake3Hasher>(
            &page,
            page_id.clone(),
            position.clone(),
            &page_set,
            &ops,
        )
        .unwrap();

        // Make sure that elision bitfield was updated correctly.
        let reconstructed_page = reconstructed_pages
            .iter()
            .find(|(page_id, _, _, _, _)| page_id.length_dependent_encoding() == &[24, 24])
            .map(|(_, page, _, _, _)| page)
            .unwrap();

        let elided_children = reconstructed_page.elided_children();
        let expected_elided = [0, 2, 10, 26];
        for i in 0..64 {
            if expected_elided.contains(&i) {
                assert!(elided_children.is_elided(ChildPageIndex::new(i).unwrap()));
            } else {
                assert!(!elided_children.is_elided(ChildPageIndex::new(i).unwrap()));
            }
        }

        // Reconstruction is skipped once its first page is in the page set.
        let mut page_set_with_first = MockPageSet::default();
        let first_page_id = page_id
            .child_page_id(ChildPageIndex::new(24).unwrap())
            .unwrap();
        page_set_with_first
            .inner
            .insert(first_page_id, reconstructed_page.clone());
        assert!(super::reconstruct_pages::<Blake3Hasher>(
            &page,
            page_id,
            position,
            &page_set_with_first,
            &ops,
        )
        .is_none());

        // Every leaf is counted once, and each page's children count is the sum over its
        // child pages.
        let total_leaves: u64 = reconstructed_pages.iter().map(|p| p.3).sum();
        assert_eq!(total_leaves, ops.len() as u64);
        for (page_id, _, _, _, children_leaves) in &reconstructed_pages {
            let below: u64 = reconstructed_pages
                .iter()
                .filter(|child| &child.0.parent_page_id() == page_id)
                .map(|child| child.3 + child.4)
                .sum();
            assert_eq!(*children_leaves, below);
        }

        // Ensure reconstructed pages are what we expect.
        for (page_id, page, diff, page_leaves, _) in reconstructed_pages {
            let correct_page = correct_pages
                .iter()
                .position(|correct_page| correct_page.page_id == page_id)
                .map(|idx| correct_pages.remove(idx).page)
                .unwrap();

            let page = if page_id.length_dependent_encoding() == &[24, 24] {
                // The correct pages are build without elision,
                // so the elided children bitfield is not present.
                let mut no_bitfield_page = page.deep_copy();
                no_bitfield_page.set_elided_children(&ElidedChildren::new());
                no_bitfield_page.freeze()
            } else {
                page
            };

            // Unused slots of pool pages hold garbage, so only reachable nodes are compared.
            let correct_page = correct_page.freeze();
            let nodes = reachable_nodes(&page);
            assert_eq!(reachable_nodes(&correct_page), nodes);
            assert_eq!(correct_page.elided_children(), page.elided_children());
            let leaves = nodes
                .iter()
                .filter(|(_, n)| trie::is_leaf::<Blake3Hasher>(n));
            assert_eq!(page_leaves, leaves.count() as u64);
            assert_eq!(diff.count(), nodes.len());
            assert!(nodes.iter().all(|(index, _)| diff.changed(*index)));
        }
        // Only the root page and page [24] were not reconstructed.
        assert_eq!(correct_pages.len(), 2);
    }

    fn reachable_nodes(page: &Page) -> Vec<(usize, Node)> {
        let mut nodes = Vec::new();
        super::for_each_reachable::<Blake3Hasher>(
            |index| page.node(index),
            |index, node| nodes.push((index, *node)),
        );
        nodes
    }
}
