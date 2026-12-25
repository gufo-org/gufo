//! The resource ledger: which bytes the cache holds, in which category, and
//! whether more may be admitted. One short lock guards the totals and every
//! allocation's state; nothing is allocated, freed or waited for under it.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

pub const CATEGORIES: usize = 7;
pub const STEPS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Category {
    Free = 0,
    Assigned = 1,
    Materialized = 2,
    PrivateState = 3,
    PrivateTail = 4,
    Metadata = 5,
    Staging = 6,
}

impl Category {
    pub fn from_index(index: u8) -> Option<Self> {
        Some(match index {
            0 => Self::Free,
            1 => Self::Assigned,
            2 => Self::Materialized,
            3 => Self::PrivateState,
            4 => Self::PrivateTail,
            5 => Self::Metadata,
            6 => Self::Staging,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Step {
    Reserve = 0,
    Convert = 1,
    Pin = 2,
    Release = 3,
}

/// Why the ledger refused. `Exhausted` lets retention evict and retry;
/// `NoMemory` never does. The others are caller errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    Exhausted,
    NoMemory,
    LimitIncrease,
    ZeroResize,
    NotHostCharge,
    ResizePinned,
    NotPoolBacking,
    SpansLedgers,
    DuplicateBlock,
    NotPinnable,
}
type Result<T> = std::result::Result<T, Refusal>;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Limits {
    pub total_bytes: usize,
    pub ram_bytes: usize,
    pub staging_bytes: usize,
    pub persistence_pinned_bytes: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Snapshot {
    pub bytes: [usize; CATEGORIES],
    pub reserved_bytes: [usize; CATEGORIES],
    pub total_bytes: usize,
    pub ram_bytes: usize,
    pub persistence_pinned_bytes: usize,
    pub peak_bytes: [usize; CATEGORIES],
    pub peak_total_bytes: usize,
    pub peak_ram_bytes: usize,
    pub peak_persistence_pinned_bytes: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct LockCost {
    pub calls: u64,
    pub wait_ns: u64,
    pub hold_ns: u64,
    pub max_hold_ns: u64,
}

struct State {
    limits: Limits,
    totals: Snapshot,
    faults: [Option<usize>; STEPS],
    costs: [LockCost; STEPS],
}

impl State {
    /// The one-shot failure tests inject after a number of valid attempts.
    fn fault(&mut self, step: Step) -> Result<()> {
        let count = &mut self.faults[step as usize];
        match count {
            None => Ok(()),
            Some(0) => {
                *count = None;
                Err(Refusal::NoMemory)
            }
            Some(n) => {
                *n -= 1;
                Ok(())
            }
        }
    }

    /// Follows a change whose only growing category is `category`.
    fn peaks(&mut self, category: Category) {
        let t = &mut self.totals;
        let peak = &mut t.peak_bytes[category as usize];
        *peak = t.bytes[category as usize].max(*peak);
        t.peak_total_bytes = t.peak_total_bytes.max(t.total_bytes);
        t.peak_ram_bytes = t.peak_ram_bytes.max(t.ram_bytes);
    }

    /// Adds `bytes` when the budgets hold them. Compares by subtraction, so a
    /// budget of `usize::MAX` cannot overflow.
    fn admit(&mut self, category: Category, bytes: usize) -> Result<()> {
        let (t, limits) = (&self.totals, &self.limits);
        let staging = category == Category::Staging;
        let room = if staging {
            limits.staging_bytes - t.bytes[Category::Staging as usize]
        } else {
            limits.ram_bytes - t.ram_bytes
        };
        if bytes > limits.total_bytes - t.total_bytes || bytes > room {
            return Err(Refusal::Exhausted);
        }
        self.fault(Step::Reserve)?;
        self.totals.bytes[category as usize] += bytes;
        self.totals.total_bytes += bytes;
        if !staging {
            self.totals.ram_bytes += bytes;
        }
        Ok(())
    }

    fn release(&mut self, category: Category, bytes: usize) {
        self.totals.bytes[category as usize] -= bytes;
        self.totals.total_bytes -= bytes;
        if category != Category::Staging {
            self.totals.ram_bytes -= bytes;
        }
    }
}

pub struct Ledger {
    state: Mutex<State>,
    timing: bool,
}

/// The held lock. Times itself only for a ledger that measures its costs.
struct Locked<'l> {
    state: MutexGuard<'l, State>,
    timed: Option<(Step, u64, Instant)>,
}

impl Drop for Locked<'_> {
    fn drop(&mut self) {
        if let Some((step, wait_ns, acquired)) = self.timed {
            let hold_ns = nanoseconds(acquired);
            let cost = &mut self.state.costs[step as usize];
            cost.calls += 1;
            cost.wait_ns += wait_ns;
            cost.hold_ns += hold_ns;
            cost.max_hold_ns = cost.max_hold_ns.max(hold_ns);
        }
    }
}

fn nanoseconds(since: Instant) -> u64 {
    since.elapsed().as_nanos().try_into().unwrap_or(u64::MAX)
}

impl Ledger {
    pub fn new(limits: Limits, timing: bool) -> Self {
        let state = State {
            limits,
            totals: Snapshot::default(),
            faults: [None; STEPS],
            costs: [LockCost::default(); STEPS],
        };
        Self { state: Mutex::new(state), timing }
    }

    /// Every update leaves the totals valid, so a poisoned lock is usable.
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock(&self, step: Step) -> Locked<'_> {
        if !self.timing {
            return Locked { state: self.state(), timed: None };
        }
        let waiting = Instant::now();
        let state = self.state();
        let wait_ns = nanoseconds(waiting);
        Locked { state, timed: Some((step, wait_ns, Instant::now())) }
    }

    pub fn constrain(&self, limits: Limits) -> Result<()> {
        let mut locked = self.lock(Step::Reserve);
        let old = locked.state.limits;
        let t = &locked.state.totals;
        if limits.total_bytes > old.total_bytes
            || limits.ram_bytes > old.ram_bytes
            || limits.staging_bytes > old.staging_bytes
            || limits.persistence_pinned_bytes > old.persistence_pinned_bytes
        {
            return Err(Refusal::LimitIncrease);
        }
        if limits.total_bytes < t.total_bytes
            || limits.ram_bytes < t.ram_bytes
            || limits.staging_bytes < t.bytes[Category::Staging as usize]
            || limits.persistence_pinned_bytes < t.persistence_pinned_bytes
        {
            return Err(Refusal::Exhausted);
        }
        locked.state.limits = limits;
        Ok(())
    }

    pub fn limits(&self) -> Limits {
        self.state().limits
    }

    pub fn snapshot(&self) -> Snapshot {
        self.state().totals
    }

    /// Ends a reporting window: returns the totals with their peaks and starts
    /// the next window's peaks at the current values.
    pub fn snapshot_and_reset_peaks(&self) -> Snapshot {
        let mut state = self.state();
        let previous = state.totals;
        let t = &mut state.totals;
        t.peak_bytes = t.bytes;
        t.peak_total_bytes = t.total_bytes;
        t.peak_ram_bytes = t.ram_bytes;
        t.peak_persistence_pinned_bytes = t.persistence_pinned_bytes;
        previous
    }

    pub fn lock_costs(&self) -> [LockCost; STEPS] {
        self.state().costs
    }

    pub fn fail_after(&self, step: Step, count: usize) {
        self.state().faults[step as usize] = Some(count);
    }

    pub fn clear_faults(&self) {
        self.state().faults = [None; STEPS];
    }

    /// Admits metadata that its owner accounts for itself and gives back with
    /// `release_metadata`: a reservation and its conversion in one step.
    pub fn charge_metadata(&self, bytes: usize) -> Result<()> {
        let mut locked = self.lock(Step::Reserve);
        let state = &mut *locked.state;
        state.admit(Category::Metadata, bytes)?;
        if let Err(refusal) = state.fault(Step::Convert) {
            state.release(Category::Metadata, bytes);
            return Err(refusal);
        }
        state.peaks(Category::Metadata);
        Ok(())
    }

    /// Admits `bytes` more for metadata already charged, like `resize`.
    pub fn grow_metadata(&self, bytes: usize) -> Result<()> {
        let mut locked = self.lock(Step::Reserve);
        locked.state.admit(Category::Metadata, bytes)?;
        locked.state.peaks(Category::Metadata);
        Ok(())
    }

    pub fn release_metadata(&self, bytes: usize) {
        if bytes != 0 {
            self.lock(Step::Release).state.release(Category::Metadata, bytes);
        }
    }
}

/// One physical allocation. The ledger's lock guards the atomics, which only
/// make sharing the state between handles safe; their own order is irrelevant.
pub struct Block {
    ledger: Arc<Ledger>,
    /// Pool backing that payload owners are assigned to and return.
    backing: bool,
    category: AtomicU8,
    bytes: AtomicUsize,
    reserved: AtomicBool,
    pins: AtomicU32,
}

impl Block {
    fn category(&self) -> Category {
        Category::from_index(self.category.load(Relaxed)).unwrap_or(Category::Free)
    }
    fn set_category(&self, category: Category) {
        self.category.store(category as u8, Relaxed);
    }
    fn bytes(&self) -> usize {
        self.bytes.load(Relaxed)
    }
    fn reserved(&self) -> bool {
        self.reserved.load(Relaxed)
    }
    fn pins(&self) -> u32 {
        self.pins.load(Relaxed)
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        let (category, bytes, reserved) = (self.category(), self.bytes(), self.reserved());
        let mut locked = self.ledger.lock(Step::Release);
        debug_assert_eq!(self.pins(), 0);
        if reserved {
            locked.state.totals.reserved_bytes[category as usize] -= bytes;
        }
        locked.state.release(category, bytes);
    }
}

/// The accounting of one owner: an allocation of its own, or pool blocks
/// assigned to it, which return to free when the last handle goes.
pub enum Charge {
    Own(Block),
    Assigned(Arc<Charge>, Vec<Arc<Charge>>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Info {
    pub category: Category,
    pub bytes: usize,
    pub reserved: bool,
    pub pool_backing: bool,
    pub assigned_backing: bool,
    pub persistence_pinned: bool,
}

impl Charge {
    /// The first block, which every charge has, and the others.
    fn blocks(&self) -> impl Iterator<Item = &Block> {
        let (first, rest) = match self {
            Self::Own(block) => (Some(block), &[][..]),
            Self::Assigned(first, rest) => (first.pool_block(), &rest[..]),
        };
        first.into_iter().chain(rest.iter().filter_map(|charge| charge.pool_block()))
    }

    fn pool_block(&self) -> Option<&Block> {
        match self {
            Self::Own(block) if block.backing => Some(block),
            _ => None,
        }
    }

    fn assigned(&self) -> bool {
        matches!(self, Self::Assigned(..))
    }

    fn ledger(&self) -> Option<&Arc<Ledger>> {
        self.blocks().next().map(|block| &block.ledger)
    }

    pub fn reserve(ledger: Arc<Ledger>, category: Category, bytes: usize) -> Result<Arc<Self>> {
        let mut locked = ledger.lock(Step::Reserve);
        locked.state.admit(category, bytes)?;
        locked.state.totals.reserved_bytes[category as usize] += bytes;
        locked.state.peaks(category);
        drop(locked);
        Ok(Arc::new(Self::Own(Block {
            ledger,
            backing: category == Category::Free,
            category: AtomicU8::new(category as u8),
            bytes: AtomicUsize::new(bytes),
            reserved: AtomicBool::new(true),
            pins: AtomicU32::new(0),
        })))
    }

    /// Ends the reservation; spill then becomes materialized backing.
    pub fn convert(&self) -> Result<()> {
        let Some(ledger) = self.ledger() else { return Ok(()) };
        let mut locked = ledger.lock(Step::Convert);
        let state = &mut *locked.state;
        state.fault(Step::Convert)?;
        for block in self.blocks() {
            let (category, bytes) = (block.category(), block.bytes());
            debug_assert!(block.reserved());
            state.totals.reserved_bytes[category as usize] -= bytes;
            block.reserved.store(false, Relaxed);
            if category == Category::Assigned {
                state.totals.bytes[category as usize] -= bytes;
                state.totals.bytes[Category::Materialized as usize] += bytes;
                block.set_category(Category::Materialized);
            }
        }
        state.peaks(Category::Materialized);
        Ok(())
    }

    pub fn info(&self) -> Option<Info> {
        let first = self.blocks().next()?;
        let _state = first.ledger.state();
        let mut info = Info {
            category: first.category(),
            bytes: 0,
            reserved: first.reserved(),
            pool_backing: first.backing,
            assigned_backing: self.assigned(),
            persistence_pinned: false,
        };
        for block in self.blocks() {
            debug_assert_eq!((block.category(), block.reserved()), (info.category, info.reserved));
            info.bytes += block.bytes();
            info.persistence_pinned |= block.pins() != 0;
        }
        Some(info)
    }

    pub fn resize(&self, bytes: usize) -> Result<()> {
        let Self::Own(block) = self else { return Err(Refusal::NotHostCharge) };
        if block.backing {
            return Err(Refusal::NotHostCharge);
        }
        if bytes == 0 {
            return Err(Refusal::ZeroResize);
        }
        // Growth and shrinking time as admission and release; only the
        // caller changes the size, so reading it first is safe.
        let grow = bytes > block.bytes();
        let mut locked = block.ledger.lock(if grow { Step::Reserve } else { Step::Release });
        let state = &mut *locked.state;
        // Pins count the bytes they pinned; only a converted charge resizes.
        if block.reserved() || block.pins() != 0 {
            return Err(Refusal::ResizePinned);
        }
        let (category, old) = (block.category(), block.bytes());
        if grow {
            state.admit(category, bytes - old)?;
            state.peaks(category);
        } else {
            state.release(category, old - bytes);
        }
        block.bytes.store(bytes, Relaxed);
        Ok(())
    }

    /// Assigns free pool blocks to one payload owner, all or none.
    pub fn assign(first: Arc<Self>, rest: Vec<Arc<Self>>, category: Category) -> Result<Arc<Self>> {
        let blocks = || std::iter::once(&first).chain(&rest);
        if blocks().any(|charge| charge.pool_block().is_none()) {
            return Err(Refusal::NotPoolBacking);
        }
        let Some(ledger) = first.ledger() else { return Err(Refusal::NotPoolBacking) };
        if rest.iter().any(|c| c.ledger().is_none_or(|other| !Arc::ptr_eq(other, ledger))) {
            return Err(Refusal::SpansLedgers);
        }
        // Sorted, not pairwise: a 15.7 GB private state is 240k blocks (#1317).
        if !rest.is_empty() {
            let mut seen: Vec<_> = blocks().map(Arc::as_ptr).collect();
            seen.sort_unstable();
            if seen.windows(2).any(|pair| std::ptr::eq(pair[0], pair[1])) {
                return Err(Refusal::DuplicateBlock);
            }
        }
        let blocks = || blocks().filter_map(|charge| charge.pool_block());
        let mut locked = ledger.lock(Step::Reserve);
        let state = &mut *locked.state;
        if blocks().any(|block| block.category() != Category::Free) {
            return Err(Refusal::Exhausted);
        }
        state.fault(Step::Reserve)?;
        for block in blocks() {
            let bytes = block.bytes();
            state.totals.bytes[Category::Free as usize] -= bytes;
            state.totals.bytes[category as usize] += bytes;
            state.totals.reserved_bytes[category as usize] += bytes;
            block.set_category(category);
            block.reserved.store(true, Relaxed);
        }
        state.peaks(category);
        drop(locked);
        Ok(Arc::new(Self::Assigned(first, rest)))
    }

    /// Continues a search for `count` adjacent free pool blocks over the next
    /// `blocks`, all of the ledger of `first`. `run` carries the free blocks seen
    /// just before them. Returns how many blocks completed the run.
    pub fn find_free<'c>(
        first: &Self,
        blocks: impl Iterator<Item = Option<&'c Self>>,
        count: usize,
        run: &mut usize,
    ) -> Result<Option<usize>> {
        let ledger = &first.pool_block().ok_or(Refusal::NotPoolBacking)?.ledger;
        let _state = ledger.state();
        for (visited, charge) in blocks.enumerate() {
            let block = charge.and_then(Self::pool_block).ok_or(Refusal::NotPoolBacking)?;
            if !Arc::ptr_eq(&block.ledger, ledger) {
                return Err(Refusal::SpansLedgers);
            }
            *run = if block.category() == Category::Free { *run + 1 } else { 0 };
            if *run == count {
                return Ok(Some(visited + 1));
            }
        }
        Ok(None)
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        if !self.assigned() {
            return;
        }
        let Some(ledger) = self.ledger() else { return };
        let mut locked = ledger.lock(Step::Release);
        let state = &mut *locked.state;
        for block in self.blocks() {
            let (category, bytes) = (block.category(), block.bytes());
            debug_assert!(block.pins() == 0 && category != Category::Free);
            state.totals.bytes[category as usize] -= bytes;
            if block.reserved() {
                state.totals.reserved_bytes[category as usize] -= bytes;
            }
            state.totals.bytes[Category::Free as usize] += bytes;
            block.set_category(Category::Free);
            block.reserved.store(false, Relaxed);
        }
        state.peaks(Category::Free);
        // The blocks themselves go after the lock.
    }
}

/// Keeps a charge's payload counted as pinned by a disk job.
pub struct Pin(Arc<Charge>);

impl Pin {
    pub fn new(charge: Arc<Charge>) -> Result<Self> {
        let Some(ledger) = charge.ledger() else { return Err(Refusal::NotPinnable) };
        let mut locked = ledger.lock(Step::Pin);
        let state = &mut *locked.state;
        let assigned = charge.assigned();
        // Checks and admits every block before changing any pin counter.
        let mut newly_pinned = 0;
        for block in charge.blocks() {
            use Category::{Assigned, Materialized, PrivateState, PrivateTail};
            let category = block.category();
            let payload = matches!(category, Assigned | Materialized | PrivateState | PrivateTail);
            // Spill and borrowed tails may be pinned before their rows exist.
            let borrowed = assigned && matches!(category, Assigned | PrivateTail);
            if !payload || (block.reserved() && !borrowed) || (block.backing && !assigned) {
                return Err(Refusal::NotPinnable);
            }
            if block.pins() == 0 {
                newly_pinned += block.bytes();
            }
        }
        state.fault(Step::Pin)?;
        let pinned = &mut state.totals.persistence_pinned_bytes;
        if newly_pinned > state.limits.persistence_pinned_bytes - *pinned {
            return Err(Refusal::NoMemory);
        }
        *pinned += newly_pinned;
        for block in charge.blocks() {
            block.pins.store(block.pins() + 1, Relaxed);
        }
        let peak = &mut state.totals.peak_persistence_pinned_bytes;
        *peak = state.totals.persistence_pinned_bytes.max(*peak);
        drop(locked);
        Ok(Self(charge))
    }
}

impl Drop for Pin {
    fn drop(&mut self) {
        let Some(ledger) = self.0.ledger() else { return };
        let mut locked = ledger.lock(Step::Release);
        for block in self.0.blocks() {
            debug_assert_ne!(block.pins(), 0);
            block.pins.store(block.pins() - 1, Relaxed);
            if block.pins() == 0 {
                locked.state.totals.persistence_pinned_bytes -= block.bytes();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ledger(total: usize, ram: usize) -> Arc<Ledger> {
        let limits = Limits {
            total_bytes: total,
            ram_bytes: ram,
            staging_bytes: 10,
            persistence_pinned_bytes: 100,
        };
        Arc::new(Ledger::new(limits, false))
    }

    #[test]
    fn refused_admission_changes_nothing() {
        let l = ledger(100, 50);
        let held = Charge::reserve(Arc::clone(&l), Category::Metadata, 40).unwrap();
        let before = l.snapshot();
        assert_eq!(
            Charge::reserve(Arc::clone(&l), Category::Metadata, 11).err(),
            Some(Refusal::Exhausted)
        );
        assert_eq!(
            Charge::reserve(Arc::clone(&l), Category::Staging, 11).err(),
            Some(Refusal::Exhausted)
        );
        assert_eq!(l.charge_metadata(usize::MAX), Err(Refusal::Exhausted));
        l.fail_after(Step::Convert, 0);
        assert_eq!(l.charge_metadata(5), Err(Refusal::NoMemory));
        assert_eq!(l.snapshot(), before);
        drop(held);
        assert_eq!(l.snapshot().total_bytes, 0);
    }

    #[test]
    fn assigned_blocks_return_to_free_after_the_last_pin() {
        let l = ledger(100, 100);
        let blocks: Vec<_> = (0..4)
            .map(|_| {
                let block = Charge::reserve(Arc::clone(&l), Category::Free, 10).unwrap();
                block.convert().unwrap();
                block
            })
            .collect();
        let share = |i: usize| Arc::clone(&blocks[i]);
        let owner = Charge::assign(share(1), vec![share(2)], Category::Assigned).unwrap();
        assert_eq!(
            Charge::assign(share(0), vec![share(1)], Category::Assigned).err(),
            Some(Refusal::Exhausted)
        );
        let mut run = 0;
        let search = |count, run: &mut usize| {
            Charge::find_free(&blocks[0], blocks.iter().map(|b| Some(&**b)), count, run)
        };
        assert_eq!(search(2, &mut run), Ok(None));
        assert_eq!(run, 1);
        owner.convert().unwrap();
        let pin = Pin::new(Arc::clone(&owner)).unwrap();
        assert_eq!(l.snapshot().persistence_pinned_bytes, 20);
        drop(owner);
        assert_eq!(l.snapshot().bytes[Category::Materialized as usize], 20);
        drop(pin);
        let t = l.snapshot();
        assert_eq!((t.bytes[Category::Free as usize], t.persistence_pinned_bytes), (40, 0));
        assert_eq!(
            Charge::assign(share(0), vec![share(0)], Category::PrivateState).err(),
            Some(Refusal::DuplicateBlock)
        );
        drop(blocks);
        assert_eq!(l.snapshot().total_bytes, 0);
    }
}
