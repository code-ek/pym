//! NUMA topology, node-bound memory and thread pinning.
//!
//! On Linux this uses mbind and sched_setaffinity through libc. On other systems (this Mac) the same API
//! works but placement and pinning are no-ops, `Placement` says so, and topology can be mocked so that all
//! the logic (several parts, several teams) is exercised in tests.

use std::ops::Range;

#[derive(Clone, Debug)]
pub struct NodeInfo {
    pub id: usize,
    pub cpus: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct Topology {
    pub nodes: Vec<NodeInfo>,
    pub mocked: bool,
}

/// Parse a Linux cpulist such as "0-8,36-44".
pub fn parse_cpulist(s: &str) -> Vec<usize> {
    let mut v = vec![];
    for part in s.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
                v.extend(a..=b);
            }
        } else if let Ok(a) = part.parse::<usize>() {
            v.push(a);
        }
    }
    v
}

impl Topology {
    /// `nodes` fake NUMA nodes with `cpus_per_node` consecutive cpu ids each.
    pub fn mock(nodes: usize, cpus_per_node: usize) -> Topology {
        Topology { nodes: (0..nodes).map(|n| NodeInfo { id: n, cpus: (n * cpus_per_node..(n + 1) * cpus_per_node).collect() }).collect(), mocked: true }
    }

    /// Real topology on Linux (reads /sys/devices/system/node), a single node with all cpus elsewhere.
    pub fn detect() -> Topology {
        #[cfg(target_os = "linux")]
        {
            let mut nodes = vec![];
            if let Ok(rd) = std::fs::read_dir("/sys/devices/system/node") {
                for e in rd.flatten() {
                    let name = e.file_name().to_string_lossy().to_string();
                    if let Some(id) = name.strip_prefix("node").and_then(|n| n.parse::<usize>().ok()) {
                        if let Ok(txt) = std::fs::read_to_string(e.path().join("cpulist")) {
                            let cpus = parse_cpulist(&txt);
                            if !cpus.is_empty() {
                                nodes.push(NodeInfo { id, cpus });
                            }
                        }
                    }
                }
            }
            if !nodes.is_empty() {
                nodes.sort_by_key(|n| n.id);
                return Topology { nodes, mocked: false };
            }
        }
        let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        Topology { nodes: vec![NodeInfo { id: 0, cpus: (0..n).collect() }], mocked: true }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// pages bound to the requested node with mbind
    Bound,
    /// no node requested
    NotRequested,
    /// mbind failed (errno), memory is still usable but not placed
    BindFailed(i32),
    /// this platform has no NUMA calls (mock)
    Unsupported,
}

/// Zeroed, page aligned, optionally node-bound memory.
pub struct NumaBuf {
    ptr: *mut u8,
    len: usize,
    pub node: Option<usize>,
    pub placement: Placement,
}

unsafe impl Send for NumaBuf {}
unsafe impl Sync for NumaBuf {}

impl NumaBuf {
    pub fn alloc(len: usize, node: Option<usize>) -> NumaBuf {
        Self::alloc_inner(len, node, true)
    }

    /// Allocate a node-bound buffer without single-threaded zero-touching on Linux.
    /// Demand-zeroed by the kernel on first touch, allowing parallel node-pinned writers to fault hugepages concurrently.
    pub fn alloc_unfaulted(len: usize, node: Option<usize>) -> NumaBuf {
        Self::alloc_inner(len, node, false)
    }

    fn alloc_inner(len: usize, node: Option<usize>, prefault: bool) -> NumaBuf {
        let len = len.max(64);
        #[cfg(target_os = "linux")]
        unsafe {
            let ptr = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
            assert!(ptr != libc::MAP_FAILED, "mmap of {len} bytes failed");
            let mut placement = Placement::NotRequested;
            if let Some(n) = node {
                const MPOL_BIND: libc::c_long = 2;
                const MPOL_MF_MOVE: libc::c_long = 2;
                let mut mask = [0u64; 16]; // 1024 nodes
                if n < 1024 {
                    mask[n / 64] |= 1u64 << (n % 64);
                }
                let r = libc::syscall(libc::SYS_mbind, ptr, len, MPOL_BIND, mask.as_ptr(), 1025 as libc::c_long, MPOL_MF_MOVE);
                placement = if r == 0 { Placement::Bound } else { Placement::BindFailed(*libc::__errno_location()) };
            }
            libc::madvise(ptr, len, libc::MADV_HUGEPAGE);
            if prefault {
                // first touch after the policy is set, so the pages land on the node
                std::ptr::write_bytes(ptr as *mut u8, 0, len);
            }
            NumaBuf { ptr: ptr as *mut u8, len, node, placement }
        }
        #[cfg(not(target_os = "linux"))]
        unsafe {
            let _ = prefault;
            let layout = std::alloc::Layout::from_size_align(len, 4096).unwrap();
            let ptr = std::alloc::alloc_zeroed(layout);
            assert!(!ptr.is_null());
            NumaBuf { ptr, len, node, placement: if node.is_some() { Placement::Unsupported } else { Placement::NotRequested } }
        }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Raw base pointer for scratch that several threads fill in disjoint ranges.
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    /// Shared mutable f32 view for lane scratch. Caller guarantees that concurrent users touch disjoint ranges.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn f32_slice_mut(&self, r: Range<usize>) -> &mut [f32] {
        assert!(r.end * 4 <= self.len);
        std::slice::from_raw_parts_mut((self.ptr as *mut f32).add(r.start), r.end - r.start)
    }
    pub fn f32_slice(&self, r: Range<usize>) -> &[f32] {
        assert!(r.end * 4 <= self.len);
        unsafe { std::slice::from_raw_parts((self.ptr as *const f32).add(r.start), r.end - r.start) }
    }
}

impl Drop for NumaBuf {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
        #[cfg(not(target_os = "linux"))]
        unsafe {
            std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.len, 4096).unwrap());
        }
    }
}

/// Pin the calling thread to one cpu. Returns false when not possible (always false off Linux).
pub fn pin_current_thread(cpu: usize) -> bool {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpu;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpulist() {
        assert_eq!(parse_cpulist("0-3,8,10-11\n"), vec![0, 1, 2, 3, 8, 10, 11]);
        assert_eq!(parse_cpulist(""), Vec::<usize>::new());
    }

    #[test]
    fn mock_topology() {
        let t = Topology::mock(4, 9);
        assert_eq!(t.nodes.len(), 4);
        assert_eq!(t.nodes[3].cpus[0], 27);
        let d = Topology::detect();
        assert!(!d.nodes.is_empty());
    }

    #[test]
    fn buffers_are_zeroed_and_writable() {
        let mut b = NumaBuf::alloc(10_000, Some(0));
        assert!(b.as_slice().iter().all(|&x| x == 0));
        b.as_mut_slice()[9_999] = 7;
        assert_eq!(b.as_slice()[9_999], 7);
        #[cfg(not(target_os = "linux"))]
        assert_eq!(b.placement, Placement::Unsupported);
        let f = NumaBuf::alloc(4096, None);
        unsafe { f.f32_slice_mut(0..8)[3] = 1.5 };
        assert_eq!(f.f32_slice(0..8)[3], 1.5);
    }
}
