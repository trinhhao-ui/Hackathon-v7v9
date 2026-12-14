//! P-core aware thread budgeting for V12 hybrid V11 + SOTA (`sparrow`) racing portfolio.
//!
//! Guarantees `v11_threads + sota_threads == total_threads` with `sota_threads <= 6`
//! (fits cleanly inside 6 P-cores on i7-13650HX / i5-12450HX without oversubscription).

/// Hard upper bound on piece count for invoking `sparrow`/`jagua-rs` (prevents OOM on micro-piece tests).
pub const SOTA_MAX_TOTAL_PIECES: usize = 2000;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ThreadBudget {
    pub total_threads: usize,
    pub v11_threads: usize,
    pub sota_threads: usize,
}

impl ThreadBudget {
    /// Computes an isolated thread split between V11 Stage 2 and SOTA (`sparrow`) workers.
    /// When `enable_sota == false` or `total_pieces > SOTA_MAX_TOTAL_PIECES` or `total_threads <= 1`,
    /// gives 100% of threads to V11 (`sota_threads = 0`).
    pub fn split(total_threads: usize, total_pieces: usize, enable_sota: bool) -> Self {
        let total = total_threads.max(1);
        if !enable_sota || total_pieces > SOTA_MAX_TOTAL_PIECES || total <= 1 {
            return Self {
                total_threads: total,
                v11_threads: total,
                sota_threads: 0,
            };
        }
        let sota = if total <= 3 {
            1
        } else if total <= 8 {
            (total / 2).clamp(2, 4)
        } else if total <= 13 {
            if total_pieces <= 260 {
                // FullSheet (`low75`) scales strongly up to 6 P-core workers
                6.min(total - 4)
            } else {
                // Preserve all 8 V11 Stage 2 WorkerKinds while keeping SOTA on 4 dedicated P-cores
                (total - 8).clamp(2, 4)
            }
        } else {
            (total / 3).clamp(4, 6)
        };
        let v11 = total.saturating_sub(sota).max(1);
        Self {
            total_threads: total,
            v11_threads: v11,
            sota_threads: sota,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_invariants_across_core_counts() {
        for cores in [1, 2, 4, 8, 12, 16, 20] {
            let b = ThreadBudget::split(cores, 180, true);
            assert!(b.sota_threads <= 6);
            if cores == 1 {
                assert_eq!(b.sota_threads, 0);
                assert_eq!(b.v11_threads, 1);
            } else {
                assert_eq!(b.v11_threads + b.sota_threads, cores);
                assert!(b.v11_threads >= 1);
                assert!(b.sota_threads >= 1);
            }
        }
        // Micro-piece OOM guard
        let huge = ThreadBudget::split(16, 2500, true);
        assert_eq!(huge.sota_threads, 0);
        assert_eq!(huge.v11_threads, 16);
    }
}
