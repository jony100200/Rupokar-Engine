//! Checked accounting for engine-owned device allocations, excluding driver overhead.
use crate::checkpoint::Error;

#[derive(Clone, Copy, Debug)]
pub(crate) struct DeviceBudget {
    pub(crate) limit: usize,
    pub(crate) live: usize,
    pub(crate) peak: usize,
}
impl DeviceBudget {
    pub(crate) const fn new(limit: usize) -> Self {
        Self { limit, live: 0, peak: 0 }
    }
    pub(crate) fn admit(&self, old: usize, new: usize) -> Result<(), Error> {
        let next = self.live.checked_sub(old).and_then(|v| v.checked_add(new)).ok_or(Error::Budget)?;
        if next > self.limit {
            return Err(Error::Budget);
        }
        Ok(())
    }
    pub(crate) fn allocated(&mut self, bytes: usize) {
        self.live += bytes;
        self.peak = self.peak.max(self.live);
    }
    pub(crate) fn released(&mut self, bytes: usize) {
        self.live -= bytes;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replacement_and_failed_admission() {
        let mut b = DeviceBudget::new(4096);
        b.admit(0, 1024).unwrap();
        b.allocated(1024);
        b.admit(0, 2048).unwrap();
        b.allocated(2048);
        assert!(b.admit(0, 1025).is_err());
        assert!(b.admit(1024, 2049).is_err());
        assert_eq!((b.live, b.peak), (3072, 3072));
        b.admit(1024, 2048).unwrap();
        b.released(1024);
        b.allocated(2048);
        assert_eq!((b.live, b.peak), (4096, 4096));
        b.released(2048);
        b.released(2048);
        assert_eq!((b.live, b.peak), (0, 4096));
        assert!(b.admit(1, 0).is_err());
    }
    #[test]
    fn overflow_and_small_exhaustive() {
        for limit in 0..32 {
            for live in 0..=limit {
                for old in 0..=live {
                    for new in 0..40 {
                        let b = DeviceBudget { limit, live, peak: live };
                        assert_eq!(b.admit(old, new).is_ok(), live - old + new <= limit);
                    }
                }
            }
        }
        let b = DeviceBudget { limit: usize::MAX, live: usize::MAX, peak: usize::MAX };
        assert!(b.admit(0, 1).is_err());
    }
}
