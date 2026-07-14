//! Hierarchical counter-based RNG — the SplitMix64-tree (P0 D2, §4.5).
//!
//! A stream is `(key, counter)`. The `key` identifies the substream and is
//! derived from the parent's key and a fork label (or frame index); the
//! `counter` advances once per draw. Because a fork depends only on the parent
//! *key* (never on how many draws the parent has taken), named substreams are
//! **order-independent**: `root(seed).fork("sensor.fpn").fork_frame(i)` yields
//! the same sequence no matter what else drew from the tree first. That is what
//! makes bit-exact replay hold per path.
//!
//! Determinism is frozen by the golden table in this file's tests (the v2
//! analogue of the `.NET`/FNV golden table, which is excluded from the public
//! tree (the minimal core §5) and deleted from the branch in mira-p0 WS7). Changing any constant here
//! changes the goldens and is a breaking change to every dataset's reproducibility.

use super::splitmix64;

/// A named, seekable RNG substream: a `(key, counter)` pair.
///
/// Cloning a `Stream` clones its position; forking a `Stream` produces an
/// independent child keyed off this stream's `key` alone.
#[derive(Clone, Debug)]
pub struct Streams {
    key: u64,
    counter: u64,
}

/// Salt mixed into the root key so that `root(seed)` is not literally `seed`
/// and so numeric frame-forks cannot collide with the seed space.
const ROOT_SALT: u64 = 0x6D69_7261_5F76_3200; // "mira_v2\0" — a fixed domain tag.
/// Salt distinguishing a numeric [`Streams::fork_frame`] from a label fork, so
/// `fork_frame(0)` and `fork("\0…")` cannot alias.
const FRAME_SALT: u64 = 0xF00D_D06E_0000_0000;

impl Streams {
    /// The root stream for a run seed. All substreams descend from here.
    pub fn root(seed: u64) -> Self {
        Streams {
            key: splitmix64(seed ^ ROOT_SALT),
            counter: 0,
        }
    }

    /// Fork a child substream by a textual label (e.g. `"sensor.fpn"`,
    /// `"assets.procgen"`). Independent of this stream's draw position.
    ///
    /// The label is folded byte-by-byte through the mixer and finalized with its
    /// length, so labels of different content or length give distinct keys.
    pub fn fork(&self, label: &str) -> Self {
        let mut k = self.key;
        for &b in label.as_bytes() {
            k = splitmix64(k ^ b as u64);
        }
        k = splitmix64(k ^ label.len() as u64);
        Streams { key: k, counter: 0 }
    }

    /// Fork a child substream by a frame/tick index — the per-frame convenience
    /// used as `…​.fork("stage").fork_frame(i)`. Distinct from any label fork.
    pub fn fork_frame(&self, frame: u64) -> Self {
        let k = splitmix64(self.key.wrapping_add(FRAME_SALT).wrapping_add(frame));
        Streams {
            key: splitmix64(k),
            counter: 0,
        }
    }

    /// The substream's key — its stable identity, independent of draw position.
    pub fn key(&self) -> u64 {
        self.key
    }

    /// The current draw counter (number of `u64`-equivalent draws taken).
    pub fn position(&self) -> u64 {
        self.counter
    }

    /// Rewind/seek this stream's counter — cheap, exact, no re-hashing.
    pub fn seek(&mut self, counter: u64) {
        self.counter = counter;
    }

    /// Draw the next 64 raw bits and advance the counter.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        // Counter-based: mix the counter, combine with the key, finalize. Two
        // finalizer rounds so low-entropy keys/counters still avalanche.
        let c = self.counter;
        self.counter = self.counter.wrapping_add(1);
        splitmix64(self.key ^ splitmix64(c))
    }

    /// Draw the next 32 raw bits (the high half of a `u64` draw).
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// A `f64` in `[0, 1)` using the top 53 bits (full mantissa precision).
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// A `f32` in `[0, 1)` using the top 24 bits.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / (1u32 << 24) as f32)
    }

    /// A uniform integer in `[0, n)` (unbiased via Lemire's rejection method).
    /// Returns `0` when `n == 0`.
    pub fn next_below(&mut self, n: u64) -> u64 {
        if n == 0 {
            return 0;
        }
        // Lemire: multiply-high with rejection of the low remainder zone.
        loop {
            let x = self.next_u64();
            let m = (x as u128) * (n as u128);
            let low = m as u64;
            if low >= n {
                return (m >> 64) as u64;
            }
            // low < n: reject only within the biased threshold window.
            let threshold = n.wrapping_neg() % n; // 2^64 mod n
            if low >= threshold {
                return (m >> 64) as u64;
            }
        }
    }

    /// A uniform `f32` in `[lo, hi)`.
    pub fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.next_f32() * (hi - lo)
    }

    /// A standard-normal `f32` (mean 0, variance 1) via the polar Box–Muller
    /// transform. Consumes a variable number of draws — used by the sensor noise
    /// substreams (CM4 / mira-p0 WS5). Each call is stateless across invocations
    /// (no cached second variate) so a `seek` stays exact.
    pub fn next_gaussian(&mut self) -> f32 {
        loop {
            let u = 2.0 * self.next_f32() - 1.0;
            let v = 2.0 * self.next_f32() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let f = (-2.0 * s.ln() / s).sqrt();
                return u * f;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- Golden table (frozen determinism contract, P0 §4.5) --------------
    // These values pin the SplitMix64-tree algorithm. They were captured from
    // this implementation and are IMMUTABLE: a diff here means the RNG changed
    // and every dataset seeded by mira would become irreproducible.

    #[test]
    fn root_key_golden() {
        assert_eq!(Streams::root(0).key(), 0xc989_7896_6147_31f0);
        assert_eq!(Streams::root(42).key(), 0xe0e5_233a_766b_6cf2);
        assert_eq!(Streams::root(0xDEAD_BEEF).key(), 0x896c_d7de_9667_4ed0);
    }

    #[test]
    fn fork_label_golden() {
        let r = Streams::root(42);
        assert_eq!(r.fork("sensor.fpn").key(), 0xc893_699c_c186_82d3);
        assert_eq!(r.fork("assets.procgen").key(), 0x721f_411d_5d2c_6aae);
        // Distinct labels → distinct keys.
        assert_ne!(r.fork("a").key(), r.fork("b").key());
    }

    #[test]
    fn fork_frame_golden() {
        let s = Streams::root(42).fork("sensor.fpn");
        assert_eq!(s.fork_frame(0).key(), 0xe5fe_f159_f423_19b4);
        assert_eq!(s.fork_frame(1).key(), 0x72df_026c_a0de_e90f);
        assert_ne!(s.fork_frame(0).key(), s.fork_frame(1).key());
    }

    #[test]
    fn draw_sequence_golden() {
        let mut s = Streams::root(42).fork("sensor.fpn").fork_frame(0);
        let seq = [s.next_u64(), s.next_u64(), s.next_u64()];
        assert_eq!(
            seq,
            [
                0xbd58_4e94_91ff_9e05,
                0x0c19_7677_b836_a235,
                0xfeb9_a0cf_601c_6684
            ]
        );
    }

    // ---- Behavioural invariants -------------------------------------------

    #[test]
    fn fork_is_order_independent() {
        // Named substreams must not depend on the parent's draw position.
        let mut a = Streams::root(7);
        let child_before = a.fork("noise");
        for _ in 0..1000 {
            a.next_u64();
        }
        let child_after = a.fork("noise");
        assert_eq!(child_before.key(), child_after.key());
    }

    #[test]
    fn seek_reproduces_sequence() {
        let mut s = Streams::root(1).fork("x");
        let first: Vec<u64> = (0..8).map(|_| s.next_u64()).collect();
        s.seek(0);
        let again: Vec<u64> = (0..8).map(|_| s.next_u64()).collect();
        assert_eq!(first, again);
    }

    #[test]
    fn floats_in_unit_interval() {
        let mut s = Streams::root(99).fork("f");
        for _ in 0..10_000 {
            let x = s.next_f64();
            assert!((0.0..1.0).contains(&x));
            let y = s.next_f32();
            assert!((0.0..1.0).contains(&y));
        }
    }

    #[test]
    fn next_below_is_bounded_and_covers() {
        let mut s = Streams::root(3).fork("dice");
        let mut seen = [false; 6];
        for _ in 0..10_000 {
            let r = s.next_below(6);
            assert!(r < 6);
            seen[r as usize] = true;
        }
        assert!(seen.iter().all(|&b| b), "all faces of a d6 should appear");
        assert_eq!(s.next_below(0), 0);
        assert_eq!(s.next_below(1), 0);
    }

    #[test]
    fn gaussian_is_roughly_standard_normal() {
        let mut s = Streams::root(5).fork("gauss");
        let n = 100_000;
        let (mut sum, mut sumsq) = (0.0f64, 0.0f64);
        for _ in 0..n {
            let g = s.next_gaussian() as f64;
            sum += g;
            sumsq += g * g;
        }
        let mean = sum / n as f64;
        let var = sumsq / n as f64 - mean * mean;
        assert!(mean.abs() < 0.02, "mean {mean} not ~0");
        assert!((var - 1.0).abs() < 0.05, "variance {var} not ~1");
    }

    #[test]
    fn distinct_seeds_diverge() {
        let mut a = Streams::root(1);
        let mut b = Streams::root(2);
        assert_ne!(a.next_u64(), b.next_u64());
    }
}
