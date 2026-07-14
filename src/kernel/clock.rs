//! Fixed-timestep simulation clock (P0 §4.5).
//!
//! Time is an **integer tick** times a **rational `dt`** (`dt_num / dt_den`
//! seconds). Nothing accumulates a running `f64` sum, so there is no timestep
//! drift over long clips: `time_s(tick)` is always `tick·dt_num / dt_den`
//! evaluated with a 128-bit intermediate. Batch clips and the (deferred) live
//! loop both consume ticks from a `SimClock`.

use super::{KernelError, Result};
use serde::{Deserialize, Serialize};

/// A fixed-timestep clock: integer tick + rational timestep.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimClock {
    /// Current tick index (starts at 0).
    tick: u64,
    /// Timestep numerator, seconds. `dt = dt_num / dt_den`.
    dt_num: u64,
    /// Timestep denominator, seconds. Never zero (enforced at construction).
    dt_den: u64,
}

impl SimClock {
    /// A clock with `dt = dt_num / dt_den` seconds, starting at tick 0.
    ///
    /// Errors ([`KernelError::InvalidParam`]) if either term is zero.
    pub fn new(dt_num: u64, dt_den: u64) -> Result<Self> {
        if dt_num == 0 || dt_den == 0 {
            return Err(KernelError::InvalidParam(format!(
                "dt = {dt_num}/{dt_den} s must have non-zero numerator and denominator"
            )));
        }
        Ok(SimClock {
            tick: 0,
            dt_num,
            dt_den,
        })
    }

    /// A clock ticking at `fps` frames per second (`dt = 1/fps`).
    pub fn from_fps(fps: u32) -> Result<Self> {
        SimClock::new(1, fps as u64)
    }

    /// The current tick index.
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// The timestep in seconds (exact rational rendered to `f64`).
    pub fn dt_s(&self) -> f64 {
        self.dt_num as f64 / self.dt_den as f64
    }

    /// Advance one tick and return the new tick index.
    pub fn advance(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    /// Jump directly to `tick` (deterministic replay / random access).
    pub fn seek(&mut self, tick: u64) {
        self.tick = tick;
    }

    /// The simulated time in seconds at the current tick.
    pub fn time_s(&self) -> f64 {
        self.time_at(self.tick)
    }

    /// The simulated time in seconds at an arbitrary tick — `tick·dt_num/dt_den`
    /// with a 128-bit intermediate multiply so no float error accumulates and no
    /// `u64` overflow occurs for realistic tick counts.
    pub fn time_at(&self, tick: u64) -> f64 {
        let numer = (tick as u128) * (self.dt_num as u128);
        numer as f64 / self.dt_den as f64
    }

    /// The simulated time at `tick + frac` of a timestep, where `frac ∈ [0, 1]`.
    ///
    /// This is the sub-tick entry point for the exposure-window accumulation
    /// hook (`render_at(tick + f·exposure)`, P0 §4.3) that CM4 / mira-p0 WS4
    /// consumes; the clock owns the arithmetic so callers never re-derive it.
    pub fn sub_time_s(&self, tick: u64, frac: f64) -> f64 {
        self.time_at(tick) + frac * self.dt_s()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_terms() {
        assert!(SimClock::new(0, 30).is_err());
        assert!(SimClock::new(1, 0).is_err());
        assert!(SimClock::from_fps(30).is_ok());
    }

    #[test]
    fn no_drift_over_long_run() {
        // 1/30 s is not representable in binary floating point; a naive running
        // sum drifts. The exact rational path must not.
        let mut c = SimClock::from_fps(30).unwrap();
        for _ in 0..1_000_000 {
            c.advance();
        }
        let exact = 1_000_000.0 / 30.0;
        assert_eq!(c.time_s(), exact);
        assert_eq!(c.tick(), 1_000_000);
    }

    #[test]
    fn seek_matches_advance() {
        let mut a = SimClock::from_fps(24).unwrap();
        for _ in 0..777 {
            a.advance();
        }
        let mut b = SimClock::from_fps(24).unwrap();
        b.seek(777);
        assert_eq!(a, b);
        assert_eq!(a.time_s(), b.time_s());
    }

    #[test]
    fn sub_tick_time_is_linear() {
        let c = SimClock::from_fps(50).unwrap(); // dt = 0.02 s
        assert_eq!(c.sub_time_s(10, 0.0), c.time_at(10));
        assert_eq!(c.sub_time_s(10, 1.0), c.time_at(11));
        assert!((c.sub_time_s(10, 0.5) - (0.2 + 0.01)).abs() < 1e-12);
    }

    #[test]
    fn rational_dt_exact() {
        let c = SimClock::new(1001, 30000).unwrap(); // 29.97 fps NTSC dt
        assert_eq!(c.time_at(30000), 1001.0);
    }

    #[test]
    fn roundtrips_through_json() {
        let mut c = SimClock::from_fps(60).unwrap();
        c.seek(123);
        let s = serde_json::to_string(&c).unwrap();
        let back: SimClock = serde_json::from_str(&s).unwrap();
        assert_eq!(c, back);
    }

    #[test]
    fn deny_unknown_fields_on_clock() {
        let bad = r#"{"tick":0,"dt_num":1,"dt_den":30,"bogus":1}"#;
        assert!(serde_json::from_str::<SimClock>(bad).is_err());
    }
}
