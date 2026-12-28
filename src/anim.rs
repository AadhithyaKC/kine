use std::f32::consts::E;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Easing {
    Linear,
    Hold,
    InQuad,
    OutQuad,
    InOutQuad,
    InCubic,
    OutCubic,
    InOutCubic,
    InExpo,
    EaseInOut,
    EaseOutExpo,
    CubicBezier(f32, f32, f32, f32),
}

impl Default for Easing {
    fn default() -> Self {
        Self::Linear
    }
}

impl Easing {
    pub fn from_str(s: &str) -> Self {
        let low = s.trim().to_ascii_lowercase();
        let norm: String = low
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '(' || *c == ')' || *c == ',' || *c == '.' || *c == '-')
            .collect();

        if let Some(inner) = norm.strip_prefix("cubicbezier(").and_then(|r| r.strip_suffix(')')) {
            let nums: Vec<f32> = inner
                .split(',')
                .filter_map(|p| p.trim().parse::<f32>().ok())
                .collect();
            if nums.len() == 4 {
                return Self::CubicBezier(nums[0].clamp(0.0, 1.0), nums[1], nums[2].clamp(0.0, 1.0), nums[3]);
            }
        }

        match norm.as_str() {
            "hold" => Self::Hold,
            "inquad" => Self::InQuad,
            "outquad" => Self::OutQuad,
            "inoutquad" => Self::InOutQuad,
            "incubic" => Self::InCubic,
            "outcubic" => Self::OutCubic,
            "inoutcubic" | "easeinout" | "inout" => Self::EaseInOut,
            "inexpo" => Self::InExpo,
            "outexpo" | "easeoutexpo" => Self::EaseOutExpo,
            _ => Self::Linear,
        }
    }

    pub fn eval(&self, u: f32) -> f32 {
        let x = u.clamp(0.0, 1.0);
        match *self {
            Self::Linear => x,
            Self::Hold => {
                if x >= 1.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::InQuad => x * x,
            Self::OutQuad => 1.0 - (1.0 - x) * (1.0 - x),
            Self::InOutQuad => {
                if x < 0.5 {
                    2.0 * x * x
                } else {
                    1.0 - (-2.0 * x + 2.0).powi(2) * 0.5
                }
            }
            Self::InCubic => x * x * x,
            Self::OutCubic => 1.0 - (1.0 - x).powi(3),
            Self::InOutCubic | Self::EaseInOut => {
                if x < 0.5 {
                    4.0 * x * x * x
                } else {
                    1.0 - (-2.0 * x + 2.0).powi(3) * 0.5
                }
            }
            Self::InExpo => {
                if x <= 0.0 {
                    0.0
                } else {
                    2.0f32.powf(10.0 * x - 10.0)
                }
            }
            Self::EaseOutExpo => {
                if x >= 1.0 {
                    1.0
                } else {
                    1.0 - 2.0f32.powf(-10.0 * x)
                }
            }
            Self::CubicBezier(x1, y1, x2, y2) => eval_cubic_bezier(x, x1, y1, x2, y2),
        }
    }
}

fn sample_bezier(t: f32, p1: f32, p2: f32) -> f32 {
    let mt = 1.0 - t;
    3.0 * mt * mt * t * p1 + 3.0 * mt * t * t * p2 + t * t * t
}

fn sample_bezier_deriv(t: f32, p1: f32, p2: f32) -> f32 {
    let mt = 1.0 - t;
    3.0 * mt * mt * p1 + 6.0 * mt * t * (p2 - p1) + 3.0 * t * t * (1.0 - p2)
}

fn eval_cubic_bezier(x: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let cx1 = x1.clamp(0.0, 1.0);
    let cx2 = x2.clamp(0.0, 1.0);

    let mut t = x;
    let mut lo = 0.0f32;
    let mut hi = 1.0f32;
    for _ in 0..8 {
        let bx = sample_bezier(t, cx1, cx2);
        let err = bx - x;
        if err.abs() < 1e-6 {
            return sample_bezier(t, y1, y2);
        }
        if err < 0.0 {
            lo = lo.max(t);
        } else {
            hi = hi.min(t);
        }
        let d = sample_bezier_deriv(t, cx1, cx2);
        if d.abs() < 1e-5 {
            break;
        }
        let next = t - err / d;
        if next > lo && next < hi {
            t = next;
        } else {
            t = 0.5 * (lo + hi);
        }
    }
    for _ in 0..16 {
        let bx = sample_bezier(t, cx1, cx2);
        if (bx - x).abs() < 1e-6 {
            break;
        }
        if bx < x {
            lo = t;
        } else {
            hi = t;
        }
        t = 0.5 * (lo + hi);
    }
    sample_bezier(t, y1, y2)
}

/// Deterministic analytical damped harmonic oscillator evaluating a 0 -> 1 step at time `dt`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spring {
    pub stiffness: f32,
    pub damping: f32,
    pub mass: f32,
    pub initial_velocity: f32,
}

impl Default for Spring {
    fn default() -> Self {
        Self {
            stiffness: 180.0,
            damping: 22.0,
            mass: 1.0,
            initial_velocity: 0.0,
        }
    }
}

impl Spring {
    pub fn new(stiffness: f32, damping: f32, mass: f32, initial_velocity: f32) -> Self {
        Self {
            stiffness: stiffness.max(1e-3),
            damping: damping.max(0.0),
            mass: mass.max(1e-4),
            initial_velocity,
        }
    }

    pub fn eval(&self, dt: f32) -> f32 {
        if dt <= 0.0 {
            return 0.0;
        }
        let k = self.stiffness.max(1e-3);
        let m = self.mass.max(1e-4);
        let c = self.damping.max(0.0);
        let v0 = self.initial_velocity;

        let omega0 = (k / m).sqrt();
        let zeta = c / (2.0 * (k * m).sqrt());

        if zeta > 0.0 && (-zeta * omega0 * dt).exp() < 1e-6 && dt > 0.5 {
            return 1.0;
        }

        let u = if (zeta - 1.0).abs() < 1e-5 {
            // Critically damped: u(t) = e^(-w0*t) * (-1 + (v0 - w0)*t)
            let decay = E.powf(-omega0 * dt);
            decay * (-1.0 + (v0 - omega0) * dt)
        } else if zeta < 1.0 {
            // Underdamped
            let omega_d = omega0 * (1.0 - zeta * zeta).max(1e-8).sqrt();
            let decay = E.powf(-zeta * omega0 * dt);
            let a = -1.0;
            let b = (v0 - zeta * omega0) / omega_d;
            decay * (a * (omega_d * dt).cos() + b * (omega_d * dt).sin())
        } else {
            // Overdamped
            let sq = (zeta * zeta - 1.0).max(1e-8).sqrt();
            let r1 = -omega0 * (zeta - sq);
            let r2 = -omega0 * (zeta + sq);
            let denom = (r1 - r2).max(1e-8);
            let c1 = (v0 + r2) / denom;
            let c2 = -1.0 - c1;
            c1 * E.powf(r1 * dt) + c2 * E.powf(r2 * dt)
        };

        1.0 + u
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Curve {
    Ease(Easing),
    Spring(Spring),
}

impl Default for Curve {
    fn default() -> Self {
        Self::Ease(Easing::Linear)
    }
}

pub trait TrackValue: Clone + std::fmt::Debug {
    fn zero() -> Self;
    fn lerp(a: &Self, b: &Self, factor: f32) -> Self;
}

impl TrackValue for f32 {
    fn zero() -> Self {
        0.0
    }

    fn lerp(a: &Self, b: &Self, factor: f32) -> Self {
        a + (b - a) * factor
    }
}

impl TrackValue for [f32; 2] {
    fn zero() -> Self {
        [0.0, 0.0]
    }

    fn lerp(a: &Self, b: &Self, factor: f32) -> Self {
        [a[0] + (b[0] - a[0]) * factor, a[1] + (b[1] - a[1]) * factor]
    }
}

impl TrackValue for [f32; 4] {
    fn zero() -> Self {
        [0.0, 0.0, 0.0, 0.0]
    }

    fn lerp(a: &Self, b: &Self, factor: f32) -> Self {
        [
            a[0] + (b[0] - a[0]) * factor,
            a[1] + (b[1] - a[1]) * factor,
            a[2] + (b[2] - a[2]) * factor,
            a[3] + (b[3] - a[3]) * factor,
        ]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Keyframe<T> {
    pub t: f32,
    pub value: T,
    pub curve: Curve,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KeyframeTrack<T> {
    pub keys: Vec<Keyframe<T>>,
}

impl<T: TrackValue> KeyframeTrack<T> {
    pub fn static_val(v: T) -> Self {
        Self {
            keys: vec![Keyframe {
                t: 0.0,
                value: v,
                curve: Curve::Ease(Easing::Linear),
            }],
        }
    }

    pub fn transition(v0: T, v1: T, t0: f32, t1: f32, ease: Easing) -> Self {
        Self {
            keys: vec![
                Keyframe {
                    t: t0,
                    value: v0,
                    curve: Curve::Ease(ease),
                },
                Keyframe {
                    t: t1.max(t0 + 1e-5),
                    value: v1,
                    curve: Curve::Ease(Easing::Linear),
                },
            ],
        }
    }

    pub fn spring_to(v0: T, v1: T, t0: f32, t1: f32, spring: Spring) -> Self {
        Self {
            keys: vec![
                Keyframe {
                    t: t0,
                    value: v0,
                    curve: Curve::Spring(spring),
                },
                Keyframe {
                    t: t1.max(t0 + 1e-5),
                    value: v1,
                    curve: Curve::Ease(Easing::Linear),
                },
            ],
        }
    }

    pub fn from_keys(mut keys: Vec<Keyframe<T>>) -> Self {
        keys.sort_by(|a, b| a.t.total_cmp(&b.t));
        Self { keys }
    }

    pub fn eval(&self, t: f32) -> T {
        if self.keys.is_empty() {
            return T::zero();
        }
        if self.keys.len() == 1 || t <= self.keys[0].t {
            return self.keys[0].value.clone();
        }
        let n = self.keys.len();
        for idx in 0..(n - 1) {
            let k0 = &self.keys[idx];
            let k1 = &self.keys[idx + 1];
            let is_last_seg = idx + 1 == n - 1;
            match k0.curve {
                Curve::Spring(sp) => {
                    if t >= k0.t && (is_last_seg || t < k1.t) {
                        let f = sp.eval(t - k0.t);
                        return T::lerp(&k0.value, &k1.value, f);
                    }
                }
                Curve::Ease(ease) => {
                    if t >= k0.t && t <= k1.t {
                        let dt = (k1.t - k0.t).max(1e-9);
                        let u = ease.eval((t - k0.t) / dt);
                        return T::lerp(&k0.value, &k1.value, u);
                    }
                }
            }
        }
        self.keys[n - 1].value.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn easings_boundaries_and_cubic_bezier() {
        for e in [
            Easing::Linear,
            Easing::EaseInOut,
            Easing::EaseOutExpo,
            Easing::CubicBezier(0.16, 1.0, 0.3, 1.0),
        ] {
            assert!((e.eval(0.0) - 0.0).abs() < 1e-4, "{e:?} @ 0");
            assert!((e.eval(1.0) - 1.0).abs() < 1e-4, "{e:?} @ 1");
        }
        assert!(Easing::EaseOutExpo.eval(0.25) > 0.75);
        assert!(Easing::EaseInOut.eval(0.5).abs() - 0.5 < 1e-4);
        let cb = Easing::CubicBezier(0.16, 1.0, 0.3, 1.0);
        assert!(cb.eval(0.3) > 0.6);
    }

    #[test]
    fn spring_analytical_underdamped_critical_and_deterministic() {
        // Underdamped snappy spring overshoots 1.0 then settles cleanly
        let snappy = Spring::new(180.0, 14.0, 1.0, 0.0);
        assert!((snappy.eval(0.0) - 0.0).abs() < 1e-6);
        let peak = (1..=40)
            .map(|i| snappy.eval(i as f32 * 0.025))
            .fold(0.0f32, f32::max);
        assert!(peak > 1.05, "Expected underdamped overshoot, got {peak}");
        assert!((snappy.eval(3.0) - 1.0).abs() < 1e-3);

        // Critically damped spring never overshoots when v0 = 0
        let k = 180.0f32;
        let m = 1.0f32;
        let c_crit = 2.0 * (k * m).sqrt();
        let crit = Spring::new(k, c_crit, m, 0.0);
        for i in 0..=80 {
            let v = crit.eval(i as f32 * 0.02);
            assert!(v >= -1e-5 && v <= 1.0 + 1e-5, "Critical damped out of range: {v}");
        }

        // Order-independent deterministic evaluation
        let a = snappy.eval(0.42);
        let b = snappy.eval(1.17);
        assert_eq!(snappy.eval(0.42), a);
        assert_eq!(snappy.eval(1.17), b);
    }

    #[test]
    fn keyframe_tracks_scalar_and_vec2() {
        let tr = KeyframeTrack::from_keys(vec![
            Keyframe {
                t: 1.0,
                value: 200.0,
                curve: Curve::Ease(Easing::EaseOutExpo),
            },
            Keyframe {
                t: 0.0,
                value: 100.0,
                curve: Curve::Ease(Easing::Linear),
            },
            Keyframe {
                t: 2.0,
                value: 400.0,
                curve: Curve::Ease(Easing::Linear),
            },
        ]);
        assert!((tr.eval(-0.5) - 100.0).abs() < 1e-5);
        assert!((tr.eval(0.5) - 150.0).abs() < 1e-5);
        assert!(tr.eval(1.25) > 350.0);
        assert!((tr.eval(2.5) - 400.0).abs() < 1e-5);

        let pos = KeyframeTrack::<[f32; 2]>::spring_to(
            [960.0, 1400.0],
            [960.0, 720.0],
            0.2,
            1.4,
            Spring::new(180.0, 22.0, 1.0, 0.0),
        );
        assert_eq!(pos.eval(0.1), [960.0, 1400.0]);
        let mid = pos.eval(0.5);
        assert!((mid[0] - 960.0).abs() < 1e-5);
        assert!(mid[1] < 1400.0 && mid[1] > 650.0);
        assert!((pos.eval(3.0)[1] - 720.0).abs() < 1e-2);
    }
}
