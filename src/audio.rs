use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::{Arc, Mutex};

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

const GRID_HZ: f64 = 100.0; // 10 ms hop

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AudioSource {
    Rms,
    Bass,
    High,
}

impl AudioSource {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "rms" | "level" | "volume" => Ok(Self::Rms),
            "bass" | "low" | "sub" => Ok(Self::Bass),
            "high" | "treble" | "hi" => Ok(Self::High),
            other => Err(format!(
                "Invalid audio source '{other}'; expected 'rms', 'bass', or 'high'"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReactiveProp {
    Scale,
    ScaleX,
    ScaleY,
    Opacity,
    Hdr,
    Rotation,
    X,
    Y,
}

impl ReactiveProp {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "scale" => Ok(Self::Scale),
            "scale_x" => Ok(Self::ScaleX),
            "scale_y" => Ok(Self::ScaleY),
            "opacity" => Ok(Self::Opacity),
            "hdr" | "hdr_gain" => Ok(Self::Hdr),
            "rotation" | "rot" => Ok(Self::Rotation),
            "x" => Ok(Self::X),
            "y" => Ok(Self::Y),
            other => Err(format!(
                "Invalid reactive prop '{other}'; expected scale, scale_x, scale_y, opacity, hdr, rotation, x, or y"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReactiveMode {
    Multiply,
    Add,
    Replace,
}

impl ReactiveMode {
    pub fn default_for(prop: ReactiveProp) -> Self {
        match prop {
            ReactiveProp::Scale
            | ReactiveProp::ScaleX
            | ReactiveProp::ScaleY
            | ReactiveProp::Opacity
            | ReactiveProp::Hdr => Self::Multiply,
            ReactiveProp::Rotation | ReactiveProp::X | ReactiveProp::Y => Self::Add,
        }
    }

    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "multiply" | "mul" => Ok(Self::Multiply),
            "add" => Ok(Self::Add),
            "replace" | "set" => Ok(Self::Replace),
            other => Err(format!(
                "Invalid reactive mode '{other}'; expected 'multiply', 'add', or 'replace'"
            )),
        }
    }

    pub fn apply(self, base: f32, val: f32) -> f32 {
        match self {
            Self::Multiply => base * val,
            Self::Add => base + val,
            Self::Replace => val,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ReactiveBinding {
    pub prop: ReactiveProp,
    pub source: AudioSource,
    pub min: f32,
    pub max: f32,
    pub smoothing: f32,
    pub mode: ReactiveMode,
}

struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn lowpass(sample_rate: f64, cutoff_hz: f64, q: f64) -> Self {
        let fc = cutoff_hz.clamp(10.0, sample_rate * 0.45);
        let w0 = 2.0 * std::f64::consts::PI * fc / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w0) * 0.5) / a0,
            b1: (1.0 - cos_w0) / a0,
            b2: ((1.0 - cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn highpass(sample_rate: f64, cutoff_hz: f64, q: f64) -> Self {
        let fc = cutoff_hz.clamp(10.0, sample_rate * 0.45);
        let w0 = 2.0 * std::f64::consts::PI * fc / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w0) * 0.5) / a0,
            b1: -(1.0 + cos_w0) / a0,
            b2: ((1.0 + cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

fn normalize_band_p98(raw: &[f32]) -> Vec<f32> {
    if raw.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<f32> = raw
        .iter()
        .copied()
        .map(|v| if v.is_finite() && v > 0.0 { v } else { 0.0 })
        .collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let idx = ((sorted.len() - 1) * 98) / 100;
    let peak = sorted[idx];
    if peak <= 1e-6 {
        return vec![0.0; raw.len()];
    }
    raw.iter()
        .map(|&v| {
            if v.is_finite() {
                (v / peak).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect()
}

#[derive(Debug)]
struct AudioTrackInner {
    pub sample_rate: u32,
    pub duration: f64,
    rms: Vec<f32>,
    bass: Vec<f32>,
    high: Vec<f32>,
    smoothed_cache: Mutex<HashMap<(AudioSource, u32), Vec<f32>>>,
}

#[derive(Clone, Debug)]
pub struct AudioTrack(Arc<AudioTrackInner>);

impl AudioTrack {
    pub fn load(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("Failed to open audio file '{}': {e}", path.display()))?;
        let mss = MediaSourceStream::new(Box::new(file), Default::default());

        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }

        let probed = symphonia::default::get_probe()
            .format(
                &hint,
                mss,
                &FormatOptions::default(),
                &MetadataOptions::default(),
            )
            .map_err(|e| format!("Failed to probe audio '{}': {e}", path.display()))?;

        let mut format = probed.format;
        let track = format
            .tracks()
            .iter()
            .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
            .ok_or_else(|| format!("No playable audio track found in '{}'", path.display()))?;
        let track_id = track.id;
        let mut sample_rate = track.codec_params.sample_rate.unwrap_or(44_100);

        let mut decoder = symphonia::default::get_codecs()
            .make(&track.codec_params, &DecoderOptions::default())
            .map_err(|e| format!("Unsupported audio codec in '{}': {e}", path.display()))?;

        let mut mono: Vec<f32> = Vec::new();
        let mut sample_buf: Option<SampleBuffer<f32>> = None;

        loop {
            let packet = match format.next_packet() {
                Ok(p) => p,
                Err(SymphoniaError::IoError(ref err))
                    if err.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    break;
                }
                Err(SymphoniaError::ResetRequired) => {
                    decoder.reset();
                    continue;
                }
                Err(e) => {
                    return Err(format!("Audio read error in '{}': {e}", path.display()));
                }
            };

            if packet.track_id() != track_id {
                continue;
            }

            match decoder.decode(&packet) {
                Ok(decoded) => {
                    let spec = *decoded.spec();
                    sample_rate = spec.rate.max(1);
                    let ch = spec.channels.count().max(1);
                    let frames = decoded.frames();
                    if frames == 0 {
                        continue;
                    }
                    let buf = sample_buf.get_or_insert_with(|| {
                        SampleBuffer::<f32>::new(decoded.capacity() as u64, spec)
                    });
                    if buf.capacity() < frames * ch {
                        *buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
                    }
                    buf.copy_interleaved_ref(decoded);
                    let samples = buf.samples();
                    for frame in samples.chunks_exact(ch) {
                        let sum: f32 = frame.iter().copied().sum();
                        let s = (sum / (ch as f32)).clamp(-1.0, 1.0);
                        mono.push(if s.is_finite() { s } else { 0.0 });
                    }
                }
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(SymphoniaError::IoError(ref err))
                    if err.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    break;
                }
                Err(e) => {
                    return Err(format!("Audio decode error in '{}': {e}", path.display()));
                }
            }
        }

        if mono.is_empty() {
            return Err(format!("Audio file '{}' decoded 0 samples", path.display()));
        }

        Ok(Self::from_mono_samples(&mono, sample_rate))
    }

    pub fn from_mono_samples(mono: &[f32], sample_rate: u32) -> Self {
        let sr = sample_rate.max(1);
        let sr_f = sr as f64;
        let duration = (mono.len() as f64) / sr_f;
        let hop_samples = ((sr_f / GRID_HZ).round() as usize).max(1);

        let mut lp = Biquad::lowpass(sr_f, 150.0, 0.7071);
        let mut hp = Biquad::highpass(sr_f, 2500.0, 0.7071);

        let num_hops = mono.len().div_ceil(hop_samples);
        let mut rms_raw = Vec::with_capacity(num_hops);
        let mut bass_raw = Vec::with_capacity(num_hops);
        let mut high_raw = Vec::with_capacity(num_hops);

        for chunk in mono.chunks(hop_samples) {
            let n = chunk.len() as f64;
            let mut sum_rms = 0.0f64;
            let mut sum_bass = 0.0f64;
            let mut sum_high = 0.0f64;
            for &s in chunk {
                let x = s as f64;
                let b = lp.process(x);
                let h = hp.process(x);
                sum_rms += x * x;
                sum_bass += b * b;
                sum_high += h * h;
            }
            rms_raw.push((sum_rms / n).sqrt() as f32);
            bass_raw.push((sum_bass / n).sqrt() as f32);
            high_raw.push((sum_high / n).sqrt() as f32);
        }

        Self(Arc::new(AudioTrackInner {
            sample_rate: sr,
            duration,
            rms: normalize_band_p98(&rms_raw),
            bass: normalize_band_p98(&bass_raw),
            high: normalize_band_p98(&high_raw),
            smoothed_cache: Mutex::new(HashMap::new()),
        }))
    }

    pub fn sample_rate(&self) -> u32 {
        self.0.sample_rate
    }

    pub fn duration(&self) -> f64 {
        self.0.duration
    }

    fn raw_band(&self, source: AudioSource) -> &[f32] {
        match source {
            AudioSource::Rms => &self.0.rms,
            AudioSource::Bass => &self.0.bass,
            AudioSource::High => &self.0.high,
        }
    }

    /// Evaluates the normalized `[0.0, 1.0]` smoothed envelope deterministically at any `t` (in seconds).
    pub fn sample_smoothed(&self, t: f64, source: AudioSource, smoothing: f32) -> f32 {
        if !t.is_finite() || t < 0.0 || t > self.0.duration || self.0.rms.is_empty() {
            return 0.0;
        }
        let s_clamped = if smoothing.is_finite() {
            smoothing.clamp(0.0, 5.0)
        } else {
            0.0
        };
        let q_smooth = (s_clamped * 1000.0).round() as u32;

        let mut cache = self.0.smoothed_cache.lock().unwrap();
        let curve = cache.entry((source, q_smooth)).or_insert_with(|| {
            let raw = self.raw_band(source);
            if raw.is_empty() || q_smooth == 0 {
                return raw.to_vec();
            }
            // Causal EMA over the fixed 100 Hz grid; scaled so smoothing=0.12 tracks beats cleanly.
            let tau = (q_smooth as f64) * 0.001 * 0.40;
            let k = (-1.0 / (GRID_HZ * tau)).exp() as f32;
            let one_minus_k = 1.0 - k;
            let mut out = Vec::with_capacity(raw.len());
            let mut prev = raw[0];
            out.push(prev);
            for &x in &raw[1..] {
                prev = prev * k + x * one_minus_k;
                out.push(prev.clamp(0.0, 1.0));
            }
            out
        });

        let pos = (t * GRID_HZ).clamp(0.0, (curve.len().saturating_sub(1)) as f64);
        let idx0 = pos.floor() as usize;
        let idx1 = (idx0 + 1).min(curve.len() - 1);
        let frac = (pos - (idx0 as f64)) as f32;
        (curve[idx0] + (curve[idx1] - curve[idx0]) * frac).clamp(0.0, 1.0)
    }

    pub fn sample_at_comp_time(
        &self,
        comp_t: f64,
        offset: f64,
        source: AudioSource,
        smoothing: f32,
    ) -> f32 {
        self.sample_smoothed(comp_t - offset, source, smoothing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_test_wav(path: &Path, sample_rate: u32, samples: &[f32]) {
        let mut f = File::create(path).unwrap();
        let data_bytes = (samples.len() * 2) as u32;
        let riff_size = 36 + data_bytes;
        f.write_all(b"RIFF").unwrap();
        f.write_all(&riff_size.to_le_bytes()).unwrap();
        f.write_all(b"WAVEfmt ").unwrap();
        f.write_all(&16u32.to_le_bytes()).unwrap();
        f.write_all(&1u16.to_le_bytes()).unwrap(); // PCM
        f.write_all(&1u16.to_le_bytes()).unwrap(); // mono
        f.write_all(&sample_rate.to_le_bytes()).unwrap();
        f.write_all(&(sample_rate * 2).to_le_bytes()).unwrap();
        f.write_all(&2u16.to_le_bytes()).unwrap();
        f.write_all(&16u16.to_le_bytes()).unwrap();
        f.write_all(b"data").unwrap();
        f.write_all(&data_bytes.to_le_bytes()).unwrap();
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
            f.write_all(&v.to_le_bytes()).unwrap();
        }
    }

    #[test]
    fn audio_band_separation_normalization_and_determinism() {
        let sr = 44_100u32;
        let dur_s = 3.0f64;
        let n = (sr as f64 * dur_s) as usize;
        let mut samples = Vec::with_capacity(n);
        for i in 0..n {
            let t = (i as f64) / (sr as f64);
            // First 1.0s: 90 Hz bass tone; 1.0..2.0s: silence; 2.0..3.0s: 5 kHz high tone
            let v = if t < 1.0 {
                (2.0 * std::f64::consts::PI * 90.0 * t).sin() * 0.8
            } else if t >= 2.0 {
                (2.0 * std::f64::consts::PI * 5000.0 * t).sin() * 0.8
            } else {
                0.0
            };
            samples.push(v as f32);
        }

        let tmp_wav = std::env::temp_dir().join("kine_rs_test_audio_bands.wav");
        write_test_wav(&tmp_wav, sr, &samples);
        let track = AudioTrack::load(&tmp_wav).expect("load synthetic wav");
        let _ = std::fs::remove_file(&tmp_wav);

        assert_eq!(track.sample_rate(), sr);
        assert!((track.duration() - dur_s).abs() < 0.02);

        // At t=0.50 (90 Hz sine): bass >> high
        let bass_low = track.sample_smoothed(0.50, AudioSource::Bass, 0.10);
        let high_low = track.sample_smoothed(0.50, AudioSource::High, 0.10);
        assert!(bass_low > 0.7 && bass_low <= 1.0, "bass_low={bass_low}");
        assert!(high_low < 0.05, "high_low={high_low}");

        // At t=2.50 (5 kHz sine): high >> bass
        let bass_hi = track.sample_smoothed(2.50, AudioSource::Bass, 0.10);
        let high_hi = track.sample_smoothed(2.50, AudioSource::High, 0.10);
        assert!(high_hi > 0.7 && high_hi <= 1.0, "high_hi={high_hi}");
        assert!(bass_hi < 0.05, "bass_hi={bass_hi}");

        // Out-of-bounds returns 0.0
        assert_eq!(track.sample_smoothed(-0.5, AudioSource::Rms, 0.12), 0.0);
        assert_eq!(track.sample_smoothed(10.0, AudioSource::Rms, 0.12), 0.0);

        // Strict determinism regardless of scrub order
        let _ = track.sample_smoothed(0.10, AudioSource::Bass, 0.15);
        let v_after_forward = track.sample_smoothed(1.25, AudioSource::Bass, 0.15);
        let _ = track.sample_smoothed(2.90, AudioSource::Bass, 0.15);
        let v_after_backward = track.sample_smoothed(1.25, AudioSource::Bass, 0.15);
        assert_eq!(v_after_forward.to_bits(), v_after_backward.to_bits());
    }
}
