use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

#[derive(Clone, Debug)]
pub struct VideoMeta {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration: f64,
}

fn parse_fps_str(s: &str) -> Option<f64> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((num_s, den_s)) = trimmed.split_once('/') {
        let num: f64 = num_s.trim().parse().ok()?;
        let den: f64 = den_s.trim().parse().ok()?;
        if den > 0.0 && num > 0.0 {
            return Some(num / den);
        }
        return None;
    }
    let val: f64 = trimmed.parse().ok()?;
    if val > 0.0 && val.is_finite() {
        Some(val)
    } else {
        None
    }
}

pub fn probe_video(path: &Path) -> Result<VideoMeta, String> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,duration",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("Failed to spawn ffprobe for '{}': {e}", path.display()))?;

    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("ffprobe failed for '{}': {}", path.display(), err.trim()));
    }

    let root: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("Failed to parse ffprobe JSON for '{}': {e}", path.display()))?;

    let stream = root
        .get("streams")
        .and_then(|s| s.as_array())
        .and_then(|arr| arr.first())
        .ok_or_else(|| format!("No video stream found in '{}'", path.display()))?;

    let width = stream
        .get("width")
        .and_then(|v| v.as_u64())
        .map(|v| v as u32)
        .filter(|&w| w > 0)
        .ok_or_else(|| format!("Missing video width in '{}'", path.display()))?;
    let height = stream
        .get("height")
        .and_then(|v| v.as_u64())
        .map(|v| v as u32)
        .filter(|&h| h > 0)
        .ok_or_else(|| format!("Missing video height in '{}'", path.display()))?;

    let fps = stream
        .get("avg_frame_rate")
        .and_then(|v| v.as_str())
        .and_then(parse_fps_str)
        .or_else(|| {
            stream
                .get("r_frame_rate")
                .and_then(|v| v.as_str())
                .and_then(parse_fps_str)
        })
        .unwrap_or(30.0)
        .clamp(1.0, 240.0);

    let parse_dur = |val: Option<&serde_json::Value>| -> Option<f64> {
        val.and_then(|v| {
            v.as_str()
                .and_then(|s| s.parse::<f64>().ok())
                .or_else(|| v.as_f64())
        })
        .filter(|&d| d.is_finite() && d > 0.0)
    };

    let duration = parse_dur(stream.get("duration"))
        .or_else(|| root.get("format").and_then(|f| parse_dur(f.get("duration"))))
        .unwrap_or(0.0);

    Ok(VideoMeta {
        width,
        height,
        fps,
        duration,
    })
}

pub struct VideoDecoder {
    path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration: f64,
    child: Option<Child>,
    stdout: Option<BufReader<ChildStdout>>,
    pipe_next_frame: u64,
    cached_frame_idx: Option<u64>,
    cached_rgba: Vec<u8>,
    frame_byte_len: usize,
}

impl VideoDecoder {
    pub fn open(path: &Path) -> Result<Self, String> {
        let meta = probe_video(path)?;
        let frame_byte_len = (meta.width as usize) * (meta.height as usize) * 4;
        Ok(Self {
            path: path.to_path_buf(),
            width: meta.width,
            height: meta.height,
            fps: meta.fps,
            duration: meta.duration,
            child: None,
            stdout: None,
            pipe_next_frame: 0,
            cached_frame_idx: None,
            cached_rgba: vec![0u8; frame_byte_len],
            frame_byte_len,
        })
    }

    fn kill_child(&mut self) {
        self.stdout.take();
        if let Some(mut ch) = self.child.take() {
            let _ = ch.kill();
            let _ = ch.wait();
        }
    }

    fn spawn_at(&mut self, seek_t: f64, target_frame: u64) -> Result<(), String> {
        self.kill_child();
        let ss = format!("{:.6}", seek_t.max(0.0));
        let mut child = Command::new("ffmpeg")
            .args(["-v", "error", "-ss", &ss, "-i"])
            .arg(&self.path)
            .args(["-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed to spawn ffmpeg decoder for '{}': {e}", self.path.display()))?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Failed to open ffmpeg stdout pipe".to_string())?;
        self.stdout = Some(BufReader::with_capacity(self.frame_byte_len.min(4 * 1024 * 1024), stdout));
        self.child = Some(child);
        self.pipe_next_frame = target_frame;
        Ok(())
    }

    fn read_next_frame(&mut self) -> Result<bool, String> {
        let Some(ref mut reader) = self.stdout else {
            return Ok(false);
        };
        let mut buf = vec![0u8; self.frame_byte_len];
        match reader.read_exact(&mut buf) {
            Ok(()) => {
                self.cached_rgba = buf;
                Ok(true)
            }
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
            Err(e) => Err(format!("Video pipe read error for '{}': {e}", self.path.display())),
        }
    }

    /// Decodes or returns cached RGBA8 frame for composition time `comp_t`.
    /// Returns `Ok(None)` when `comp_t < start_time`.
    pub fn frame_at(
        &mut self,
        comp_t: f64,
        start_time: f64,
        loop_playback: bool,
    ) -> Result<Option<(u64, &[u8])>, String> {
        if comp_t < start_time {
            return Ok(None);
        }
        let mut video_t = comp_t - start_time;
        if self.duration > 0.0 {
            let max_t = (self.duration - (0.5 / self.fps.max(1.0))).max(0.0);
            if loop_playback {
                video_t = video_t.rem_euclid(self.duration);
                if video_t > max_t {
                    video_t = max_t;
                }
            } else if video_t > max_t {
                video_t = max_t;
            }
        }
        let target_frame = (video_t * self.fps).floor().max(0.0) as u64;

        if self.cached_frame_idx == Some(target_frame) {
            return Ok(Some((target_frame, &self.cached_rgba)));
        }

        let can_step_forward = self.child.is_some()
            && target_frame >= self.pipe_next_frame
            && (target_frame - self.pipe_next_frame) <= 30;

        if can_step_forward {
            let steps = target_frame - self.pipe_next_frame + 1;
            let mut got_any = false;
            for _ in 0..steps {
                if self.read_next_frame()? {
                    got_any = true;
                    self.pipe_next_frame += 1;
                } else {
                    break;
                }
            }
            if got_any || self.cached_frame_idx.is_some() {
                self.cached_frame_idx = Some(target_frame);
                return Ok(Some((target_frame, &self.cached_rgba)));
            }
        }

        self.spawn_at(video_t, target_frame)?;
        if self.read_next_frame()? {
            self.pipe_next_frame = target_frame + 1;
            self.cached_frame_idx = Some(target_frame);
            return Ok(Some((target_frame, &self.cached_rgba)));
        }

        // If seeking right near EOF yielded 0 frames, fall back slightly to last decodable frame
        if self.duration > 0.0 && video_t > 0.1 {
            let fallback_t = (video_t - 0.15).max(0.0);
            self.spawn_at(fallback_t, target_frame)?;
            if self.read_next_frame()? {
                self.pipe_next_frame = target_frame + 1;
                self.cached_frame_idx = Some(target_frame);
                return Ok(Some((target_frame, &self.cached_rgba)));
            }
        }

        Err(format!(
            "Failed to decode video frame at t={video_t:.3}s from '{}'",
            self.path.display()
        ))
    }
}

impl Drop for VideoDecoder {
    fn drop(&mut self) {
        self.kill_child();
    }
}
