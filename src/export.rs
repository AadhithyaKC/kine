use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use crate::engine::{GargantuaEngine, RING_SLOTS};
use crate::media::resolve_media_path;

pub struct ExportStats {
    pub frames: usize,
    pub encoder: String,
    pub elapsed_ms: f64,
    pub avg_ms_per_frame: f64,
    pub effective_fps: f64,
}

fn probe_encoder(codec: &str, bit_depth: u8) -> Result<(), String> {
    let list_ok = Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).contains(codec))
        .unwrap_or(false);
    if !list_ok {
        return Err(format!("'{codec}' not listed by ffmpeg -encoders"));
    }
    if codec.contains("nvenc") {
        // Verify hardware device actually opens cleanly (256x256 satisfies NVENC min dims)
        let mut probe_args: Vec<&str> = vec![
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=256x256:d=0.1",
            "-c:v",
            codec,
        ];
        if bit_depth == 10 {
            if codec == "hevc_nvenc" {
                probe_args.extend(["-profile:v", "main10", "-pix_fmt", "p010le"]);
            } else if codec == "av1_nvenc" {
                probe_args.extend(["-pix_fmt", "p010le"]);
            } else {
                return Err(format!("'{codec}' does not support 10-bit p010le"));
            }
        }
        probe_args.extend(["-f", "null", "-"]);

        let out = Command::new("ffmpeg")
            .args(&probe_args)
            .output()
            .map_err(|e| format!("failed to spawn ffmpeg: {e}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            let snippet = if stderr.is_empty() {
                format!("exit code {:?}", out.status.code())
            } else {
                stderr.lines().take(3).collect::<Vec<_>>().join(" | ")
            };
            return Err(snippet);
        }
    }
    Ok(())
}

pub fn resolve_encoder(requested: &str, bit_depth: u8) -> String {
    let req = requested.trim().to_ascii_lowercase();
    let sw_fallback = if bit_depth == 10 {
        if probe_encoder("libx265", 10).is_ok() {
            "libx265"
        } else {
            "libx264"
        }
    } else {
        "libx264"
    };
    match req.as_str() {
        "auto" => {
            if probe_encoder("hevc_nvenc", bit_depth).is_ok() {
                "hevc_nvenc".to_string()
            } else if bit_depth == 8 && probe_encoder("h264_nvenc", 8).is_ok() {
                "h264_nvenc".to_string()
            } else if bit_depth == 10 && probe_encoder("av1_nvenc", 10).is_ok() {
                "av1_nvenc".to_string()
            } else {
                sw_fallback.to_string()
            }
        }
        "hevc_nvenc" | "h264_nvenc" | "av1_nvenc" => match probe_encoder(&req, bit_depth) {
            Ok(()) => req,
            Err(reason) => {
                eprintln!(
                    "[kine-rs] Warning: {req} ({bit_depth}-bit) unavailable ({reason}); falling back to {sw_fallback}"
                );
                sw_fallback.to_string()
            }
        },
        _ => requested.to_string(),
    }
}

pub struct StreamingVideoEncoder {
    pub encoder: String,
    frame_bytes: usize,
    child: Option<std::process::Child>,
    tx_full: Option<mpsc::SyncSender<Vec<u8>>>,
    rx_free: mpsc::Receiver<Vec<u8>>,
    writer_handle: Option<thread::JoinHandle<Result<(), String>>>,
}

impl StreamingVideoEncoder {
    pub fn spawn(
        out_path: &Path,
        width: u32,
        height: u32,
        fps: f32,
        bit_depth: u8,
        codec: &str,
        crf: u32,
        cq: u32,
    ) -> Result<Self, String> {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
            }
        }
        let w = width + (width % 2);
        let h = height + (height % 2);
        let bpp = if bit_depth == 10 { 8usize } else { 4usize };
        let frame_bytes = (width as usize) * (height as usize) * bpp;
        let encoder = resolve_encoder(codec, bit_depth);
        let args = build_ffmpeg_args(out_path, w, h, fps, bit_depth, &encoder, crf, cq, None);

        let mut child = Command::new("ffmpeg")
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed to spawn ffmpeg for '{}': {e}", out_path.display()))?;

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("Failed to open ffmpeg stdin for '{}'", out_path.display()))?;

        let (tx_full, rx_full) = mpsc::sync_channel::<Vec<u8>>(RING_SLOTS);
        let (tx_free, rx_free) = mpsc::sync_channel::<Vec<u8>>(RING_SLOTS + 1);
        for _ in 0..=RING_SLOTS {
            tx_free.send(vec![0u8; frame_bytes]).ok();
        }

        let writer_handle = thread::spawn(move || -> Result<(), String> {
            while let Ok(buf) = rx_full.recv() {
                stdin
                    .write_all(&buf)
                    .map_err(|e| format!("ffmpeg stdin write error: {e}"))?;
                let _ = tx_free.send(buf);
            }
            drop(stdin);
            Ok(())
        });

        Ok(Self {
            encoder,
            frame_bytes,
            child: Some(child),
            tx_full: Some(tx_full),
            rx_free,
            writer_handle: Some(writer_handle),
        })
    }

    pub fn write_frame(&mut self, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() != self.frame_bytes {
            return Err(format!(
                "StreamingVideoEncoder frame size mismatch: got {}, expected {}",
                bytes.len(),
                self.frame_bytes
            ));
        }
        let mut buf = self
            .rx_free
            .recv()
            .map_err(|_| "Encoder writer thread terminated unexpectedly".to_string())?;
        buf.copy_from_slice(bytes);
        self.tx_full
            .as_ref()
            .ok_or_else(|| "Encoder channel already closed".to_string())?
            .send(buf)
            .map_err(|_| "Encoder writer thread channel closed".to_string())
    }

    pub fn finish(mut self) -> Result<String, String> {
        drop(self.tx_full.take());
        let write_res = if let Some(h) = self.writer_handle.take() {
            h.join().map_err(|_| "Encoder writer thread panicked".to_string())?
        } else {
            Ok(())
        };
        let child = self.child.take().expect("child present until finish/drop");
        let output = child
            .wait_with_output()
            .map_err(|e| format!("ffmpeg wait failed: {e}"))?;
        write_res?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("ffmpeg exited with {}: {stderr}", output.status));
        }
        Ok(self.encoder.clone())
    }
}

impl Drop for StreamingVideoEncoder {
    fn drop(&mut self) {
        drop(self.tx_full.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(h) = self.writer_handle.take() {
            let _ = h.join();
        }
    }
}

fn build_ffmpeg_args(
    out_path: &Path,
    w: u32,
    h: u32,
    fps: f32,
    bit_depth: u8,
    encoder: &str,
    crf: u32,
    cq: u32,
    audio_input: Option<&(PathBuf, f64, f32)>,
) -> Vec<String> {
    let fps_str = if (fps - fps.round()).abs() < 1e-4 {
        format!("{}", fps.round() as u32)
    } else {
        format!("{fps:.4}")
    };
    let size_str = format!("{w}x{h}");
    let crf_str = crf.to_string();
    let cq_str = cq.to_string();
    let in_pix_fmt = if bit_depth == 10 { "rgba64le" } else { "rgba" };

    let mut args: Vec<String> = vec![
        "-y".into(),
        "-f".into(),
        "rawvideo".into(),
        "-pix_fmt".into(),
        in_pix_fmt.into(),
        "-s".into(),
        size_str,
        "-r".into(),
        fps_str,
        "-i".into(),
        "pipe:0".into(),
    ];

    if let Some((apath, offset, _)) = audio_input {
        if *offset < -1e-4 {
            args.extend(["-ss".into(), format!("{:.6}", -(*offset))]);
        } else if *offset > 1e-4 {
            args.extend(["-itsoffset".into(), format!("{:.6}", *offset)]);
        }
        args.extend(["-i".into(), apath.to_string_lossy().into_owned()]);
    }

    match encoder {
        "hevc_nvenc" | "h264_nvenc" | "av1_nvenc" => {
            args.extend(["-c:v".into(), encoder.to_string()]);
            if bit_depth == 10 {
                if encoder == "hevc_nvenc" {
                    args.extend(["-profile:v".into(), "main10".into()]);
                }
                args.extend(["-pix_fmt".into(), "p010le".into()]);
            } else {
                args.extend(["-pix_fmt".into(), "yuv420p".into()]);
            }
            args.extend(["-preset".into(), "p4".into(), "-cq".into(), cq_str]);
        }
        "libvpx-vp9" | "vp9" => {
            args.extend([
                "-c:v".into(),
                "libvpx-vp9".into(),
                "-pix_fmt".into(),
                "yuva420p".into(),
                "-b:v".into(),
                "0".into(),
                "-crf".into(),
                crf_str,
            ]);
        }
        "prores4444" | "prores_ks" => {
            args.extend([
                "-c:v".into(),
                "prores_ks".into(),
                "-profile:v".into(),
                "4444".into(),
                "-pix_fmt".into(),
                "yuva444p10le".into(),
                "-vendor".into(),
                "apl0".into(),
            ]);
        }
        _ => {
            let out_pix = if bit_depth == 10 { "yuv420p10le" } else { "yuv420p" };
            args.extend([
                "-c:v".into(),
                encoder.to_string(),
                "-pix_fmt".into(),
                out_pix.into(),
                "-preset".into(),
                "fast".into(),
                "-crf".into(),
                crf_str,
            ]);
        }
    }
    if let Some((_, _, vol)) = audio_input {
        args.extend(["-map".into(), "0:v:0".into(), "-map".into(), "1:a:0".into()]);
        if (*vol - 1.0).abs() > 1e-4 {
            args.extend(["-filter:a".into(), format!("volume={vol:.4}")]);
        }
        args.extend([
            "-c:a".into(),
            "aac".into(),
            "-b:a".into(),
            "192k".into(),
            "-shortest".into(),
        ]);
    }
    args.push(out_path.to_string_lossy().into_owned());
    args
}

pub fn export_video_async(
    engine: &mut GargantuaEngine,
    out_path: &Path,
    codec: &str,
    crf: u32,
    cq: u32,
) -> Result<ExportStats, String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
        }
    }

    let w = engine.width + (engine.width % 2);
    let h = engine.height + (engine.height % 2);
    let fps = engine.scene.comp.fps.max(1.0);
    let dur = engine.scene.comp.dur.max(0.01);
    let bit_depth = engine.scene.comp.bit_depth;
    let total_frames = ((dur * fps).round() as usize).max(1);
    let encoder = resolve_encoder(codec, bit_depth);

    let audio_input: Option<(PathBuf, f64, f32)> = if let Some(ref acfg) = engine.scene.audio {
        let p = match acfg.resolved_path {
            Some(ref rp) => rp.clone(),
            None => resolve_media_path(Path::new(&engine.scene.base_dir), &acfg.path)?,
        };
        Some((p, acfg.offset, acfg.volume))
    } else {
        None
    };

    let args = build_ffmpeg_args(
        out_path,
        w,
        h,
        fps,
        bit_depth,
        &encoder,
        crf,
        cq,
        audio_input.as_ref(),
    );

    let mut child = Command::new("ffmpeg")
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to spawn ffmpeg: {e}"))?;

    let mut stdin = child.stdin.take().ok_or("Failed to open ffmpeg stdin")?;
    let frame_bytes = engine.frame_bytes();

    // Bounded zero-allocation buffer ring overlapping 3-slot GPU staging & FFmpeg stdin writes
    let (tx_full, rx_full) = mpsc::sync_channel::<Vec<u8>>(RING_SLOTS);
    let (tx_free, rx_free) = mpsc::sync_channel::<Vec<u8>>(RING_SLOTS + 1);
    for _ in 0..=RING_SLOTS {
        tx_free.send(vec![0u8; frame_bytes]).ok();
    }

    let writer_handle = thread::spawn(move || -> Result<(), String> {
        while let Ok(buf) = rx_full.recv() {
            stdin
                .write_all(&buf)
                .map_err(|e| format!("ffmpeg stdin write error: {e}"))?;
            let _ = tx_free.send(buf);
        }
        drop(stdin);
        Ok(())
    });

    let t0 = Instant::now();
    let prime = total_frames.min(RING_SLOTS - 1);
    for i in 0..prime {
        engine.submit_frame(i % RING_SLOTS, (i as f32) / fps);
    }
    for i in prime..total_frames {
        engine.submit_frame(i % RING_SLOTS, (i as f32) / fps);
        let read_idx = i - prime;
        let mut buf = rx_free
            .recv()
            .map_err(|_| "Writer thread terminated unexpectedly".to_string())?;
        engine.read_slot_into(read_idx % RING_SLOTS, &mut buf);
        tx_full
            .send(buf)
            .map_err(|_| "Writer thread channel closed".to_string())?;
    }

    let start_tail = total_frames.saturating_sub(prime);
    for read_idx in start_tail..total_frames {
        let mut buf = rx_free
            .recv()
            .map_err(|_| "Writer thread terminated unexpectedly".to_string())?;
        engine.read_slot_into(read_idx % RING_SLOTS, &mut buf);
        tx_full
            .send(buf)
            .map_err(|_| "Writer thread channel closed".to_string())?;
    }
    drop(tx_full);

    let write_res = writer_handle
        .join()
        .map_err(|_| "Writer thread panicked".to_string())?;
    let output = child
        .wait_with_output()
        .map_err(|e| format!("ffmpeg wait failed: {e}"))?;
    write_res?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("ffmpeg exited with {}: {stderr}", output.status));
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let avg_ms = elapsed_ms / (total_frames as f64);
    Ok(ExportStats {
        frames: total_frames,
        encoder,
        elapsed_ms,
        avg_ms_per_frame: avg_ms,
        effective_fps: 1000.0 / avg_ms,
    })
}
