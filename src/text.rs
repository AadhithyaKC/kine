use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use fontdue::{Font, FontSettings};

use crate::scene::{parse_hex_rgba_f32, TextLayerMeta};

static SYSTEM_FONTS: OnceLock<Vec<(String, PathBuf)>> = OnceLock::new();

fn normalize_name(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn font_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(target_os = "windows")]
    {
        let win = std::env::var_os("WINDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        dirs.push(win.join("Fonts"));
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            dirs.push(PathBuf::from(local).join("Microsoft").join("Windows").join("Fonts"));
        }
    }
    #[cfg(target_os = "macos")]
    {
        dirs.push(PathBuf::from("/System/Library/Fonts"));
        dirs.push(PathBuf::from("/Library/Fonts"));
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        dirs.push(PathBuf::from("/usr/share/fonts"));
        dirs.push(PathBuf::from("/usr/local/share/fonts"));
    }
    dirs.into_iter().filter(|d| d.exists()).collect()
}

fn walk_fonts(dir: &Path, out: &mut HashMap<String, PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            walk_fonts(&p, out);
        } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
            let low = ext.to_ascii_lowercase();
            if matches!(low.as_str(), "ttf" | "otf" | "ttc") {
                if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                    out.entry(stem.to_string()).or_insert(p);
                }
            }
        }
    }
}

pub fn discover_system_fonts() -> &'static [(String, PathBuf)] {
    SYSTEM_FONTS.get_or_init(|| {
        let mut map = HashMap::new();
        for d in font_dirs() {
            walk_fonts(&d, &mut map);
        }
        let mut list: Vec<(String, PathBuf)> = map.into_iter().collect();
        list.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
        list
    })
}

pub fn resolve_font_path(font_name: &str) -> Option<PathBuf> {
    if !font_name.is_empty() {
        let direct = Path::new(font_name);
        if direct.is_file() {
            return Some(direct.to_path_buf());
        }
    }
    let fonts = discover_system_fonts();
    let target = normalize_name(font_name);
    if !target.is_empty() {
        if let Some((_, p)) = fonts.iter().find(|(s, _)| normalize_name(s) == target) {
            return Some(p.clone());
        }
        if let Some((_, p)) = fonts.iter().find(|(s, _)| normalize_name(s).contains(&target)) {
            return Some(p.clone());
        }
        let base = font_name.split('-').next().unwrap_or("").trim();
        let base_norm = normalize_name(base);
        if !base_norm.is_empty() {
            let want_bold = target.contains("bold");
            let cands: Vec<&(String, PathBuf)> = fonts
                .iter()
                .filter(|(s, _)| normalize_name(s).contains(&base_norm))
                .collect();
            if want_bold {
                if let Some((_, p)) = cands.iter().find(|(s, _)| {
                    let ns = normalize_name(s);
                    ns.contains("bold") || ns.ends_with("bd")
                }) {
                    return Some(p.clone());
                }
            }
            if let Some((_, p)) = cands.first() {
                return Some(p.clone());
            }
        }
    }

    for pref in ["segoeui", "arial", "calibri", "dejavusans", "liberationsans"] {
        if let Some((_, p)) = fonts.iter().find(|(s, _)| normalize_name(s) == pref) {
            return Some(p.clone());
        }
    }
    fonts.first().map(|(_, p)| p.clone())
}

pub struct FontCache {
    fonts: HashMap<String, Font>,
}

impl FontCache {
    pub fn new() -> Self {
        Self {
            fonts: HashMap::new(),
        }
    }

    pub fn get(&mut self, font_name: &str) -> Result<&Font, String> {
        if !self.fonts.contains_key(font_name) {
            let path = resolve_font_path(font_name)
                .ok_or_else(|| format!("No system fonts found for '{font_name}'"))?;
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("Failed to read font '{}': {e}", path.display()))?;
            let font = Font::from_bytes(bytes, FontSettings::default())
                .map_err(|e| format!("Failed to parse font '{}': {e}", path.display()))?;
            self.fonts.insert(font_name.to_string(), font);
        }
        Ok(self.fonts.get(font_name).unwrap())
    }
}

pub struct RasterizedOverlay {
    pub src_w: u32,
    pub src_h: u32,
    pub rect_x: i32,
    pub rect_y: i32,
    pub rect_w: u32,
    pub rect_h: u32,
    pub rgba_u8: Vec<u8>,
    pub cache_key: String,
}

pub fn anchor_offset(anchor: &str, w: f32, h: f32) -> (f32, f32) {
    match anchor {
        "top_left" => (0.0, 0.0),
        "top_center" => (w * 0.5, 0.0),
        "top_right" => (w, 0.0),
        "bottom_left" => (0.0, h),
        "bottom_center" => (w * 0.5, h),
        "bottom_right" => (w, h),
        _ => (w * 0.5, h * 0.5),
    }
}

pub fn rasterize_text_layer(
    layer: &TextLayerMeta,
    t: f32,
    render_scale: f32,
    font_cache: &mut FontCache,
) -> Result<RasterizedOverlay, String> {
    let font = font_cache.get(&layer.font)?;
    let ss = 2.0 * render_scale;
    let px_2x = (layer.size * ss).max(2.0);
    let ls_2x = layer.letter_spacing * ss;

    let chars: Vec<char> = layer.text.chars().collect();
    let unit_ops: Vec<f32> = match layer.stagger_by.as_deref() {
        Some("line") => {
            let op = layer.opacity.eval(t).clamp(0.0, 1.0);
            vec![op; chars.len()]
        }
        Some("word") => {
            let mut ops = Vec::with_capacity(chars.len());
            let mut word_idx = 0usize;
            let mut in_word = false;
            for &ch in &chars {
                if ch.is_whitespace() {
                    in_word = false;
                    ops.push(0.0);
                } else {
                    if !in_word {
                        in_word = true;
                        let op = layer.opacity.eval(t - (word_idx as f32) * layer.stagger_delay).clamp(0.0, 1.0);
                        word_idx += 1;
                        ops.push(op);
                    } else {
                        let op = *ops.last().unwrap_or(&1.0);
                        ops.push(op);
                    }
                }
            }
            ops
        }
        Some(_) => {
            chars
                .iter()
                .enumerate()
                .map(|(idx, _)| layer.opacity.eval(t - (idx as f32) * layer.stagger_delay).clamp(0.0, 1.0))
                .collect()
        }
        None => vec![layer.opacity.eval(t).clamp(0.0, 1.0); chars.len()],
    };

    // Layout horizontal positions and tight vertical bounds at 2x supersampled pixel resolution
    let line_metrics = font.horizontal_line_metrics(px_2x);
    let ascent = line_metrics.map(|m| m.ascent).unwrap_or(px_2x * 0.8);
    let descent = line_metrics.map(|m| -m.descent).unwrap_or(px_2x * 0.2);

    let mut glyphs = Vec::with_capacity(chars.len());
    let mut pen_x = 0.0f32;
    let mut max_right = 1.0f32;
    for (idx, &ch) in chars.iter().enumerate() {
        let (metrics, bitmap) = font.rasterize(ch, px_2x);
        let gx = pen_x + (metrics.xmin as f32);
        max_right = max_right.max(gx + metrics.width as f32);
        glyphs.push((metrics, bitmap, pen_x, unit_ops[idx]));
        pen_x += metrics.advance_width + if idx + 1 < chars.len() { ls_2x } else { 0.0 };
    }
    let total_w_2x = max_right.max(pen_x).max(1.0);
    let total_h_2x = (ascent + descent).max(layer.size * layer.line_height * ss).max(2.0);

    let pad = 8u32;
    let src_w = (total_w_2x.ceil() as u32 + pad * 2).max(4);
    let src_h = (total_h_2x.ceil() as u32 + pad * 2).max(4);
    let mut buf = vec![0u8; (src_w as usize) * (src_h as usize) * 4];

    let col = parse_hex_rgba_f32(&layer.color);
    let cr = (col[0] * 255.0).round().clamp(0.0, 255.0) as u8;
    let cg = (col[1] * 255.0).round().clamp(0.0, 255.0) as u8;
    let cb = (col[2] * 255.0).round().clamp(0.0, 255.0) as u8;
    let ca_base = col[3];

    let baseline_y = (pad as f32) + ascent;
    for (metrics, bitmap, gx_pen, op) in glyphs {
        if op <= 1e-4 || metrics.width == 0 || metrics.height == 0 {
            continue;
        }
        let x0 = (pad as f32 + gx_pen + metrics.xmin as f32).round() as i32;
        let y0 = (baseline_y - (metrics.height as f32) - (metrics.ymin as f32)).round() as i32;
        let alpha_mult = ca_base * op;

        for row in 0..metrics.height {
            let py = y0 + row as i32;
            if py < 0 || py >= src_h as i32 {
                continue;
            }
            for col_i in 0..metrics.width {
                let px = x0 + col_i as i32;
                if px < 0 || px >= src_w as i32 {
                    continue;
                }
                let cov = bitmap[row * metrics.width + col_i];
                if cov == 0 {
                    continue;
                }
                let a = ((cov as f32) * alpha_mult).round().clamp(0.0, 255.0) as u8;
                let off = ((py as usize) * (src_w as usize) + (px as usize)) * 4;
                if a > buf[off + 3] {
                    buf[off] = cr;
                    buf[off + 1] = cg;
                    buf[off + 2] = cb;
                    buf[off + 3] = a;
                }
            }
        }
    }

    // Destination rectangle at 1x render_scale coordinates
    let sx = layer.scale_x.eval(t).abs().max(0.01);
    let sy = layer.scale_y.eval(t).abs().max(0.01);
    let box_w_1x = total_w_2x / 2.0;
    let box_h_1x = total_h_2x / 2.0;
    let (ax, ay) = anchor_offset(&layer.anchor, box_w_1x / render_scale, box_h_1x / render_scale);

    let px_pos = layer.x.eval(t) * render_scale;
    let py_pos = layer.y.eval(t) * render_scale;
    let pad_1x = (pad as f32) * 0.5;
    let rect_x = (px_pos - (ax * render_scale + pad_1x) * sx).round() as i32;
    let rect_y = (py_pos - (ay * render_scale + pad_1x) * sy).round() as i32;
    let rect_w = (((src_w as f32) * 0.5) * sx).round().max(1.0) as u32;
    let rect_h = (((src_h as f32) * 0.5) * sy).round().max(1.0) as u32;

    let ops_sig: Vec<u16> = unit_ops.iter().map(|v| (v * 1000.0).round() as u16).collect();
    let cache_key = format!(
        "txt:{}:{}:{}:{:.2}:{:.2}:{:?}:{:.3}",
        layer.id, layer.text, layer.font, layer.size, layer.letter_spacing, ops_sig, render_scale
    );

    Ok(RasterizedOverlay {
        src_w,
        src_h,
        rect_x,
        rect_y,
        rect_w,
        rect_h,
        rgba_u8: buf,
        cache_key,
    })
}

#[cfg(test)]
mod tests {
    use super::{rasterize_text_layer, FontCache};
    use crate::scene::{EaseKind, ScalarTrack, TextLayerMeta};

    #[test]
    fn text_rasterizer_and_cache_key_stay_consistent() {
        let mut fc = FontCache::new();
        let meta = TextLayerMeta {
            id: "title".to_string(),
            text: "EVENT HORIZON".to_string(),
            size: 48.0,
            color: "#f8fafc".to_string(),
            font: "segoeuib".to_string(),
            align: "center".to_string(),
            letter_spacing: 6.0,
            anchor: "center".to_string(),
            x: ScalarTrack::static_val(960.0),
            y: ScalarTrack::static_val(130.0),
            scale_x: ScalarTrack::static_val(1.0),
            scale_y: ScalarTrack::static_val(1.0),
            opacity: ScalarTrack::transition(0.0, 1.0, 0.4, 1.4, EaseKind::OutCubic),
            stagger_by: Some("char".to_string()),
            stagger_delay: 0.04,
            max_width: None,
            line_height: 1.2,
        };
        let r1 = rasterize_text_layer(&meta, 2.2, 1.0, &mut fc).unwrap();
        let r2 = rasterize_text_layer(&meta, 2.5, 1.0, &mut fc).unwrap();
        assert_eq!(r1.cache_key, r2.cache_key);
        assert!(r1.rgba_u8.iter().skip(3).step_by(4).any(|&a| a > 128));
    }
}
