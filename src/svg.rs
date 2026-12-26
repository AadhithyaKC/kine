use std::collections::HashMap;
use std::path::Path;

use tiny_skia::{Color, FillRule, LineCap, Paint, PathBuilder, Pixmap, Stroke, Transform};

use crate::scene::{parse_hex_rgba_f32, SvgLayerMeta};
use crate::text::{anchor_offset, RasterizedOverlay};

#[derive(Clone)]
struct SvgSubpath {
    pts: Vec<(f32, f32)>,
    closed: bool,
}

#[derive(Clone)]
struct SvgItem {
    subpaths: Vec<SvgSubpath>,
    fill: Option<[u8; 4]>,
    stroke: Option<[u8; 4]>,
    stroke_width: f32,
}

fn sample_cubic(p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), p3: (f32, f32)) -> Vec<(f32, f32)> {
    let steps = 20usize;
    (1..=steps)
        .map(|i| {
            let u = (i as f32) / (steps as f32);
            let inv = 1.0 - u;
            (
                inv.powi(3) * p0.0 + 3.0 * inv.powi(2) * u * p1.0 + 3.0 * inv * u * u * p2.0 + u.powi(3) * p3.0,
                inv.powi(3) * p0.1 + 3.0 * inv.powi(2) * u * p1.1 + 3.0 * inv * u * u * p2.1 + u.powi(3) * p3.1,
            )
        })
        .collect()
}

fn sample_quad(p0: (f32, f32), p1: (f32, f32), p2: (f32, f32)) -> Vec<(f32, f32)> {
    let steps = 16usize;
    (1..=steps)
        .map(|i| {
            let u = (i as f32) / (steps as f32);
            let inv = 1.0 - u;
            (
                inv * inv * p0.0 + 2.0 * inv * u * p1.0 + u * u * p2.0,
                inv * inv * p0.1 + 2.0 * inv * u * p1.1 + u * u * p2.1,
            )
        })
        .collect()
}

fn parse_path_tokens(d: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = d.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_alphabetic() {
            out.push(c.to_string());
            i += 1;
        } else if c.is_ascii_digit() || c == '-' || c == '+' || c == '.' {
            let mut s = String::new();
            s.push(c);
            i += 1;
            while i < chars.len() {
                let nc = chars[i];
                if nc.is_ascii_digit() || (nc == '.' && !s.contains('.')) {
                    s.push(nc);
                    i += 1;
                } else if (nc == 'e' || nc == 'E') && !s.contains(['e', 'E']) {
                    s.push(nc);
                    i += 1;
                    if i < chars.len() && (chars[i] == '-' || chars[i] == '+') {
                        s.push(chars[i]);
                        i += 1;
                    }
                } else {
                    break;
                }
            }
            out.push(s);
        } else {
            i += 1;
        }
    }
    out
}

fn parse_svg_path_d(d: &str) -> Vec<SvgSubpath> {
    let toks = parse_path_tokens(d);
    let mut subs = Vec::new();
    let mut cur: Vec<(f32, f32)> = Vec::new();
    let (mut cx, mut cy) = (0.0f32, 0.0f32);
    let (mut sx, mut sy) = (0.0f32, 0.0f32);
    let mut last_c: Option<(f32, f32)> = None;
    let mut last_q: Option<(f32, f32)> = None;
    let mut cmd = String::new();
    let mut i = 0usize;

    let next_f = |i: &mut usize| -> f32 {
        let v = toks.get(*i).and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0);
        *i += 1;
        v
    };

    while i < toks.len() {
        if toks[i].len() == 1 && toks[i].chars().next().unwrap().is_ascii_alphabetic() {
            cmd = toks[i].clone();
            i += 1;
            if cmd == "Z" || cmd == "z" {
                if !cur.is_empty() {
                    if *cur.last().unwrap() != (sx, sy) {
                        cur.push((sx, sy));
                    }
                    subs.push(SvgSubpath { pts: std::mem::take(&mut cur), closed: true });
                }
                cx = sx;
                cy = sy;
                last_c = None;
                last_q = None;
            }
            continue;
        }
        if cmd.is_empty() {
            i += 1;
            continue;
        }
        let rel = cmd.chars().next().unwrap().is_ascii_lowercase();
        match cmd.to_ascii_uppercase().as_str() {
            "M" => {
                if !cur.is_empty() {
                    subs.push(SvgSubpath { pts: std::mem::take(&mut cur), closed: false });
                }
                let (mut nx, mut ny) = (next_f(&mut i), next_f(&mut i));
                if rel {
                    nx += cx;
                    ny += cy;
                }
                cx = nx;
                cy = ny;
                sx = cx;
                sy = cy;
                cur.push((cx, cy));
                last_c = None;
                last_q = None;
                cmd = if rel { "l".to_string() } else { "L".to_string() };
            }
            "L" => {
                let (mut nx, mut ny) = (next_f(&mut i), next_f(&mut i));
                if rel {
                    nx += cx;
                    ny += cy;
                }
                cx = nx;
                cy = ny;
                cur.push((cx, cy));
                last_c = None;
                last_q = None;
            }
            "H" => {
                let mut nx = next_f(&mut i);
                if rel {
                    nx += cx;
                }
                cx = nx;
                cur.push((cx, cy));
                last_c = None;
                last_q = None;
            }
            "V" => {
                let mut ny = next_f(&mut i);
                if rel {
                    ny += cy;
                }
                cy = ny;
                cur.push((cx, cy));
                last_c = None;
                last_q = None;
            }
            "C" => {
                let (mut x1, mut y1, mut x2, mut y2, mut x3, mut y3) = (
                    next_f(&mut i), next_f(&mut i), next_f(&mut i),
                    next_f(&mut i), next_f(&mut i), next_f(&mut i),
                );
                if rel {
                    x1 += cx; y1 += cy; x2 += cx; y2 += cy; x3 += cx; y3 += cy;
                }
                cur.extend(sample_cubic((cx, cy), (x1, y1), (x2, y2), (x3, y3)));
                last_c = Some((x2, y2));
                last_q = None;
                cx = x3;
                cy = y3;
            }
            "S" => {
                let (mut x2, mut y2, mut x3, mut y3) = (
                    next_f(&mut i), next_f(&mut i), next_f(&mut i), next_f(&mut i),
                );
                if rel {
                    x2 += cx; y2 += cy; x3 += cx; y3 += cy;
                }
                let (x1, y1) = last_c.map(|c| (2.0 * cx - c.0, 2.0 * cy - c.1)).unwrap_or((cx, cy));
                cur.extend(sample_cubic((cx, cy), (x1, y1), (x2, y2), (x3, y3)));
                last_c = Some((x2, y2));
                last_q = None;
                cx = x3;
                cy = y3;
            }
            "Q" => {
                let (mut x1, mut y1, mut x2, mut y2) = (
                    next_f(&mut i), next_f(&mut i), next_f(&mut i), next_f(&mut i),
                );
                if rel {
                    x1 += cx; y1 += cy; x2 += cx; y2 += cy;
                }
                cur.extend(sample_quad((cx, cy), (x1, y1), (x2, y2)));
                last_q = Some((x1, y1));
                last_c = None;
                cx = x2;
                cy = y2;
            }
            "T" => {
                let (mut x2, mut y2) = (next_f(&mut i), next_f(&mut i));
                if rel {
                    x2 += cx; y2 += cy;
                }
                let (x1, y1) = last_q.map(|q| (2.0 * cx - q.0, 2.0 * cy - q.1)).unwrap_or((cx, cy));
                cur.extend(sample_quad((cx, cy), (x1, y1), (x2, y2)));
                last_q = Some((x1, y1));
                last_c = None;
                cx = x2;
                cy = y2;
            }
            _ => i += 1,
        }
    }
    if !cur.is_empty() {
        subs.push(SvgSubpath { pts: cur, closed: false });
    }
    subs
}

fn trim_pts(pts: &[(f32, f32)], start: f32, end: f32, offset: f32) -> Vec<(f32, f32)> {
    if pts.len() < 2 {
        return Vec::new();
    }
    let s = (start + offset).clamp(0.0, 1.0);
    let e = (end + offset).clamp(0.0, 1.0);
    if e <= s {
        return Vec::new();
    }
    let mut cum = Vec::with_capacity(pts.len());
    cum.push(0.0f32);
    let mut total = 0.0f32;
    for w in pts.windows(2) {
        total += ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt();
        cum.push(total);
    }
    if total <= 1e-6 {
        return Vec::new();
    }
    let d0 = s * total;
    let d1 = e * total;
    let mut out = Vec::new();
    for idx in 0..pts.len() - 1 {
        let a = cum[idx];
        let b = cum[idx + 1];
        if b < d0 || a > d1 {
            continue;
        }
        let seg_len = (b - a).max(1e-6);
        let u0 = ((d0 - a) / seg_len).clamp(0.0, 1.0);
        let u1 = ((d1 - a) / seg_len).clamp(0.0, 1.0);
        let p0 = (pts[idx].0 + (pts[idx + 1].0 - pts[idx].0) * u0, pts[idx].1 + (pts[idx + 1].1 - pts[idx].1) * u0);
        let p1 = (pts[idx].0 + (pts[idx + 1].0 - pts[idx].0) * u1, pts[idx].1 + (pts[idx + 1].1 - pts[idx].1) * u1);
        if out.is_empty() {
            out.push(p0);
        }
        out.push(p1);
    }
    out
}

fn parse_attr_map(tag_body: &str) -> HashMap<String, String> {
    let mut attrs = HashMap::new();
    let bytes = tag_body.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let k_start = i;
        while i < bytes.len() && bytes[i] != b'=' && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let key = tag_body[k_start..i].trim().to_ascii_lowercase();
        while i < bytes.len() && bytes[i] != b'=' {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        i += 1; // '='
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
            let q = bytes[i];
            i += 1;
            let v_start = i;
            while i < bytes.len() && bytes[i] != q {
                i += 1;
            }
            if !key.is_empty() {
                attrs.insert(key, tag_body[v_start..i].to_string());
            }
            if i < bytes.len() {
                i += 1;
            }
        }
    }
    attrs
}

fn parse_transform_mat(attr: Option<&str>) -> Transform {
    let Some(s) = attr else {
        return Transform::identity();
    };
    let mut t = Transform::identity();
    let mut rest = s;
    while let Some(op) = rest.find('(') {
        let name = rest[..op].trim().to_ascii_lowercase();
        let after = &rest[op + 1..];
        let Some(cl) = after.find(')') else { break; };
        let nums: Vec<f32> = after[..cl]
            .split([',', ' '])
            .filter_map(|p| p.trim().parse::<f32>().ok())
            .collect();
        let m = match name.as_str() {
            "translate" if !nums.is_empty() => Transform::from_translate(nums[0], *nums.get(1).unwrap_or(&0.0)),
            "scale" if !nums.is_empty() => Transform::from_scale(nums[0], *nums.get(1).unwrap_or(&nums[0])),
            "rotate" if !nums.is_empty() => Transform::from_rotate(nums[0]),
            _ => Transform::identity(),
        };
        t = t.pre_concat(m);
        rest = &after[cl + 1..];
    }
    t
}

fn parse_color_opt(raw: Option<&String>) -> Option<[u8; 4]> {
    let s = raw?.trim().to_ascii_lowercase();
    if s == "none" || s == "transparent" {
        return None;
    }
    let rgba = parse_hex_rgba_f32(&s);
    Some([
        (rgba[0] * 255.0).round() as u8,
        (rgba[1] * 255.0).round() as u8,
        (rgba[2] * 255.0).round() as u8,
        (rgba[3] * 255.0).round() as u8,
    ])
}

fn load_svg_items(
    xml: &str,
    scale: f32,
    stroke_override: Option<&str>,
    fill_override: Option<&str>,
) -> (Vec<SvgItem>, f32, f32) {
    let mut items = Vec::new();
    let mut mat_stack = vec![Transform::from_scale(scale, scale)];
    let fill_ovr = fill_override.and_then(|s| parse_color_opt(Some(&s.to_string())));
    let stroke_ovr = stroke_override.and_then(|s| parse_color_opt(Some(&s.to_string())));
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);

    let mut rest = xml;
    while let Some(lt) = rest.find('<') {
        let after = &rest[lt + 1..];
        let Some(gt) = after.find('>') else { break; };
        let tag_str = after[..gt].trim();
        rest = &after[gt + 1..];
        if tag_str.starts_with('?') || tag_str.starts_with('!') {
            continue;
        }
        if tag_str.starts_with('/') {
            let name = tag_str[1..].trim().to_ascii_lowercase();
            if (name == "g" || name == "svg") && mat_stack.len() > 1 {
                mat_stack.pop();
            }
            continue;
        }
        let self_closing = tag_str.ends_with('/');
        let clean = tag_str.trim_end_matches('/').trim();
        let mut sp = clean.splitn(2, char::is_whitespace);
        let tag = sp.next().unwrap_or("").to_ascii_lowercase();
        let attrs = parse_attr_map(sp.next().unwrap_or(""));
        let cur_mat = mat_stack.last().copied().unwrap().pre_concat(parse_transform_mat(attrs.get("transform").map(|s| s.as_str())));

        if tag == "g" || tag == "svg" {
            if !self_closing {
                mat_stack.push(cur_mat);
            }
            continue;
        }

        let mut subs = match tag.as_str() {
            "path" => attrs.get("d").map(|d| parse_svg_path_d(d)).unwrap_or_default(),
            "rect" => {
                let x = attrs.get("x").and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let y = attrs.get("y").and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let w: f32 = attrs.get("width").and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let h: f32 = attrs.get("height").and_then(|v| v.parse().ok()).unwrap_or(0.0);
                if w > 0.0 && h > 0.0 {
                    vec![SvgSubpath { pts: vec![(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)], closed: true }]
                } else { vec![] }
            }
            "circle" => {
                let cx = attrs.get("cx").and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let cy = attrs.get("cy").and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let r: f32 = attrs.get("r").and_then(|v| v.parse().ok()).unwrap_or(0.0);
                if r > 0.0 {
                    let mut pts: Vec<(f32, f32)> = (0..48).map(|k| {
                        let ang = (k as f32) * std::f32::consts::TAU / 48.0;
                        (cx + r * ang.cos(), cy + r * ang.sin())
                    }).collect();
                    pts.push(pts[0]);
                    vec![SvgSubpath { pts, closed: true }]
                } else { vec![] }
            }
            "line" => {
                let x1 = attrs.get("x1").and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let y1 = attrs.get("y1").and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let x2 = attrs.get("x2").and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let y2 = attrs.get("y2").and_then(|v| v.parse().ok()).unwrap_or(0.0);
                vec![SvgSubpath { pts: vec![(x1, y1), (x2, y2)], closed: false }]
            }
            _ => vec![],
        };
        if subs.is_empty() {
            continue;
        }
        for sp_item in &mut subs {
            for pt in &mut sp_item.pts {
                let mut p = tiny_skia::Point::from_xy(pt.0, pt.1);
                cur_mat.map_point(&mut p);
                pt.0 = p.x;
                pt.1 = p.y;
                min_x = min_x.min(pt.0);
                min_y = min_y.min(pt.1);
                max_x = max_x.max(pt.0);
                max_y = max_y.max(pt.1);
            }
        }
        let mut fill = parse_color_opt(attrs.get("fill"));
        if fill_ovr.is_some() && fill.is_some() {
            fill = fill_ovr;
        }
        let mut stroke = parse_color_opt(attrs.get("stroke"));
        let mut sw: f32 = attrs.get("stroke-width").and_then(|v| v.parse().ok()).unwrap_or(if stroke.is_some() { 1.0 } else { 0.0 });
        if let Some(sc) = stroke_ovr {
            stroke = Some(sc);
            sw = sw.max(2.0);
        }
        items.push(SvgItem {
            subpaths: subs,
            fill,
            stroke,
            stroke_width: sw * cur_mat.sx.abs().max(0.1),
        });
    }
    if min_x > max_x {
        return (items, 64.0, 64.0);
    }
    for it in &mut items {
        for sp_item in &mut it.subpaths {
            for pt in &mut sp_item.pts {
                pt.0 -= min_x;
                pt.1 -= min_y;
            }
        }
    }
    (items, (max_x - min_x).max(1.0), (max_y - min_y).max(1.0))
}

pub fn rasterize_svg_layer(
    layer: &SvgLayerMeta,
    base_dir: &Path,
    t: f32,
    render_scale: f32,
) -> Result<RasterizedOverlay, String> {
    let p = {
        let raw = Path::new(&layer.src);
        if raw.is_absolute() { raw.to_path_buf() } else { base_dir.join(raw) }
    };
    let xml = std::fs::read_to_string(&p)
        .map_err(|e| format!("Failed to read SVG '{}': {e}", p.display()))?;
    let (items, w_1x, h_1x) = load_svg_items(
        &xml,
        layer.scale * render_scale,
        layer.stroke_color.as_deref(),
        layer.fill_color.as_deref(),
    );

    let ss = 2.0f32;
    let pad = 8u32;
    let src_w = ((w_1x * ss).ceil() as u32 + pad * 2).max(4);
    let src_h = ((h_1x * ss).ceil() as u32 + pad * 2).max(4);
    let mut pixmap = Pixmap::new(src_w, src_h).ok_or("Failed to allocate tiny-skia pixmap")?;

    let t_start = layer.trim_start.eval(t);
    let t_end = layer.trim_end.eval(t);
    let t_off = layer.trim_offset.eval(t);
    let xform = Transform::from_translate(pad as f32, pad as f32).pre_scale(ss, ss);

    for item in &items {
        if let Some(fc) = item.fill {
            let mut pb = PathBuilder::new();
            for sp in &item.subpaths {
                if sp.closed && sp.pts.len() >= 3 {
                    pb.move_to(sp.pts[0].0, sp.pts[0].1);
                    for pt in &sp.pts[1..] {
                        pb.line_to(pt.0, pt.1);
                    }
                    pb.close();
                }
            }
            if let Some(path) = pb.finish() {
                let mut paint = Paint::default();
                paint.set_color(Color::from_rgba8(fc[0], fc[1], fc[2], fc[3]));
                paint.anti_alias = true;
                pixmap.fill_path(&path, &paint, FillRule::Winding, xform, None);
            }
        }
        if let Some(sc) = item.stroke {
            if item.stroke_width > 0.0 {
                let mut pb = PathBuilder::new();
                for sp in &item.subpaths {
                    let seg = trim_pts(&sp.pts, t_start, t_end, t_off);
                    if seg.len() >= 2 {
                        pb.move_to(seg[0].0, seg[0].1);
                        for pt in &seg[1..] {
                            pb.line_to(pt.0, pt.1);
                        }
                    }
                }
                if let Some(path) = pb.finish() {
                    let mut paint = Paint::default();
                    paint.set_color(Color::from_rgba8(sc[0], sc[1], sc[2], sc[3]));
                    paint.anti_alias = true;
                    let stroke = Stroke {
                        width: item.stroke_width,
                        line_cap: LineCap::Round,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, xform, None);
                }
            }
        }
    }

    // tiny-skia Pixmap stores premultiplied RGBA; unpremultiply to straight RGBA for composite_rect_u8
    let mut rgba_u8 = pixmap.take();
    for px in rgba_u8.chunks_exact_mut(4) {
        let a = px[3];
        if a > 0 && a < 255 {
            let af = (a as f32) / 255.0;
            px[0] = ((px[0] as f32 / af).round().clamp(0.0, 255.0)) as u8;
            px[1] = ((px[1] as f32 / af).round().clamp(0.0, 255.0)) as u8;
            px[2] = ((px[2] as f32 / af).round().clamp(0.0, 255.0)) as u8;
        }
    }

    let sx = layer.scale_x.eval(t).abs().max(0.01);
    let sy = layer.scale_y.eval(t).abs().max(0.01);
    let (ax, ay) = anchor_offset(&layer.anchor, w_1x / render_scale, h_1x / render_scale);
    let px_pos = layer.x.eval(t) * render_scale;
    let py_pos = layer.y.eval(t) * render_scale;
    let pad_1x = (pad as f32) * 0.5;
    let rect_x = (px_pos - (ax * render_scale + pad_1x) * sx).round() as i32;
    let rect_y = (py_pos - (ay * render_scale + pad_1x) * sy).round() as i32;
    let rect_w = (((src_w as f32) * 0.5) * sx).round().max(1.0) as u32;
    let rect_h = (((src_h as f32) * 0.5) * sy).round().max(1.0) as u32;

    let cache_key = format!(
        "svg:{}:{}:{:.3}:{:.3}:{:.3}:{:.3}",
        layer.id, layer.src, t_start, t_end, t_off, render_scale
    );

    Ok(RasterizedOverlay {
        src_w,
        src_h,
        rect_x,
        rect_y,
        rect_w,
        rect_h,
        rgba_u8,
        cache_key,
    })
}
