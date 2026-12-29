use std::collections::{HashMap, HashSet};
use std::fmt::Write as FmtWrite;
use std::path::{Path, PathBuf};

use image::{ImageBuffer, Rgba};

use crate::compositor::{
    compute_fit_scale_and_crop, map_design_pos, BlendMode, CompositeLayer, CompositeSpace, Layer,
    MatteMode, TextAlign,
};
use crate::engine::GargantuaEngine;
use crate::export::{export_video_async, StreamingVideoEncoder};
use crate::media::resolve_media_path;
use crate::mrt::MrtSpec;
use crate::scene::{CompConfig, PostFxConfig, Scene};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AeVideoCodec {
    Hevc,
    Prores4444,
    PngSeq,
}

impl AeVideoCodec {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hevc" | "h265" | "hevc_nvenc" => Ok(Self::Hevc),
            "prores4444" | "prores" | "prores_ks" | "mov" => Ok(Self::Prores4444),
            "png-seq" | "png_seq" | "png" => Ok(Self::PngSeq),
            other => Err(format!(
                "Invalid --video-codec '{other}'; expected hevc, prores4444, or png-seq"
            )),
        }
    }
}

pub struct AeExportStats {
    pub jsx_path: PathBuf,
    pub layer_count: usize,
    pub asset_files: Vec<String>,
}

fn sanitize_filename(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            out.push(c);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "layer".to_string()
    } else {
        out
    }
}

fn escape_es3_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out
}

fn map_ae_font_name(font: &str) -> String {
    let low = font.trim().to_ascii_lowercase();
    match low.as_str() {
        "bahnschrift" => "Bahnschrift".to_string(),
        "segoeui" | "segoe ui" => "SegoeUI".to_string(),
        "segoeuib" | "segoeui-bold" | "segoe ui bold" => "SegoeUI-Bold".to_string(),
        "inter" => "Inter-Regular".to_string(),
        "inter-bold" => "Inter-Bold".to_string(),
        "consolas" | "consola" => "Consolas".to_string(),
        "arial" => "ArialMT".to_string(),
        "arial-bold" | "arialbd" => "Arial-BoldMT".to_string(),
        _ => font.trim().to_string(),
    }
}

fn map_ae_blend_mode(blend: BlendMode) -> &'static str {
    match blend {
        BlendMode::Normal => "BlendingMode.NORMAL",
        BlendMode::Add => "BlendingMode.ADD",
        BlendMode::Screen => "BlendingMode.SCREEN",
        BlendMode::Multiply => "BlendingMode.MULTIPLY",
    }
}

fn map_ae_track_matte(mode: MatteMode) -> &'static str {
    match mode {
        MatteMode::Alpha => "TrackMatteType.ALPHA",
        MatteMode::AlphaInv => "TrackMatteType.ALPHA_INVERTED",
        MatteMode::Luma => "TrackMatteType.LUMA",
        MatteMode::LumaInv => "TrackMatteType.LUMA_INVERTED",
        MatteMode::None => "TrackMatteType.NO_TRACK_MATTE",
    }
}

fn unique_asset_name(used: &mut HashSet<String>, desired: &str) -> String {
    if used.insert(desired.to_string()) {
        return desired.to_string();
    }
    let p = Path::new(desired);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("asset");
    let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
    for i in 2..1000 {
        let cand = if ext.is_empty() {
            format!("{stem}_{i}")
        } else {
            format!("{stem}_{i}.{ext}")
        };
        if used.insert(cand.clone()) {
            return cand;
        }
    }
    format!("{stem}_copy")
}

fn save_png_bytes(path: &Path, w: u32, h: u32, rgba: Vec<u8>) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
    }
    let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_raw(w, h, rgba).ok_or("RGBA buffer size mismatch")?;
    img.save(path).map_err(|e| format!("Failed to write PNG '{}': {e}", path.display()))
}

fn compute_tight_vector_box(
    base_dir: &Path,
    layer: &Layer,
    render_scale: f32,
) -> Result<(u32, u32, f32, f32), String> {
    match layer {
        Layer::Rect {
            width,
            height,
            stroke_width,
            ..
        } => {
            let pad = (stroke_width * 0.5 + 6.0).ceil();
            let w_des = width + 2.0 * pad;
            let h_des = height + 2.0 * pad;
            let mut pw = ((w_des * render_scale).ceil() as u32).max(16);
            let mut ph = ((h_des * render_scale).ceil() as u32).max(16);
            pw += pw % 2;
            ph += ph % 2;
            Ok((pw, ph, w_des, h_des))
        }
        Layer::Svg {
            path,
            width,
            height,
            ..
        } => {
            let trimmed = path.trim();
            let xml = if trimmed.starts_with('<') {
                trimmed.to_string()
            } else {
                let resolved = resolve_media_path(base_dir, trimmed)?;
                std::fs::read_to_string(&resolved)
                    .map_err(|e| format!("Failed to read SVG '{}': {e}", resolved.display()))?
            };
            let opt = vello_svg::usvg::Options::default();
            let tree = vello_svg::usvg::Tree::from_str(&xml, &opt)
                .map_err(|e| format!("Failed to parse SVG: {e}"))?;
            let sz = tree.size();
            let sw = sz.width().max(1.0);
            let sh = sz.height().max(1.0);
            let (tw, th) = match (*width, *height) {
                (Some(w), Some(h)) => (w.max(1.0), h.max(1.0)),
                (Some(w), None) => (w.max(1.0), (w * sh / sw).max(1.0)),
                (None, Some(h)) => ((h * sw / sh).max(1.0), h.max(1.0)),
                (None, None) => (sw, sh),
            };
            let w_des = tw + 12.0;
            let h_des = th + 12.0;
            let mut pw = ((w_des * render_scale).ceil() as u32).max(16);
            let mut ph = ((h_des * render_scale).ceil() as u32).max(16);
            pw += pw % 2;
            ph += ph % 2;
            Ok((pw, ph, w_des, h_des))
        }
        _ => Ok((256, 256, 256.0, 256.0)),
    }
}

fn render_static_vector_layer_png(
    base_dir: &Path,
    cl: &CompositeLayer,
    render_scale: f32,
    out_png: &Path,
) -> Result<(u32, u32), String> {
    let (pw, ph, _, _) = compute_tight_vector_box(base_dir, &cl.layer, render_scale)?;

    let mut iso_layer = CompositeLayer::new(cl.id.clone(), cl.layer.clone());
    iso_layer.space = CompositeSpace::Display;
    iso_layer.visible = true;
    iso_layer.anchor = [0.5, 0.5];
    iso_layer.blend = BlendMode::Normal;
    iso_layer.hdr_gain = 1.0;
    iso_layer.x = crate::anim::KeyframeTrack::static_val((pw as f32) * 0.5);
    iso_layer.y = crate::anim::KeyframeTrack::static_val((ph as f32) * 0.5);

    let iso_scene = Scene {
        base_dir: base_dir.to_string_lossy().into_owned(),
        comp: CompConfig {
            w: pw,
            h: ph,
            design_w: pw,
            design_h: ph,
            fps: 60.0,
            dur: 1.0,
            bg: "transparent".to_string(),
            tonemap: 0,
            exposure: 1.0,
            exposure_ev: 0.0,
            linear_color: false,
            seed: 0,
            bit_depth: 8,
            motion_blur_samples: 1,
            shutter_angle: 180.0,
            shader_scene: crate::scene::ShaderScene::BlackHole,
        },
        output_defaults: crate::scene::OutputDefaults::default(),
        black_hole: None,
        shader_config: None,
        camera: None,
        post_fx: PostFxConfig::default(),
        audio: None,
        audio_track: None,
        text_layers: Vec::new(),
        svg_layers: Vec::new(),
        composite_layers: vec![iso_layer],
        particles: None,
    };

    let mut engine = GargantuaEngine::from_scene(iso_scene);
    let rgba = engine.render_single(0.0);
    save_png_bytes(out_png, pw, ph, rgba)?;
    Ok((pw, ph))
}

#[derive(Clone)]
struct BakedTransform {
    is_static_pos: bool,
    pos_vals: Vec<[f32; 2]>,
    is_static_scale: bool,
    scale_vals: Vec<[f32; 2]>,
    is_static_rot: bool,
    rot_vals: Vec<f32>,
    is_static_op: bool,
    op_vals: Vec<f32>,
    times: Vec<f32>,
}

fn bake_layer_transforms(
    cl: &CompositeLayer,
    scene: &Scene,
    fit_scale: [f32; 2],
    total_frames: usize,
) -> BakedTransform {
    let fps = scene.comp.fps.max(1.0);
    let audio_track = scene.audio_track.as_ref();
    let audio_offset = scene.audio.as_ref().map(|a| a.offset).unwrap_or(0.0);

    let mut times = Vec::with_capacity(total_frames);
    let mut pos_vals = Vec::with_capacity(total_frames);
    let mut scale_vals = Vec::with_capacity(total_frames);
    let mut rot_vals = Vec::with_capacity(total_frames);
    let mut op_vals = Vec::with_capacity(total_frames);

    for i in 0..total_frames {
        let t = (i as f32) / fps;
        times.push(t);
        let (raw_pos, sc, rot_deg, op, _) = cl.eval_effective_props(t, audio_track, audio_offset);
        let (mapped_pos, _) = map_design_pos(
            &cl.layer,
            raw_pos,
            scene.comp.design_w,
            scene.comp.design_h,
            scene.comp.w,
            scene.comp.h,
        );
        pos_vals.push(mapped_pos);
        scale_vals.push([sc[0] * fit_scale[0] * 100.0, sc[1] * fit_scale[1] * 100.0]);
        rot_vals.push(rot_deg);
        let active = t >= cl.in_time && cl.out_time.map(|o| t <= o).unwrap_or(true);
        op_vals.push(if active { op * 100.0 } else { 0.0 });
    }

    let approx_eq_2 = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs() < 1e-3 && (a[1] - b[1]).abs() < 1e-3;
    let approx_eq_1 = |a: f32, b: f32| (a - b).abs() < 1e-3;

    let is_static_pos = pos_vals.windows(2).all(|w| approx_eq_2(w[0], w[1]));
    let is_static_scale = scale_vals.windows(2).all(|w| approx_eq_2(w[0], w[1]));
    let is_static_rot = rot_vals.windows(2).all(|w| approx_eq_1(w[0], w[1]));
    let is_static_op = op_vals.windows(2).all(|w| approx_eq_1(w[0], w[1]));

    BakedTransform {
        is_static_pos,
        pos_vals,
        is_static_scale,
        scale_vals,
        is_static_rot,
        rot_vals,
        is_static_op,
        op_vals,
        times,
    }
}

enum ExportedItemKind {
    Footage {
        rel_path: String,
        is_sequence: bool,
        src_w: u32,
        src_h: u32,
        start_time: f32,
        loop_count: u32,
        anchor: [f32; 2],
        blend: BlendMode,
        baked: BakedTransform,
    },
    Text {
        content: String,
        font: String,
        font_size: f32,
        color_rgb: [f32; 3],
        tracking: f32,
        align: TextAlign,
        anchor: [f32; 2],
        blend: BlendMode,
        baked: BakedTransform,
    },
}

struct ExportedAeLayer {
    id: String,
    visible: bool,
    matte: Option<(String, MatteMode)>,
    kind: ExportedItemKind,
}

fn emit_times_array(out: &mut String, times: &[f32]) {
    out.push('[');
    for (i, t) in times.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{t:.5}");
    }
    out.push(']');
}

fn emit_vec2_array(out: &mut String, vals: &[[f32; 2]]) {
    out.push('[');
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "[{:.3},{:.3}]", v[0], v[1]);
    }
    out.push(']');
}

fn emit_scalar_array(out: &mut String, vals: &[f32]) {
    out.push('[');
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v:.3}");
    }
    out.push(']');
}

/// Generates ES3 ExtendScript `import_to_ae.jsx` content from pre-exported layer descriptors.
fn build_es3_jsx(
    comp_name: &str,
    scene: &Scene,
    layers: &[ExportedAeLayer],
    audio_rel_path: Option<(&str, f64, f32)>,
) -> String {
    let mut js = String::with_capacity(8192);
    let _ = writeln!(js, "// Generated by kine-rs export-ae (strict ES3 ExtendScript)");
    let _ = writeln!(js, "(function () {{");
    let _ = writeln!(js, "    var scriptDir = File($.fileName).parent.fsName.replace(/\\\\/g, \"/\");");
    let _ = writeln!(js, "    function joinPath(a, b) {{ return a + \"/\" + b; }}");
    let _ = writeln!(js, "    var importedCount = 0;");
    let _ = writeln!(js, "    var fontFallbacks = [];");
    let _ = writeln!(js, "    var layersById = {{}};");
    let _ = writeln!(js, "    var matteBindings = [];");
    let _ = writeln!(js, "");
    let _ = writeln!(js, "    function importFootage(relPath, isSeq) {{");
    let _ = writeln!(js, "        var f = new File(joinPath(scriptDir, relPath));");
    let _ = writeln!(js, "        if (!f.exists) {{ throw new Error(\"Missing asset: \" + f.fsName); }}");
    let _ = writeln!(js, "        var io = new ImportOptions(f);");
    let _ = writeln!(js, "        if (isSeq) {{ io.sequence = true; }}");
    let _ = writeln!(js, "        var item = app.project.importFile(io);");
    let _ = writeln!(js, "        item.parentFolder = assetFolder;");
    let _ = writeln!(js, "        return item;");
    let _ = writeln!(js, "    }}");
    let _ = writeln!(js, "");
    let _ = writeln!(js, "    function applyTransforms(lyr, posStatic, posT, posV, scStatic, scT, scV, rotStatic, rotT, rotV, opStatic, opT, opV) {{");
    let _ = writeln!(js, "        var xf = lyr.property(\"Transform\");");
    let _ = writeln!(js, "        if (posStatic !== null) {{ xf.property(\"Position\").setValue(posStatic); }} else {{ xf.property(\"Position\").setValuesAtTimes(posT, posV); }}");
    let _ = writeln!(js, "        if (scStatic !== null) {{ xf.property(\"Scale\").setValue(scStatic); }} else {{ xf.property(\"Scale\").setValuesAtTimes(scT, scV); }}");
    let _ = writeln!(js, "        if (rotStatic !== null) {{ xf.property(\"Rotation\").setValue(rotStatic); }} else {{ xf.property(\"Rotation\").setValuesAtTimes(rotT, rotV); }}");
    let _ = writeln!(js, "        if (opStatic !== null) {{ xf.property(\"Opacity\").setValue(opStatic); }} else {{ xf.property(\"Opacity\").setValuesAtTimes(opT, opV); }}");
    let _ = writeln!(js, "    }}");
    let _ = writeln!(js, "");

    let _ = writeln!(js, "    app.beginUndoGroup(\"Import kine-rs: {}\");", escape_es3_string(comp_name));
    let _ = writeln!(js, "    try {{");
    let _ = writeln!(
        js,
        "        var comp = app.project.items.addComp(\"{}\", {}, {}, 1.0, {:.5}, {:.4});",
        escape_es3_string(comp_name),
        scene.comp.w,
        scene.comp.h,
        scene.comp.dur.max(0.01),
        scene.comp.fps.max(1.0)
    );
    let _ = writeln!(js, "        var assetFolder = app.project.items.addFolder(\"kine_assets\");");
    let _ = writeln!(js, "");

    for (idx, item) in layers.iter().enumerate() {
        let var_lyr = format!("lyr_{idx}");
        let var_item = format!("item_{idx}");
        let var_times = format!("times_{idx}");
        let _ = writeln!(js, "        // Layer {}: {}", idx, escape_es3_string(&item.id));
        match &item.kind {
            ExportedItemKind::Footage {
                rel_path,
                is_sequence,
                src_w,
                src_h,
                start_time,
                loop_count,
                anchor,
                blend,
                baked,
            } => {
                let _ = writeln!(
                    js,
                    "        var {var_item} = importFootage(\"{}\", {});",
                    escape_es3_string(rel_path),
                    if *is_sequence { "true" } else { "false" }
                );
                if *loop_count > 1 {
                    let _ = writeln!(
                        js,
                        "        try {{ {var_item}.mainSource.loop = {loop_count}; }} catch (e) {{}}"
                    );
                }
                let _ = writeln!(js, "        var {var_lyr} = comp.layers.add({var_item});");
                let _ = writeln!(js, "        {var_lyr}.name = \"{}\";", escape_es3_string(&item.id));
                if (*start_time).abs() > 1e-4 {
                    let _ = writeln!(js, "        {var_lyr}.startTime = {start_time:.5};");
                }
                let _ = writeln!(js, "        {var_lyr}.blendingMode = {};", map_ae_blend_mode(*blend));
                let _ = writeln!(
                    js,
                    "        {var_lyr}.property(\"Transform\").property(\"Anchor Point\").setValue([{:.3}, {:.3}]);",
                    anchor[0] * (*src_w as f32),
                    anchor[1] * (*src_h as f32)
                );
                emit_baked_transform_call(&mut js, &var_lyr, &var_times, baked);
            }
            ExportedItemKind::Text {
                content,
                font,
                font_size,
                color_rgb,
                tracking,
                align,
                anchor,
                blend,
                baked,
            } => {
                let _ = writeln!(
                    js,
                    "        var {var_lyr} = comp.layers.addText(\"{}\");",
                    escape_es3_string(content)
                );
                let _ = writeln!(js, "        {var_lyr}.name = \"{}\";", escape_es3_string(&item.id));
                let _ = writeln!(js, "        {var_lyr}.blendingMode = {};", map_ae_blend_mode(*blend));
                let _ = writeln!(js, "        (function () {{");
                let _ = writeln!(js, "            var tp = {var_lyr}.property(\"Source Text\");");
                let _ = writeln!(js, "            var td = tp.value;");
                let _ = writeln!(js, "            td.fontSize = {:.3};", font_size);
                let _ = writeln!(
                    js,
                    "            td.fillColor = [{:.5}, {:.5}, {:.5}];",
                    color_rgb[0], color_rgb[1], color_rgb[2]
                );
                let _ = writeln!(js, "            td.applyFill = true;");
                let _ = writeln!(js, "            td.applyStroke = false;");
                let _ = writeln!(js, "            td.tracking = {:.2};", tracking * 20.0);
                let just = match align {
                    TextAlign::Left => "ParagraphJustification.LEFT_JUSTIFY",
                    TextAlign::Right => "ParagraphJustification.RIGHT_JUSTIFY",
                    TextAlign::Center => "ParagraphJustification.CENTER_JUSTIFY",
                };
                let _ = writeln!(js, "            td.justification = {just};");
                let ae_font = map_ae_font_name(font);
                let _ = writeln!(js, "            try {{");
                let _ = writeln!(js, "                td.font = \"{}\";", escape_es3_string(&ae_font));
                let _ = writeln!(js, "            }} catch (e) {{");
                let _ = writeln!(
                    js,
                    "                fontFallbacks.push(\"{} ({})\");",
                    escape_es3_string(&item.id),
                    escape_es3_string(&ae_font)
                );
                let _ = writeln!(js, "            }}");
                let _ = writeln!(js, "            tp.setValue(td);");
                let _ = writeln!(js, "            var sr = {var_lyr}.sourceRectAtTime(0, false);");
                let _ = writeln!(
                    js,
                    "            {var_lyr}.property(\"Transform\").property(\"Anchor Point\").setValue([sr.left + {:.4} * sr.width, sr.top + {:.4} * sr.height]);",
                    anchor[0], anchor[1]
                );
                let _ = writeln!(js, "        }})();");
                emit_baked_transform_call(&mut js, &var_lyr, &var_times, baked);
            }
        }
        if !item.visible {
            let _ = writeln!(js, "        {var_lyr}.enabled = false;");
        }
        let _ = writeln!(
            js,
            "        layersById[\"{}\"] = {var_lyr};",
            escape_es3_string(&item.id)
        );
        if let Some((ref target_id, mode)) = item.matte {
            let _ = writeln!(
                js,
                "        matteBindings.push([\"{}\", \"{}\", {}]);",
                escape_es3_string(&item.id),
                escape_es3_string(target_id),
                map_ae_track_matte(mode)
            );
        }
        let _ = writeln!(js, "        importedCount += 1;");
        let _ = writeln!(js, "");
    }

    // Wire track mattes after all layers exist
    let _ = writeln!(js, "        for (var mb = 0; mb < matteBindings.length; mb++) {{");
    let _ = writeln!(js, "            var b = matteBindings[mb];");
    let _ = writeln!(js, "            var tLyr = layersById[b[0]];");
    let _ = writeln!(js, "            var mLyr = layersById[b[1]];");
    let _ = writeln!(js, "            if (tLyr && mLyr) {{");
    let _ = writeln!(js, "                mLyr.enabled = false;");
    let _ = writeln!(js, "                try {{");
    let _ = writeln!(js, "                    tLyr.setTrackMatte(mLyr, b[2]);");
    let _ = writeln!(js, "                }} catch (e) {{");
    let _ = writeln!(js, "                    mLyr.moveBefore(tLyr);");
    let _ = writeln!(js, "                    tLyr.trackMatteType = b[2];");
    let _ = writeln!(js, "                }}");
    let _ = writeln!(js, "            }}");
    let _ = writeln!(js, "        }}");

    if let Some((audio_rel, offset, vol)) = audio_rel_path {
        let _ = writeln!(js, "");
        let _ = writeln!(js, "        // Audio track");
        let _ = writeln!(
            js,
            "        var audioItem = importFootage(\"{}\", false);",
            escape_es3_string(audio_rel)
        );
        let _ = writeln!(js, "        var audioLyr = comp.layers.add(audioItem);");
        let _ = writeln!(js, "        audioLyr.startTime = {offset:.5};");
        if (vol - 1.0).abs() > 1e-4 {
            let db = if vol <= 1e-5 { -96.0 } else { 20.0 * vol.log10() };
            let _ = writeln!(
                js,
                "        audioLyr.property(\"Audio\").property(\"Audio Levels\").setValue([{db:.3}, {db:.3}]);"
            );
        }
        let _ = writeln!(js, "        importedCount += 1;");
    }

    let _ = writeln!(js, "");
    let _ = writeln!(js, "        comp.openInViewer();");
    let _ = writeln!(js, "        var msg = \"Imported \" + importedCount + \" kine-rs layer(s) into '\" + comp.name + \"'.\";");
    let _ = writeln!(js, "        if (fontFallbacks.length > 0) {{");
    let _ = writeln!(js, "            msg += \"\\nFont fallbacks: \" + fontFallbacks.join(\", \");");
    let _ = writeln!(js, "        }}");
    let _ = writeln!(js, "        $.writeln(msg);");
    let _ = writeln!(js, "        alert(msg);");
    let _ = writeln!(js, "    }} catch (err) {{");
    let _ = writeln!(js, "        alert(\"kine-rs AE import error: \" + err.toString());");
    let _ = writeln!(js, "    }} finally {{");
    let _ = writeln!(js, "        app.endUndoGroup();");
    let _ = writeln!(js, "    }}");
    let _ = writeln!(js, "}})();");
    js
}

fn emit_baked_transform_call(
    js: &mut String,
    var_lyr: &str,
    var_times: &str,
    baked: &BakedTransform,
) {
    let need_times = !baked.is_static_pos || !baked.is_static_scale || !baked.is_static_rot || !baked.is_static_op;
    if need_times {
        let _ = write!(js, "        var {var_times} = ");
        emit_times_array(js, &baked.times);
        js.push_str(";\n");
    }
    let _ = write!(js, "        applyTransforms({var_lyr}, ");
    if baked.is_static_pos {
        let p = baked.pos_vals.first().copied().unwrap_or([0.0, 0.0]);
        let _ = write!(js, "[{:.3},{:.3}], null, null, ", p[0], p[1]);
    } else {
        let _ = write!(js, "null, {var_times}, ");
        emit_vec2_array(js, &baked.pos_vals);
        js.push_str(", ");
    }

    if baked.is_static_scale {
        let s = baked.scale_vals.first().copied().unwrap_or([100.0, 100.0]);
        let _ = write!(js, "[{:.3},{:.3}], null, null, ", s[0], s[1]);
    } else {
        let _ = write!(js, "null, {var_times}, ");
        emit_vec2_array(js, &baked.scale_vals);
        js.push_str(", ");
    }

    if baked.is_static_rot {
        let r = baked.rot_vals.first().copied().unwrap_or(0.0);
        let _ = write!(js, "{:.3}, null, null, ", r);
    } else {
        let _ = write!(js, "null, {var_times}, ");
        emit_scalar_array(js, &baked.rot_vals);
        js.push_str(", ");
    }

    if baked.is_static_op {
        let o = baked.op_vals.first().copied().unwrap_or(100.0);
        let _ = write!(js, "{:.3}, null, null);\n", o);
    } else {
        let _ = write!(js, "null, {var_times}, ");
        emit_scalar_array(js, &baked.op_vals);
        js.push_str(");\n");
    }
}

const EMPTY_PASS_EPS: f32 = 0.002;

fn measure_max_alpha(buf: &[u8], bit_depth_10: bool) -> f32 {
    if bit_depth_10 {
        let mut max_a = 0u16;
        for px in buf.chunks_exact(8) {
            let a = u16::from_le_bytes([px[6], px[7]]);
            if a > max_a {
                max_a = a;
            }
        }
        (max_a as f32) / 65535.0
    } else {
        let mut max_a = 0u8;
        for px in buf.chunks_exact(4) {
            if px[3] > max_a {
                max_a = px[3];
            }
        }
        (max_a as f32) / 255.0
    }
}

fn measure_max_luma(buf: &[u8], bit_depth_10: bool) -> f32 {
    if bit_depth_10 {
        let mut max_w = 0u32;
        for px in buf.chunks_exact(8) {
            let r = u16::from_le_bytes([px[0], px[1]]) as u32;
            let g = u16::from_le_bytes([px[2], px[3]]) as u32;
            let b = u16::from_le_bytes([px[4], px[5]]) as u32;
            let w = 2126 * r + 7152 * g + 722 * b;
            if w > max_w {
                max_w = w;
            }
        }
        (max_w as f32) / (10000.0 * 65535.0)
    } else {
        let mut max_w = 0u32;
        for px in buf.chunks_exact(4) {
            let w = 2126 * (px[0] as u32) + 7152 * (px[1] as u32) + 722 * (px[2] as u32);
            if w > max_w {
                max_w = w;
            }
        }
        (max_w as f32) / (10000.0 * 255.0)
    }
}

struct MrtPassRefs<'a> {
    spec: &'a MrtSpec,
    bg_rel: &'a str,
    subj_rel: &'a str,
    emit_rel: &'a str,
    is_sequence: bool,
    max_subj_alpha: f32,
    max_emit_luma: f32,
}

fn build_mrt_ae_layers(
    w: u32,
    h: u32,
    passes: &MrtPassRefs<'_>,
) -> (Vec<ExportedAeLayer>, Vec<String>, [bool; 3]) {
    let static_one = BakedTransform {
        is_static_pos: true,
        pos_vals: vec![[(w as f32) * 0.5, (h as f32) * 0.5]],
        is_static_scale: true,
        scale_vals: vec![[100.0, 100.0]],
        is_static_rot: true,
        rot_vals: vec![0.0],
        is_static_op: true,
        op_vals: vec![100.0],
        times: vec![0.0],
    };

    let keep_subj = passes.max_subj_alpha > EMPTY_PASS_EPS;
    let keep_emit = passes.max_emit_luma > EMPTY_PASS_EPS;

    let mut layers = Vec::with_capacity(3);
    let mut kept_assets = Vec::with_capacity(3);

    let mut push_pass = |id: &str, rel: &str, blend: BlendMode| {
        kept_assets.push(rel.to_string());
        layers.push(ExportedAeLayer {
            id: id.to_string(),
            visible: true,
            matte: None,
            kind: ExportedItemKind::Footage {
                rel_path: rel.to_string(),
                is_sequence: passes.is_sequence,
                src_w: w,
                src_h: h,
                start_time: 0.0,
                loop_count: 1,
                anchor: [0.5, 0.5],
                blend,
                baked: static_one.clone(),
            },
        });
    };

    push_pass(&passes.spec.bg_name, passes.bg_rel, BlendMode::Normal);
    if keep_subj {
        push_pass(&passes.spec.subject_name, passes.subj_rel, BlendMode::Normal);
    }
    if keep_emit {
        push_pass(&passes.spec.emission_name, passes.emit_rel, BlendMode::Add);
    }
    (layers, kept_assets, [true, keep_subj, keep_emit])
}

pub fn export_after_effects(
    script_path: &Path,
    scene: &Scene,
    out_dir: &Path,
    video_codec: AeVideoCodec,
    split_passes: bool,
) -> Result<AeExportStats, String> {
    let assets_dir = out_dir.join("assets");
    std::fs::create_dir_all(&assets_dir)
        .map_err(|e| format!("Failed to create '{}': {e}", assets_dir.display()))?;

    let w = scene.comp.w + (scene.comp.w % 2);
    let h = scene.comp.h + (scene.comp.h % 2);
    let fps = scene.comp.fps.max(1.0);
    let dur = scene.comp.dur.max(0.01);
    let total_frames = ((dur * fps).round() as usize).max(1);
    let base_dir = Path::new(&scene.base_dir);
    let render_scale = ((w as f32) / (scene.comp.design_w.max(1) as f32))
        .min((h as f32) / (scene.comp.design_h.max(1) as f32));

    let mut used_assets = HashSet::new();
    let mut asset_files = Vec::new();
    let mut exported_layers: Vec<ExportedAeLayer> = Vec::new();

    let shader_layer_id = scene
        .composite_layers
        .iter()
        .find(|cl| cl.visible && matches!(cl.layer, Layer::Shader { .. }))
        .map(|cl| cl.id.clone())
        .unwrap_or_else(|| "bg_shader".to_string());
    let has_shader_bg = scene.black_hole.is_some()
        || scene.shader_config.is_some()
        || scene.composite_layers.is_empty()
        || scene
            .composite_layers
            .iter()
            .any(|cl| cl.visible && matches!(cl.layer, Layer::Shader { .. }));

    if has_shader_bg {
        let mut bg_scene = scene.clone();
        bg_scene.comp.w = w;
        bg_scene.comp.h = h;
        bg_scene.audio = None;
        bg_scene.audio_track = None;
        bg_scene.text_layers.clear();
        bg_scene.svg_layers.clear();
        bg_scene.composite_layers.retain(|cl| {
            cl.visible && matches!(cl.layer, Layer::Shader { .. })
        });
        bg_scene.comp.bit_depth = if video_codec == AeVideoCodec::PngSeq {
            8
        } else {
            10
        };

        let mut bg_engine = GargantuaEngine::from_scene(bg_scene);

        if split_passes && bg_engine.mrt_spec.supported {
            let spec = bg_engine.mrt_spec.clone();
            println!(
                "[kine-rs] MRT split enabled: bg='{}', subject='{}', emission='{}'",
                spec.bg_name, spec.subject_name, spec.emission_name
            );
            let bg_safe = sanitize_filename(&spec.bg_name);
            let subj_safe = sanitize_filename(&spec.subject_name);
            let emit_safe = sanitize_filename(&spec.emission_name);
            let bit_depth_10 = video_codec != AeVideoCodec::PngSeq;

            let mut bg_buf = Vec::new();
            let mut subj_buf = Vec::new();
            let mut emit_buf = Vec::new();
            let mut max_subj_alpha = 0.0f32;
            let mut max_emit_luma = 0.0f32;

            let (bg_rel, subj_rel, emit_rel, bg_fs, subj_fs, emit_fs, is_seq) =
                if video_codec == AeVideoCodec::PngSeq {
                    let bg_seq = format!("{bg_safe}_seq");
                    let subj_seq = format!("{subj_safe}_seq");
                    let emit_seq = format!("{emit_safe}_seq");
                    let bg_dir = assets_dir.join(&bg_seq);
                    let subj_dir = assets_dir.join(&subj_seq);
                    let emit_dir = assets_dir.join(&emit_seq);
                    for d in [&bg_dir, &subj_dir, &emit_dir] {
                        std::fs::create_dir_all(d)
                            .map_err(|e| format!("Failed to create PNG seq dir: {e}"))?;
                    }
                    for f in 0..total_frames {
                        let t = (f as f32) / fps;
                        bg_engine.render_mrt_frame(
                            t,
                            false,
                            &mut bg_buf,
                            &mut subj_buf,
                            &mut emit_buf,
                        )?;
                        max_subj_alpha =
                            max_subj_alpha.max(measure_max_alpha(&subj_buf, false));
                        max_emit_luma = max_emit_luma.max(measure_max_luma(&emit_buf, false));
                        let name = format!("frame_{f:05}.png");
                        save_png_bytes(&bg_dir.join(&name), w, h, bg_buf.clone())?;
                        save_png_bytes(&subj_dir.join(&name), w, h, subj_buf.clone())?;
                        save_png_bytes(&emit_dir.join(&name), w, h, emit_buf.clone())?;
                    }
                    (
                        format!("assets/{bg_seq}/frame_00000.png"),
                        format!("assets/{subj_seq}/frame_00000.png"),
                        format!("assets/{emit_seq}/frame_00000.png"),
                        bg_dir,
                        subj_dir,
                        emit_dir,
                        true,
                    )
                } else {
                    let opaque_codec = if video_codec == AeVideoCodec::Hevc {
                        "auto"
                    } else {
                        "prores4444"
                    };
                    let opaque_ext = if video_codec == AeVideoCodec::Hevc {
                        "mp4"
                    } else {
                        "mov"
                    };
                    let bg_fname =
                        unique_asset_name(&mut used_assets, &format!("{bg_safe}.{opaque_ext}"));
                    let subj_fname =
                        unique_asset_name(&mut used_assets, &format!("{subj_safe}.mov"));
                    let emit_fname =
                        unique_asset_name(&mut used_assets, &format!("{emit_safe}.{opaque_ext}"));
                    let bg_path = assets_dir.join(&bg_fname);
                    let subj_path = assets_dir.join(&subj_fname);
                    let emit_path = assets_dir.join(&emit_fname);

                    let mut enc_bg = StreamingVideoEncoder::spawn(
                        &bg_path,
                        w,
                        h,
                        fps,
                        10,
                        opaque_codec,
                        18,
                        20,
                    )?;
                    let mut enc_subj = StreamingVideoEncoder::spawn(
                        &subj_path,
                        w,
                        h,
                        fps,
                        10,
                        "prores4444",
                        18,
                        20,
                    )?;
                    let mut enc_emit = StreamingVideoEncoder::spawn(
                        &emit_path,
                        w,
                        h,
                        fps,
                        10,
                        opaque_codec,
                        18,
                        20,
                    )?;

                    for f in 0..total_frames {
                        let t = (f as f32) / fps;
                        bg_engine.render_mrt_frame(
                            t,
                            true,
                            &mut bg_buf,
                            &mut subj_buf,
                            &mut emit_buf,
                        )?;
                        max_subj_alpha = max_subj_alpha.max(measure_max_alpha(&subj_buf, true));
                        max_emit_luma = max_emit_luma.max(measure_max_luma(&emit_buf, true));
                        enc_bg.write_frame(&bg_buf)?;
                        enc_subj.write_frame(&subj_buf)?;
                        enc_emit.write_frame(&emit_buf)?;
                    }
                    enc_bg.finish()?;
                    enc_subj.finish()?;
                    enc_emit.finish()?;

                    (
                        format!("assets/{bg_fname}"),
                        format!("assets/{subj_fname}"),
                        format!("assets/{emit_fname}"),
                        bg_path,
                        subj_path,
                        emit_path,
                        false,
                    )
                };

            let pass_refs = MrtPassRefs {
                spec: &spec,
                bg_rel: &bg_rel,
                subj_rel: &subj_rel,
                emit_rel: &emit_rel,
                is_sequence: is_seq,
                max_subj_alpha,
                max_emit_luma,
            };
            let _ = bit_depth_10;
            let (mrt_layers, mrt_assets, kept) = build_mrt_ae_layers(w, h, &pass_refs);
            let _ = bg_fs;
            if !kept[1] {
                println!(
                    "[kine-rs] Pruned empty MRT pass '{}' (max alpha {:.4})",
                    spec.subject_name, max_subj_alpha
                );
                if is_seq {
                    let _ = std::fs::remove_dir_all(&subj_fs);
                } else {
                    let _ = std::fs::remove_file(&subj_fs);
                }
            }
            if !kept[2] {
                println!(
                    "[kine-rs] Pruned empty MRT pass '{}' (max luma {:.4})",
                    spec.emission_name, max_emit_luma
                );
                if is_seq {
                    let _ = std::fs::remove_dir_all(&emit_fs);
                } else {
                    let _ = std::fs::remove_file(&emit_fs);
                }
            }
            asset_files.extend(mrt_assets);
            exported_layers.extend(mrt_layers);
        } else {
            if split_passes && !bg_engine.mrt_spec.supported {
                println!(
                    "[kine-rs] Info: shader does not export fs_mrt; falling back to single-pass '{}' export.",
                    shader_layer_id
                );
            }
            let safe_bg = sanitize_filename(&shader_layer_id);
            let (rel_path, is_seq) = match video_codec {
                AeVideoCodec::Hevc => {
                    let fname = unique_asset_name(&mut used_assets, &format!("{safe_bg}.mp4"));
                    let out_vid = assets_dir.join(&fname);
                    let _ = export_video_async(&mut bg_engine, &out_vid, "hevc_nvenc", 18, 20)?;
                    asset_files.push(format!("assets/{fname}"));
                    (format!("assets/{fname}"), false)
                }
                AeVideoCodec::Prores4444 => {
                    let fname = unique_asset_name(&mut used_assets, &format!("{safe_bg}.mov"));
                    let out_vid = assets_dir.join(&fname);
                    let _ = export_video_async(&mut bg_engine, &out_vid, "prores4444", 18, 20)?;
                    asset_files.push(format!("assets/{fname}"));
                    (format!("assets/{fname}"), false)
                }
                AeVideoCodec::PngSeq => {
                    let seq_name = format!("{safe_bg}_seq");
                    let seq_dir = assets_dir.join(&seq_name);
                    std::fs::create_dir_all(&seq_dir)
                        .map_err(|e| format!("Failed to create PNG seq dir: {e}"))?;
                    for f in 0..total_frames {
                        let t = (f as f32) / fps;
                        let rgba = bg_engine.render_single(t);
                        let fpath = seq_dir.join(format!("frame_{f:05}.png"));
                        save_png_bytes(&fpath, w, h, rgba)?;
                    }
                    let seq_rel = format!("assets/{seq_name}/frame_00000.png");
                    asset_files.push(seq_rel.clone());
                    (seq_rel, true)
                }
            };

            let static_one = BakedTransform {
                is_static_pos: true,
                pos_vals: vec![[(w as f32) * 0.5, (h as f32) * 0.5]],
                is_static_scale: true,
                scale_vals: vec![[100.0, 100.0]],
                is_static_rot: true,
                rot_vals: vec![0.0],
                is_static_op: true,
                op_vals: vec![100.0],
                times: vec![0.0],
            };
            exported_layers.push(ExportedAeLayer {
                id: shader_layer_id,
                visible: true,
                matte: None,
                kind: ExportedItemKind::Footage {
                    rel_path,
                    is_sequence: is_seq,
                    src_w: w,
                    src_h: h,
                    start_time: 0.0,
                    loop_count: 1,
                    anchor: [0.5, 0.5],
                    blend: BlendMode::Normal,
                    baked: static_one,
                },
            });
        }
    }

    let mut copied_media: HashMap<PathBuf, String> = HashMap::new();
    for (idx, cl) in scene.composite_layers.iter().enumerate() {
        match &cl.layer {
            Layer::Shader { .. } => continue,
            Layer::Video {
                path,
                start_time,
                loop_playback,
                width,
                height,
                fit,
            } => {
                let src_path = resolve_media_path(base_dir, path)?;
                let canon = std::fs::canonicalize(&src_path).unwrap_or_else(|_| src_path.clone());
                let rel_name = if let Some(existing) = copied_media.get(&canon) {
                    existing.clone()
                } else {
                    let orig = src_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("video.mp4");
                    let uniq = unique_asset_name(&mut used_assets, orig);
                    let dst = assets_dir.join(&uniq);
                    std::fs::copy(&src_path, &dst).map_err(|e| {
                        format!("Failed to copy video '{}': {e}", src_path.display())
                    })?;
                    let rel = format!("assets/{uniq}");
                    asset_files.push(rel.clone());
                    copied_media.insert(canon, rel.clone());
                    rel
                };
                let meta = crate::video::probe_video(&src_path)?;
                let (fsx, fsy, _, _) = compute_fit_scale_and_crop(
                    meta.width,
                    meta.height,
                    *width,
                    *height,
                    *fit,
                    render_scale,
                    w,
                    h,
                );
                let loop_count = if *loop_playback && meta.duration > 0.05 {
                    ((dur as f64) / meta.duration).ceil().max(1.0) as u32
                } else {
                    1
                };
                let baked = bake_layer_transforms(cl, scene, [fsx, fsy], total_frames);
                exported_layers.push(ExportedAeLayer {
                    id: cl.id.clone(),
                    visible: cl.visible,
                    matte: cl.matte.clone(),
                    kind: ExportedItemKind::Footage {
                        rel_path: rel_name,
                        is_sequence: false,
                        src_w: meta.width,
                        src_h: meta.height,
                        start_time: *start_time,
                        loop_count,
                        anchor: cl.anchor,
                        blend: cl.blend,
                        baked,
                    },
                });
            }
            Layer::Image {
                path,
                width,
                height,
                fit,
            } => {
                let src_path = resolve_media_path(base_dir, path)?;
                let canon = std::fs::canonicalize(&src_path).unwrap_or_else(|_| src_path.clone());
                let rel_name = if let Some(existing) = copied_media.get(&canon) {
                    existing.clone()
                } else {
                    let orig = src_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("image.png");
                    let uniq = unique_asset_name(&mut used_assets, orig);
                    let dst = assets_dir.join(&uniq);
                    std::fs::copy(&src_path, &dst).map_err(|e| {
                        format!("Failed to copy image '{}': {e}", src_path.display())
                    })?;
                    let rel = format!("assets/{uniq}");
                    asset_files.push(rel.clone());
                    copied_media.insert(canon, rel.clone());
                    rel
                };
                let (iw, ih) = image::image_dimensions(&src_path)
                    .map_err(|e| format!("Failed to inspect image '{}': {e}", src_path.display()))?;
                let (fsx, fsy, _, _) = compute_fit_scale_and_crop(
                    iw,
                    ih,
                    *width,
                    *height,
                    *fit,
                    render_scale,
                    w,
                    h,
                );
                let baked = bake_layer_transforms(cl, scene, [fsx, fsy], total_frames);
                exported_layers.push(ExportedAeLayer {
                    id: cl.id.clone(),
                    visible: cl.visible,
                    matte: cl.matte.clone(),
                    kind: ExportedItemKind::Footage {
                        rel_path: rel_name,
                        is_sequence: false,
                        src_w: iw,
                        src_h: ih,
                        start_time: 0.0,
                        loop_count: 1,
                        anchor: cl.anchor,
                        blend: cl.blend,
                        baked,
                    },
                });
            }
            Layer::Text {
                content,
                font_size,
                color_rgba,
                tracking,
                line_height: _,
                align,
            } => {
                let baked = bake_layer_transforms(cl, scene, [1.0, 1.0], total_frames);
                exported_layers.push(ExportedAeLayer {
                    id: cl.id.clone(),
                    visible: cl.visible,
                    matte: cl.matte.clone(),
                    kind: ExportedItemKind::Text {
                        content: content.clone(),
                        font: cl.font.clone(),
                        font_size: font_size * render_scale,
                        color_rgb: [color_rgba[0], color_rgba[1], color_rgba[2]],
                        tracking: *tracking,
                        align: *align,
                        anchor: cl.anchor,
                        blend: cl.blend,
                        baked,
                    },
                });
            }
            Layer::Rect { .. } | Layer::Svg { .. } => {
                let safe_id = sanitize_filename(&cl.id);
                let desired = format!("layer_{idx:02}_{safe_id}.png");
                let fname = unique_asset_name(&mut used_assets, &desired);
                let out_png = assets_dir.join(&fname);
                let (pw, ph) = render_static_vector_layer_png(base_dir, cl, render_scale, &out_png)?;
                let rel = format!("assets/{fname}");
                asset_files.push(rel.clone());
                let baked = bake_layer_transforms(cl, scene, [1.0, 1.0], total_frames);
                exported_layers.push(ExportedAeLayer {
                    id: cl.id.clone(),
                    visible: cl.visible,
                    matte: cl.matte.clone(),
                    kind: ExportedItemKind::Footage {
                        rel_path: rel,
                        is_sequence: false,
                        src_w: pw,
                        src_h: ph,
                        start_time: 0.0,
                        loop_count: 1,
                        anchor: cl.anchor,
                        blend: cl.blend,
                        baked,
                    },
                });
            }
        }
    }

    let audio_info = if let Some(ref acfg) = scene.audio {
        let src_audio = match acfg.resolved_path {
            Some(ref rp) => rp.clone(),
            None => resolve_media_path(base_dir, &acfg.path)?,
        };
        let orig = src_audio
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("audio.wav");
        let uniq = unique_asset_name(&mut used_assets, orig);
        let dst = assets_dir.join(&uniq);
        std::fs::copy(&src_audio, &dst)
            .map_err(|e| format!("Failed to copy audio '{}': {e}", src_audio.display()))?;
        let rel = format!("assets/{uniq}");
        asset_files.push(rel.clone());
        Some((rel, acfg.offset, acfg.volume))
    } else {
        None
    };

    let comp_name = script_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("kine_comp");
    let audio_ref = audio_info
        .as_ref()
        .map(|(p, off, vol)| (p.as_str(), *off, *vol));
    let jsx_content = build_es3_jsx(comp_name, scene, &exported_layers, audio_ref);
    let jsx_path = out_dir.join("import_to_ae.jsx");
    std::fs::write(&jsx_path, jsx_content)
        .map_err(|e| format!("Failed to write '{}': {e}", jsx_path.display()))?;

    Ok(AeExportStats {
        jsx_path,
        layer_count: exported_layers.len() + if audio_info.is_some() { 1 } else { 0 },
        asset_files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_kinet;
    use std::collections::HashMap;

    fn assert_strict_es3_valid(js: &str) {
        assert!(!js.contains("let "), "ES3 violation: 'let ' found");
        assert!(!js.contains("const "), "ES3 violation: 'const ' found");
        assert!(!js.contains("=>"), "ES3 violation: arrow function '=>' found");
        assert!(!js.contains('`'), "ES3 violation: template literal backtick found");
        assert!(!js.contains(", ]") && !js.contains(",]"), "ES3 violation: trailing comma in array");
        assert!(!js.contains(", }") && !js.contains(",}"), "ES3 violation: trailing comma in object");

        // Balanced braces, parens, brackets
        let mut parens = 0i32;
        let mut braces = 0i32;
        let mut brackets = 0i32;
        let mut in_str = false;
        let mut escaped = false;
        for ch in js.chars() {
            if in_str {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_str = false;
                }
                continue;
            }
            match ch {
                '"' => in_str = true,
                '(' => parens += 1,
                ')' => parens -= 1,
                '{' => braces += 1,
                '}' => braces -= 1,
                '[' => brackets += 1,
                ']' => brackets -= 1,
                _ => {}
            }
            assert!(parens >= 0 && braces >= 0 && brackets >= 0, "Unmatched closing delimiter");
        }
        assert!(!in_str, "Unterminated string literal");
        assert_eq!(parens, 0, "Unbalanced parens");
        assert_eq!(braces, 0, "Unbalanced braces");
        assert_eq!(brackets, 0, "Unbalanced brackets");
    }

    #[test]
    fn ae_jsx_is_strict_es3_with_mattes_and_zorder() {
        let src = r##"
comp(w=1920, h=1080, fps=60, dur=1.0, tonemap="agx")
audio(path="track.wav", offset=0.25, volume=0.5)

layer("matte_box") {
    rect(width=400, height=100, radius=10, fill="#ffffff")
    pos(960, 540)
    animate("scale_x", from=0.2, to=1.0, t=0.0..0.5, ease="EaseOutExpo")
}

layer("hero_text") {
    text("HELLO AE", size=72, color="#f8fafc", font="bahnschrift", align="center")
    anchor("center")
    pos(960, 540)
    matte(target="matte_box", mode="alpha")
    animate("opacity", 0.0 -> 1.0, t=0.0..0.5, ease="EaseInOut")
}
"##;
        let mut sc = parse_kinet(src, &HashMap::new()).unwrap();
        sc.comp.w = 1080;
        sc.comp.h = 1920;
        let total_frames = 60;
        let baked_matte = bake_layer_transforms(&sc.composite_layers[0], &sc, [1.0, 1.0], total_frames);
        let baked_text = bake_layer_transforms(&sc.composite_layers[1], &sc, [1.0, 1.0], total_frames);

        // Coordinate conversion check: 960,540 in 1920x1080 -> 540,960 in 1080x1920 (scale=0.5625, off_y=656.25)
        assert!((baked_text.pos_vals[0][0] - 540.0).abs() < 1e-2);
        assert!((baked_text.pos_vals[0][1] - 960.0).abs() < 1e-2);
        assert!(!baked_text.is_static_op);
        assert!((baked_text.op_vals[0] - 0.0).abs() < 1e-2);
        assert!((baked_text.op_vals[59] - 100.0).abs() < 1e-2);
        assert!((baked_matte.scale_vals[0][0] - 20.0).abs() < 1e-2);

        let layers = vec![
            ExportedAeLayer {
                id: "bg_shader".to_string(),
                visible: true,
                matte: None,
                kind: ExportedItemKind::Footage {
                    rel_path: "assets/bg_shader.mp4".to_string(),
                    is_sequence: false,
                    src_w: 1080,
                    src_h: 1920,
                    start_time: 0.0,
                    loop_count: 1,
                    anchor: [0.5, 0.5],
                    blend: BlendMode::Normal,
                    baked: BakedTransform {
                        is_static_pos: true,
                        pos_vals: vec![[540.0, 960.0]],
                        is_static_scale: true,
                        scale_vals: vec![[100.0, 100.0]],
                        is_static_rot: true,
                        rot_vals: vec![0.0],
                        is_static_op: true,
                        op_vals: vec![100.0],
                        times: vec![0.0],
                    },
                },
            },
            ExportedAeLayer {
                id: "matte_box".to_string(),
                visible: false,
                matte: None,
                kind: ExportedItemKind::Footage {
                    rel_path: "assets/layer_00_matte_box.png".to_string(),
                    is_sequence: false,
                    src_w: 240,
                    src_h: 72,
                    start_time: 0.0,
                    loop_count: 1,
                    anchor: [0.5, 0.5],
                    blend: BlendMode::Normal,
                    baked: baked_matte,
                },
            },
            ExportedAeLayer {
                id: "hero_text".to_string(),
                visible: true,
                matte: Some(("matte_box".to_string(), MatteMode::Alpha)),
                kind: ExportedItemKind::Text {
                    content: "HELLO AE".to_string(),
                    font: "bahnschrift".to_string(),
                    font_size: 40.5,
                    color_rgb: [0.97, 0.98, 0.99],
                    tracking: 0.0,
                    align: TextAlign::Center,
                    anchor: [0.5, 0.5],
                    blend: BlendMode::Normal,
                    baked: baked_text,
                },
            },
        ];

        let js = build_es3_jsx("test_reel", &sc, &layers, Some(("assets/track.wav", 0.25, 0.5)));
        assert_strict_es3_valid(&js);
        assert!(js.contains("app.beginUndoGroup("));
        assert!(js.contains("app.endUndoGroup();"));
        assert!(js.contains("setValuesAtTimes"));
        assert!(js.contains("TrackMatteType.ALPHA"));
        assert!(js.contains("File($.fileName).parent.fsName"));
        assert!(js.contains("\"assets/bg_shader.mp4\""));
        assert!(js.contains("\"assets/track.wav\""));
        // Bottom-to-top Z-order: bg_shader added before matte_box, which is added before hero_text
        let pos_bg = js.find("layersById[\"bg_shader\"]").unwrap();
        let pos_matte = js.find("layersById[\"matte_box\"]").unwrap();
        let pos_hero = js.find("layersById[\"hero_text\"]").unwrap();
        assert!(pos_bg < pos_matte && pos_matte < pos_hero);
    }

    #[test]
    fn ae_jsx_mrt_split_passes_blend_zorder_and_pruning() {
        let src = r##"
comp(w=1080, h=1920, fps=60, dur=1.0, tonemap="agx")
"##;
        let sc = parse_kinet(src, &HashMap::new()).unwrap();
        let spec = MrtSpec {
            supported: true,
            bg_name: "sky_atmosphere".to_string(),
            subject_name: "ocean_surface".to_string(),
            emission_name: "sun_glare_godrays".to_string(),
        };

        // Case 1: All 3 passes active
        let (all_layers, all_assets, kept_all) = build_mrt_ae_layers(
            1080,
            1920,
            &MrtPassRefs {
                spec: &spec,
                bg_rel: "assets/sky_atmosphere.mp4",
                subj_rel: "assets/ocean_surface.mov",
                emit_rel: "assets/sun_glare_godrays.mp4",
                is_sequence: false,
                max_subj_alpha: 0.85,
                max_emit_luma: 0.65,
            },
        );
        assert_eq!(kept_all, [true, true, true]);
        assert_eq!(all_layers.len(), 3);
        assert_eq!(all_assets.len(), 3);

        let js_all = build_es3_jsx("mrt_full", &sc, &all_layers, None);
        assert_strict_es3_valid(&js_all);
        assert!(js_all.contains("blendingMode = BlendingMode.NORMAL"));
        assert!(js_all.contains("blendingMode = BlendingMode.ADD"));
        let p0 = js_all.find("layersById[\"sky_atmosphere\"]").unwrap();
        let p1 = js_all.find("layersById[\"ocean_surface\"]").unwrap();
        let p2 = js_all.find("layersById[\"sun_glare_godrays\"]").unwrap();
        assert!(p0 < p1 && p1 < p2);

        // Case 2: Empty emission pass pruned cleanly
        let (pruned_layers, pruned_assets, kept_pruned) = build_mrt_ae_layers(
            1080,
            1920,
            &MrtPassRefs {
                spec: &spec,
                bg_rel: "assets/sky_atmosphere.mp4",
                subj_rel: "assets/ocean_surface.mov",
                emit_rel: "assets/sun_glare_godrays.mp4",
                is_sequence: false,
                max_subj_alpha: 0.9,
                max_emit_luma: 0.0,
            },
        );
        assert_eq!(kept_pruned, [true, true, false]);
        assert_eq!(pruned_layers.len(), 2);
        assert_eq!(pruned_assets, vec!["assets/sky_atmosphere.mp4", "assets/ocean_surface.mov"]);
        let js_pruned = build_es3_jsx("mrt_pruned", &sc, &pruned_layers, None);
        assert_strict_es3_valid(&js_pruned);
        assert!(!js_pruned.contains("sun_glare_godrays"));
        assert!(!js_pruned.contains("BlendingMode.ADD"));
    }
}
