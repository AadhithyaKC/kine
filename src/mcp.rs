use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

use image::{ImageBuffer, Rgba};
use serde_json::{json, Value};

use crate::apply_cli_overrides;
use crate::diff::compare_png_files;
use crate::engine::GargantuaEngine;
use crate::parser::parse_kinet_file;

fn tool_schemas() -> Value {
    json!([
        {
            "name": "kine_check",
            "description": "Parse and validate a .kinet script in pure Rust and return composition metadata. Shader selection guide for eval / render-video / export-ae: use --scene ocean | monolith | black-hole only for those three pre-compiled demos; for any other visual concept, write a custom .wgsl shader matching BHUniforms (and optional @fragment fn fs_mrt for After Effects split-pass export) and load it via shader(path=\"...\").",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "script": { "type": "string", "description": "Path to .kinet script" },
                    "vars": { "type": "object", "description": "Optional template variable overrides" }
                },
                "required": ["script"]
            }
        },
        {
            "name": "kine_eval_frame",
            "description": "Render a single frame of a .kinet script to PNG on GPU and return output path + timing ms. Use this (or `kine-rs eval <script.kinet> --t <seconds> --out preview.png`) to visually verify before running full `render-video` or `export-ae`. Shader selection: use `--scene ocean | monolith | black-hole` only for those three built-in demos; write a custom .wgsl shader matching BHUniforms (with optional `@fragment fn fs_mrt` for After Effects split-pass export) for any other visual concept.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "script": { "type": "string" },
                    "t": { "type": "number", "default": 0.0 },
                    "res": { "type": "string" },
                    "out": { "type": "string" },
                    "vars": { "type": "object" }
                },
                "required": ["script"]
            }
        },
        {
            "name": "kine_diff",
            "description": "Compare two PNG images using pure-Rust windowed SSIM, PSNR, and pixel deltas.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ref": { "type": "string" },
                    "candidate": { "type": "string" },
                    "threshold_ssim": { "type": "number", "default": 0.98 }
                },
                "required": ["ref", "candidate"]
            }
        }
    ])
}

fn json_vars_to_map(v: Option<&Value>) -> HashMap<String, String> {
    let mut map = HashMap::new();
    if let Some(Value::Object(obj)) = v {
        for (k, val) in obj {
            let s = match val {
                Value::String(st) => st.clone(),
                other => other.to_string(),
            };
            map.insert(k.clone(), s);
        }
    }
    map
}

fn call_tool(name: &str, args: &Value) -> (Value, bool) {
    match name {
        "kine_check" => {
            let Some(script) = args.get("script").and_then(|v| v.as_str()) else {
                return (json!({"ok": false, "error": "Missing required argument 'script'"}), true);
            };
            let vars = json_vars_to_map(args.get("vars"));
            match parse_kinet_file(&PathBuf::from(script), &vars) {
                Ok(sc) => (
                    json!({
                        "ok": true,
                        "script": script,
                        "comp": { "w": sc.comp.w, "h": sc.comp.h, "fps": sc.comp.fps, "dur": sc.comp.dur },
                        "has_black_hole": sc.black_hole.is_some(),
                        "text_layers": sc.text_layers.len(),
                        "svg_layers": sc.svg_layers.len()
                    }),
                    false,
                ),
                Err(e) => (json!({"ok": false, "error": e}), true),
            }
        }
        "kine_eval_frame" => {
            let Some(script) = args.get("script").and_then(|v| v.as_str()) else {
                return (json!({"ok": false, "error": "Missing required argument 'script'"}), true);
            };
            let t = args.get("t").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            let res = args.get("res").and_then(|v| v.as_str());
            let vars = json_vars_to_map(args.get("vars"));
            let out_path = args
                .get("out")
                .and_then(|v| v.as_str())
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("kine_rs_mcp_frame.png"));

            let t0 = Instant::now();
            let parsed = match parse_kinet_file(&PathBuf::from(script), &vars) {
                Ok(s) => s,
                Err(e) => return (json!({"ok": false, "error": e}), true),
            };
            let scene = match apply_cli_overrides(parsed, res, None, None, false) {
                Ok(s) => s,
                Err(e) => return (json!({"ok": false, "error": e}), true),
            };
            let (w, h) = (scene.comp.w, scene.comp.h);
            let mut engine = GargantuaEngine::from_scene(scene);
            let rgba = engine.render_single(t);
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            let Some(img) = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(w, h, rgba) else {
                return (json!({"ok": false, "error": "RGBA buffer size mismatch"}), true);
            };
            if let Err(e) = img.save(&out_path) {
                return (json!({"ok": false, "error": format!("Failed to save PNG: {e}")}), true);
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            (
                json!({
                    "ok": true,
                    "frame_path": out_path.to_string_lossy(),
                    "width": w,
                    "height": h,
                    "adapter": engine.adapter_name,
                    "elapsed_ms": (elapsed_ms * 100.0).round() / 100.0
                }),
                false,
            )
        }
        "kine_diff" => {
            let Some(ref_p) = args.get("ref").and_then(|v| v.as_str()) else {
                return (json!({"ok": false, "error": "Missing 'ref'"}), true);
            };
            let Some(cand_p) = args.get("candidate").and_then(|v| v.as_str()) else {
                return (json!({"ok": false, "error": "Missing 'candidate'"}), true);
            };
            let thresh = args.get("threshold_ssim").and_then(|v| v.as_f64()).unwrap_or(0.98);
            match compare_png_files(&PathBuf::from(ref_p), &PathBuf::from(cand_p), thresh) {
                Ok(r) => (
                    json!({
                        "ok": r.ok,
                        "ssim": (r.ssim * 1_000_000.0).round() / 1_000_000.0,
                        "psnr": (r.psnr * 10_000.0).round() / 10_000.0,
                        "max_abs_diff": r.max_abs_diff,
                        "mean_abs_diff": (r.mean_abs_diff * 10_000.0).round() / 10_000.0
                    }),
                    !r.ok,
                ),
                Err(e) => (json!({"ok": false, "error": e}), true),
            }
        }
        _ => (json!({"ok": false, "error": format!("Unknown tool '{name}'")}), true),
    }
}

pub fn handle_rpc_request(req: &Value) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    if method == "initialize" {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "kine-rs", "version": "0.1.0" }
            }
        }));
    }
    if method == "notifications/initialized" || id.is_none() || id == Some(Value::Null) {
        return None;
    }
    if method == "ping" {
        return Some(json!({ "jsonrpc": "2.0", "id": id, "result": {} }));
    }
    if method == "tools/list" {
        return Some(json!({ "jsonrpc": "2.0", "id": id, "result": { "tools": tool_schemas() } }));
    }
    if method == "tools/call" {
        let tname = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let targs = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
        let (payload, is_err) = call_tool(tname, &targs);
        return Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "content": [{ "type": "text", "text": payload.to_string() }],
                "isError": is_err
            }
        }));
    }
    Some(json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": -32601, "message": format!("Method not found: {method}") }
    }))
}

pub fn serve_stdio() -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| format!("stdin read error: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let (raw, use_lsp) = if trimmed.to_ascii_lowercase().starts_with("content-length:") {
            let len: usize = trimmed
                .split_once(':')
                .and_then(|(_, v)| v.trim().parse().ok())
                .unwrap_or(0);
            loop {
                let mut hdr = String::new();
                let hn = reader.read_line(&mut hdr).map_err(|e| format!("stdin hdr error: {e}"))?;
                if hn == 0 || hdr.trim().is_empty() {
                    break;
                }
            }
            let mut buf = vec![0u8; len];
            reader.read_exact(&mut buf).map_err(|e| format!("stdin body error: {e}"))?;
            (String::from_utf8_lossy(&buf).into_owned(), true)
        } else {
            (trimmed.to_string(), false)
        };

        let resp = match serde_json::from_str::<Value>(&raw) {
            Ok(req) => handle_rpc_request(&req),
            Err(e) => Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32700, "message": format!("Parse error: {e}") }
            })),
        };

        if let Some(r) = resp {
            let body = r.to_string();
            if use_lsp {
                write!(writer, "Content-Length: {}\r\n\r\n{}", body.len(), body)
                    .map_err(|e| format!("stdout write error: {e}"))?;
            } else {
                writeln!(writer, "{body}").map_err(|e| format!("stdout write error: {e}"))?;
            }
            writer.flush().map_err(|e| format!("stdout flush error: {e}"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::handle_rpc_request;
    use serde_json::{json, Value};
    use std::path::Path;

    #[test]
    fn mcp_initialize_list_and_check_roundtrip() {
        let init_resp = handle_rpc_request(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"})).unwrap();
        assert_eq!(init_resp["result"]["serverInfo"]["name"], "kine-rs");

        let list_resp = handle_rpc_request(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})).unwrap();
        let tools = list_resp["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 3);

        let script = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("examples")
            .join("gargantua_black_hole.kinet");
        let check_resp = handle_rpc_request(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "kine_check",
                "arguments": { "script": script.to_string_lossy() }
            }
        }))
        .unwrap();
        let text = check_resp["result"]["content"][0]["text"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(text).unwrap();
        assert_eq!(parsed["ok"], true);
        assert_eq!(parsed["text_layers"], 2);
    }
}
