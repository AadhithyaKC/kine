use naga::{ScalarKind, ShaderStage, TypeInner, VectorSize};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MrtSpec {
    pub supported: bool,
    pub bg_name: String,
    pub subject_name: String,
    pub emission_name: String,
}

impl Default for MrtSpec {
    fn default() -> Self {
        Self {
            supported: false,
            bg_name: "bg_layer".to_string(),
            subject_name: "subject_layer".to_string(),
            emission_name: "emission_layer".to_string(),
        }
    }
}

fn parse_kine_mrt_header(src: &str) -> (String, String, String) {
    let mut bg = "bg_layer".to_string();
    let mut subject = "subject_layer".to_string();
    let mut emission = "emission_layer".to_string();

    for line in src.lines().take(24) {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("//") {
            let r = rest.trim();
            if let Some(kv_part) = r.strip_prefix("kine-mrt:") {
                for pair in kv_part.split(',') {
                    if let Some((k, v)) = pair.split_once('=') {
                        let key = k.trim().to_ascii_lowercase();
                        let val = v.trim();
                        if !val.is_empty() {
                            match key.as_str() {
                                "bg" => bg = val.to_string(),
                                "subject" => subject = val.to_string(),
                                "emission" => emission = val.to_string(),
                                _ => {}
                            }
                        }
                    }
                }
                break;
            }
        }
    }
    (bg, subject, emission)
}

fn is_vec4_f32(ty: &naga::Type) -> bool {
    matches!(
        ty.inner,
        TypeInner::Vector {
            size: VectorSize::Quad,
            scalar: naga::Scalar {
                kind: ScalarKind::Float,
                width: 4
            }
        }
    )
}

/// Inspects a WGSL shader source using `naga` to detect whether it exports a `@fragment fn fs_mrt`
/// returning a 3-field `vec4<f32>` struct (`@location(0)`, `@location(1)`, `@location(2)`),
/// and extracts optional `// kine-mrt: bg=..., subject=..., emission=...` metadata.
pub fn inspect_wgsl_mrt(src: &str) -> Result<MrtSpec, String> {
    let module = naga::front::wgsl::parse_str(src)
        .map_err(|e| format!("WGSL parse error: {}", e.emit_to_string(src)))?;

    let (bg_name, subject_name, emission_name) = parse_kine_mrt_header(src);

    let Some(ep) = module
        .entry_points
        .iter()
        .find(|ep| ep.stage == ShaderStage::Fragment && ep.name == "fs_mrt")
    else {
        return Ok(MrtSpec {
            supported: false,
            bg_name,
            subject_name,
            emission_name,
        });
    };

    let Some(ref result) = ep.function.result else {
        return Ok(MrtSpec {
            supported: false,
            bg_name,
            subject_name,
            emission_name,
        });
    };

    let ret_ty = &module.types[result.ty];
    let mut locs = [false; 3];
    if let TypeInner::Struct { ref members, .. } = ret_ty.inner {
        if members.len() == 3 {
            for m in members {
                if !is_vec4_f32(&module.types[m.ty]) {
                    continue;
                }
                if let Some(naga::Binding::Location { location, .. }) = m.binding {
                    if (location as usize) < 3 {
                        locs[location as usize] = true;
                    }
                }
            }
        }
    }

    let supported = locs == [true, true, true];
    Ok(MrtSpec {
        supported,
        bg_name,
        subject_name,
        emission_name,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_non_mrt_shader_and_falls_back() {
        let minimal = r#"
struct BHUniforms { width: u32, height: u32 };
@group(0) @binding(0) var<uniform> u: BHUniforms;
@group(0) @binding(1) var<storage, read_write> dst_buf: array<vec4<f32>>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }
    dst_buf[gid.y * u.width + gid.x] = vec4<f32>(0.2, 0.4, 0.8, 1.0);
}
"#;
        let spec = inspect_wgsl_mrt(minimal).expect("valid WGSL");
        assert!(!spec.supported);
        assert_eq!(spec.bg_name, "bg_layer");
        assert_eq!(spec.subject_name, "subject_layer");
        assert_eq!(spec.emission_name, "emission_layer");
    }

    #[test]
    fn parses_kine_mrt_header_and_detects_fs_mrt() {
        let custom_mrt = r#"
// kine-mrt: bg=sky_grad, subject=orb_body, emission=orb_glow
struct MrtOut {
    @location(0) bg: vec4<f32>,
    @location(1) subject: vec4<f32>,
    @location(2) emission: vec4<f32>,
};
@fragment
fn fs_mrt(@builtin(position) pos: vec4<f32>) -> MrtOut {
    var o: MrtOut;
    o.bg = vec4<f32>(0.1, 0.2, 0.3, 1.0);
    o.subject = vec4<f32>(0.8, 0.4, 0.2, 1.0);
    o.emission = vec4<f32>(0.0, 0.5, 1.0, 1.0);
    return o;
}
"#;
        let spec = inspect_wgsl_mrt(custom_mrt).expect("valid MRT WGSL");
        assert!(spec.supported);
        assert_eq!(spec.bg_name, "sky_grad");
        assert_eq!(spec.subject_name, "orb_body");
        assert_eq!(spec.emission_name, "orb_glow");
    }

    #[test]
    fn validates_all_builtin_scene_shaders_and_template_for_mrt() {
        let cases = [
            ("black_hole.wgsl", include_str!("shaders/black_hole.wgsl"), "bg_starfield", "singularity", "accretion_disk"),
            ("monolith.wgsl", include_str!("shaders/monolith.wgsl"), "bg_dunes", "monolith_body", "monolith_emission"),
            ("ocean.wgsl", include_str!("shaders/ocean.wgsl"), "sky_atmosphere", "ocean_surface", "sun_glare_godrays"),
            ("mrt_shader_template.wgsl", include_str!("../../examples/mrt_shader_template.wgsl"), "env_backdrop", "foreground_orb", "energy_glow"),
        ];
        for (name, src, bg, subj, emit) in cases {
            let spec = inspect_wgsl_mrt(src)
                .unwrap_or_else(|e| panic!("{name} failed naga inspection: {e}"));
            assert!(spec.supported, "{name} should support fs_mrt");
            assert_eq!(spec.bg_name, bg, "{name} bg_name");
            assert_eq!(spec.subject_name, subj, "{name} subject_name");
            assert_eq!(spec.emission_name, emit, "{name} emission_name");
        }
    }
}
