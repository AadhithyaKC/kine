struct LutUniforms {
    width: u32,
    height: u32,
    lut_size: u32,
    strength: f32,
    dom_min: vec4<f32>,
    dom_max: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: LutUniforms;
@group(0) @binding(1) var<storage, read> src_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> lut_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst_buf: array<vec4<f32>>;

fn sample_lut(r: u32, g: u32, b: u32, n: u32) -> vec3<f32> {
    return lut_buf[(b * n + g) * n + r].rgb;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }
    let idx = gid.y * u.width + gid.x;
    let px = src_buf[idx];
    let a = clamp(px.a, 0.0, 1.0);
    if (a <= 1e-6) {
        dst_buf[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }
    let rgb = max(px.rgb / a, vec3<f32>(0.0));
    let span = max(u.dom_max.xyz - u.dom_min.xyz, vec3<f32>(1e-5));
    let norm_rgb = clamp((rgb - u.dom_min.xyz) / span, vec3<f32>(0.0), vec3<f32>(1.0));
    let n = u.lut_size;
    let scaled = norm_rgb * f32(n - 1u);
    let idx0 = min(vec3<u32>(floor(scaled)), vec3<u32>(n - 2u));
    let f = scaled - vec3<f32>(idx0);
    let r0 = idx0.x;
    let g0 = idx0.y;
    let b0 = idx0.z;

    let c000 = sample_lut(r0, g0, b0, n);
    let c100 = sample_lut(r0 + 1u, g0, b0, n);
    let c010 = sample_lut(r0, g0 + 1u, b0, n);
    let c110 = sample_lut(r0 + 1u, g0 + 1u, b0, n);
    let c001 = sample_lut(r0, g0, b0 + 1u, n);
    let c101 = sample_lut(r0 + 1u, g0, b0 + 1u, n);
    let c011 = sample_lut(r0, g0 + 1u, b0 + 1u, n);
    let c111 = sample_lut(r0 + 1u, g0 + 1u, b0 + 1u, n);

    let c00 = mix(c000, c100, f.x);
    let c10 = mix(c010, c110, f.x);
    let c01 = mix(c001, c101, f.x);
    let c11 = mix(c011, c111, f.x);
    let c0 = mix(c00, c10, f.y);
    let c1 = mix(c01, c11, f.y);
    let mapped = mix(c0, c1, f.z);

    let blended = mix(rgb, mapped, clamp(u.strength, 0.0, 1.0));
    dst_buf[idx] = vec4<f32>(max(blended, vec3<f32>(0.0)) * a, a);
}
