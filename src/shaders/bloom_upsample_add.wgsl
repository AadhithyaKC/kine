struct AddUniforms {
    src_w: u32,
    src_h: u32,
    bloom_w: u32,
    bloom_h: u32,
    intensity: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
};

@group(0) @binding(0) var<uniform> u: AddUniforms;
@group(0) @binding(1) var<storage, read> base_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bloom_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst_buf: array<vec4<f32>>;

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    let is_bad = any(!(c == c)) || any(abs(c) > vec3<f32>(65000.0));
    return select(clamp(c, vec3<f32>(0.0), vec3<f32>(64.0)), vec3<f32>(0.0), is_bad);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.src_w || gid.y >= u.src_h) { return; }
    let fx = (f32(gid.x) / max(1.0, f32(u.src_w - 1u))) * f32(u.bloom_w - 1u);
    let fy = (f32(gid.y) / max(1.0, f32(u.src_h - 1u))) * f32(u.bloom_h - 1u);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, u.bloom_w - 1u);
    let y1 = min(y0 + 1u, u.bloom_h - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let b00 = bloom_buf[y0 * u.bloom_w + x0];
    let b10 = bloom_buf[y0 * u.bloom_w + x1];
    let b01 = bloom_buf[y1 * u.bloom_w + x0];
    let b11 = bloom_buf[y1 * u.bloom_w + x1];
    let bl_rgb = mix(
        mix(sanitize_hdr(b00.rgb), sanitize_hdr(b10.rgb), tx),
        mix(sanitize_hdr(b01.rgb), sanitize_hdr(b11.rgb), tx),
        ty
    ) * u.intensity;
    let bl_a = mix(mix(b00.a, b10.a, tx), mix(b01.a, b11.a, tx), ty) * u.intensity;
    let base = base_buf[gid.y * u.src_w + gid.x];
    let out_rgb = sanitize_hdr(sanitize_hdr(base.rgb) + bl_rgb);
    dst_buf[gid.y * u.src_w + gid.x] = vec4<f32>(out_rgb, clamp(base.a + bl_a * 0.5, 0.0, 1.0));
}
