struct BloomUniforms {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    threshold: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
    tint: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: BloomUniforms;
@group(0) @binding(1) var<storage, read> src_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<vec4<f32>>;

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    let is_bad = any(!(c == c)) || any(abs(c) > vec3<f32>(65000.0));
    return select(clamp(c, vec3<f32>(0.0), vec3<f32>(64.0)), vec3<f32>(0.0), is_bad);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dst_w || gid.y >= u.dst_h) { return; }
    let sx = min(gid.x * 2u, u.src_w - 1u);
    let sy = min(gid.y * 2u, u.src_h - 1u);
    let sx1 = min(sx + 1u, u.src_w - 1u);
    let sy1 = min(sy + 1u, u.src_h - 1u);
    let t00 = src_buf[sy * u.src_w + sx];
    let t10 = src_buf[sy * u.src_w + sx1];
    let t01 = src_buf[sy1 * u.src_w + sx];
    let t11 = src_buf[sy1 * u.src_w + sx1];
    let rgb = 0.25 * (
        sanitize_hdr(t00.rgb) +
        sanitize_hdr(t10.rgb) +
        sanitize_hdr(t01.rgb) +
        sanitize_hdr(t11.rgb)
    );
    let a = clamp(0.25 * (t00.a + t10.a + t01.a + t11.a), 0.0, 1.0);
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let excess = max(0.0, luma - u.threshold) / max(luma, 1e-5);
    let out_rgb = sanitize_hdr(rgb * excess * u.tint.rgb);
    dst_buf[gid.y * u.dst_w + gid.x] = vec4<f32>(out_rgb, clamp(excess * a, 0.0, 1.0));
}
