struct BlurUniforms {
    width: u32,
    height: u32,
    dir_x: i32,
    dir_y: i32,
    radius: f32,
    anamorphic_streak: f32,
    pad1: f32,
    pad2: f32,
};

@group(0) @binding(0) var<uniform> u: BlurUniforms;
@group(0) @binding(1) var<storage, read> src_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<vec4<f32>>;

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    let is_bad = any(!(c == c)) || any(abs(c) > vec3<f32>(65000.0));
    return select(clamp(c, vec3<f32>(0.0), vec3<f32>(64.0)), vec3<f32>(0.0), is_bad);
}

// Strict 1-texel step (zero comb-aliasing); sigma <= 8.5 guarantees < 0.02 tail at ±24 px
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }
    let streak = select(0.0, max(0.0, u.anamorphic_streak), u.dir_x != 0);
    let sigma = clamp(u.radius * (0.30 + streak * 0.15), 0.5, 8.5);
    let half_k = min(24, i32(ceil(sigma * 2.75)));

    var acc = vec4<f32>(0.0);
    var wsum = 0.0;

    for (var k: i32 = -half_k; k <= half_k; k = k + 1) {
        let sx = clamp(i32(gid.x) + k * u.dir_x, 0, i32(u.width) - 1);
        let sy = clamp(i32(gid.y) + k * u.dir_y, 0, i32(u.height) - 1);
        let fk = f32(k) / sigma;
        let w_gauss = exp(-0.5 * fk * fk);
        let w_streak = select(0.0, exp(-abs(f32(k)) / max(1.0, sigma * 0.75)) * streak * 0.65, streak > 0.0);
        let w = w_gauss + w_streak;
        let tap = src_buf[u32(sy) * u.width + u32(sx)];
        let clean = vec4<f32>(sanitize_hdr(tap.rgb), clamp(tap.a, 0.0, 1.0));
        acc = acc + clean * w;
        wsum = wsum + w;
    }
    let gain = 1.0 + select(0.0, min(0.25, streak * 0.15), streak > 0.0);
    let res = (acc / max(wsum, 1e-5)) * gain;
    dst_buf[gid.y * u.width + gid.x] = vec4<f32>(sanitize_hdr(res.rgb), clamp(res.a, 0.0, 1.0));
}
