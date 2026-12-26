struct GrainUniforms {
    width: u32,
    height: u32,
    amount: f32,
    seed: f32,
    grain_size: f32,
    mono: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> u: GrainUniforms;
@group(0) @binding(1) var<storage, read> src_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<vec4<f32>>;

fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }
    let idx = gid.y * u.width + gid.x;
    let px = src_buf[idx];
    let cell = floor(vec2<f32>(f32(gid.x), f32(gid.y)) / max(1.0, u.grain_size));
    let n1 = hash12(cell + vec2<f32>(u.seed, u.seed * 0.37)) + hash12(cell + vec2<f32>(u.seed * 1.7, 19.3)) - 1.0;
    var g_rgb = vec3<f32>(n1);
    if (u.mono == 0u) {
        let n2 = hash12(cell + vec2<f32>(u.seed + 7.1, 3.7)) + hash12(cell + vec2<f32>(u.seed * 2.1, 41.3)) - 1.0;
        let n3 = hash12(cell + vec2<f32>(u.seed + 13.7, 11.9)) + hash12(cell + vec2<f32>(u.seed * 3.3, 73.1)) - 1.0;
        g_rgb = vec3<f32>(n1, n2, n3);
    }
    let a = clamp(px.a, 0.0, 1.0);
    dst_buf[idx] = vec4<f32>(max(px.rgb + g_rgb * (u.amount * 0.85 * a), vec3<f32>(0.0)), px.a);
}
