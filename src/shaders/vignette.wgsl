struct VignetteUniforms {
    width: u32,
    height: u32,
    amount: f32,
    softness: f32,
};

@group(0) @binding(0) var<uniform> u: VignetteUniforms;
@group(0) @binding(1) var<storage, read> src_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }
    let idx = gid.y * u.width + gid.x;
    let nx = (f32(gid.x) / max(1.0, f32(u.width - 1u))) * 2.0 - 1.0;
    let ny = (f32(gid.y) / max(1.0, f32(u.height - 1u))) * 2.0 - 1.0;
    let r = sqrt(nx * nx + ny * ny) / 1.41421356;
    let t = clamp((r - (1.0 - u.softness)) / max(u.softness, 1e-4), 0.0, 1.0);
    let vig = 1.0 - u.amount * pow(t, 1.6);
    let px = src_buf[idx];
    dst_buf[idx] = vec4<f32>(px.rgb * vig, px.a);
}
