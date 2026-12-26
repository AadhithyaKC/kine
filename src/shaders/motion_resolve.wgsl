struct MotionAccumUniforms {
    width: u32,
    height: u32,
    clear_prev: u32,
    inv_n: f32,
};

@group(0) @binding(0) var<uniform> u: MotionAccumUniforms;
@group(0) @binding(1) var accum_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> dst_hdr: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }
    let idx = gid.y * u.width + gid.x;
    let sum = textureLoad(accum_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
    dst_hdr[idx] = sum * u.inv_n;
}
