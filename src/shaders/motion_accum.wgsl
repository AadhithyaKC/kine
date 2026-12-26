struct MotionAccumUniforms {
    width: u32,
    height: u32,
    clear_prev: u32,
    inv_n: f32,
};

@group(0) @binding(0) var<uniform> u: MotionAccumUniforms;
@group(0) @binding(1) var<storage, read> src_hdr: array<vec4<f32>>;
@group(0) @binding(2) var prev_accum: texture_2d<f32>;
@group(0) @binding(3) var next_accum: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }
    let idx = gid.y * u.width + gid.x;
    let cur = src_hdr[idx];
    var sum = cur;
    if (u.clear_prev == 0u) {
        let prev = textureLoad(prev_accum, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
        sum = prev + cur;
    }
    textureStore(next_accum, vec2<i32>(i32(gid.x), i32(gid.y)), sum);
}
