use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BhUniforms {
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub bg_mode: u32,
    pub time: f32,
    pub mass: f32,
    pub spin: f32,
    pub disk_inner: f32,
    pub disk_outer: f32,
    pub tilt_rad: f32,
    pub cam_dist: f32,
    pub cam_orbit: f32,
    pub exposure: f32,
    pub rotation_speed: f32,
    pub accretion_temp: f32,
    pub doppler: u32,
    pub cam_pos: [f32; 4],   // xyz = world pos, w = fov_tan
    pub cam_fwd: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MotionAccumUniforms {
    pub width: u32,
    pub height: u32,
    pub clear_prev: u32,
    pub inv_n: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BloomUniforms {
    pub src_w: u32,
    pub src_h: u32,
    pub dst_w: u32,
    pub dst_h: u32,
    pub threshold: f32,
    pub pad0: f32,
    pub pad1: f32,
    pub pad2: f32,
    pub tint: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlurUniforms {
    pub width: u32,
    pub height: u32,
    pub dir_x: i32,
    pub dir_y: i32,
    pub radius: f32,
    pub anamorphic_streak: f32,
    pub pad1: f32,
    pub pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct AddUniforms {
    pub src_w: u32,
    pub src_h: u32,
    pub bloom_w: u32,
    pub bloom_h: u32,
    pub intensity: f32,
    pub pad0: f32,
    pub pad1: f32,
    pub pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct VignetteUniforms {
    pub width: u32,
    pub height: u32,
    pub amount: f32,
    pub softness: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GrainUniforms {
    pub width: u32,
    pub height: u32,
    pub amount: f32,
    pub seed: f32,
    pub grain_size: f32,
    pub mono: u32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct TonemapPackUniforms {
    pub width: u32,
    pub height: u32,
    pub mode: u32,
    pub exposure: f32,
    pub is_linear: u32,
    pub halation: f32,
    pub ca_strength: f32,
    pub pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LutUniforms {
    pub width: u32,
    pub height: u32,
    pub lut_size: u32,
    pub strength: f32,
    pub dom_min: [f32; 4],
    pub dom_max: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct OverlayUniforms {
    pub dst_w: u32,
    pub dst_h: u32,
    pub src_w: u32,
    pub src_h: u32,
    pub rect_x: i32,
    pub rect_y: i32,
    pub rect_w: u32,
    pub rect_h: u32,
    pub opacity: f32,
    pub pad0: f32,
    pub pad1: f32,
    pub pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CompositeUniforms {
    pub dst_w: u32,
    pub dst_h: u32,
    pub src_w: u32,
    pub src_h: u32,
    pub pos_x: f32,
    pub pos_y: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub rot_cos: f32,
    pub rot_sin: f32,
    pub anchor_x: f32,
    pub anchor_y: f32,
    pub opacity: f32,
    pub blend_mode: u32,
    pub is_srgb_u8: u32,
    pub hdr_gain: f32,
    pub override_rgba: [f32; 4],
    pub matte_mode: u32,
    pub matte_src_w: u32,
    pub matte_src_h: u32,
    pub matte_is_srgb_u8: u32,
    pub matte_pos_x: f32,
    pub matte_pos_y: f32,
    pub matte_scale_x: f32,
    pub matte_scale_y: f32,
    pub matte_rot_cos: f32,
    pub matte_rot_sin: f32,
    pub matte_anchor_x: f32,
    pub matte_anchor_y: f32,
    pub matte_opacity: f32,
    pub pad0: f32,
    pub pad1: f32,
    pub pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BufToTexUniforms {
    pub width: u32,
    pub height: u32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BloomMipUniforms {
    pub src_w: u32,
    pub src_h: u32,
    pub dst_w: u32,
    pub dst_h: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlitUniforms {
    pub src_w: u32,
    pub src_h: u32,
    pub dst_w: u32,
    pub dst_h: u32,
    pub is_srgb_surface: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
}
