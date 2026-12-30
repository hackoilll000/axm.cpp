// AXM.cpp Phase 3 — Fused RMSNorm + RoPE (WGSL Compute Shader)
// Workgroup size: 128 threads with shared-memory sum-of-squares reduction.

struct Params {
    dim: u32,
    head_dim: u32,
    rope_dim: u32,
    pos: u32,
    eps: f32,
    freq_base: f32,
    weight_offset: f32,
    neox_mode: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> x_out: array<f32>;

var<workgroup> sh_ss: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var local_ss: f32 = 0.0;
    var i = tid;
    while (i < params.dim) {
        let v = x_in[i];
        local_ss = local_ss + v * v;
        i = i + 128u;
    }

    sh_ss[tid] = local_ss;
    workgroupBarrier();

    var stride: u32 = 64u;
    while (stride > 0u) {
        if (tid < stride) {
            sh_ss[tid] = sh_ss[tid] + sh_ss[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let inv_rms = inverseSqrt(sh_ss[0] / f32(params.dim) + params.eps);

    i = tid;
    while (i < params.dim) {
        x_out[i] = x_in[i] * inv_rms * (weight[i] + params.weight_offset);
        i = i + 128u;
    }
    workgroupBarrier();

    // Apply rotary positional embedding in-place per head pair
    if (params.rope_dim > 0u) {
        let n_heads = params.dim / params.head_dim;
        let half = params.rope_dim / 2u;
        let total_pairs = n_heads * half;
        var p = tid;
        while (p < total_pairs) {
            let h = p / half;
            let j = p % half;
            let base = h * params.head_dim;
            let exp_val = f32(2u * j) / f32(params.rope_dim);
            let freq = 1.0 / pow(params.freq_base, exp_val);
            let angle = f32(params.pos) * freq;
            let c = cos(angle);
            let s = sin(angle);
            if (params.neox_mode != 0u) {
                let x0 = x_out[base + j];
                let x1 = x_out[base + j + half];
                x_out[base + j] = x0 * c - x1 * s;
                x_out[base + j + half] = x0 * s + x1 * c;
            } else {
                let x0 = x_out[base + 2u * j];
                let x1 = x_out[base + 2u * j + 1u];
                x_out[base + 2u * j] = x0 * c - x1 * s;
                x_out[base + 2u * j + 1u] = x0 * s + x1 * c;
            }
            p = p + 128u;
        }
    }
}
