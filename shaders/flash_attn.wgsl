// AXM.cpp Phase 3 — Tiled FlashAttention with Online Softmax (WGSL Compute Shader)
// Tiles KV sequence in 16-token chunks matching AXM.cpp BLOCK_SIZE = 16 pages.
// Workgroup size: 128 threads, one workgroup per query head.

struct Params {
    seq_len: u32,
    head_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    scale: f32,
    softcap: f32,
    window_size: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q_buf: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> v_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> o_buf: array<f32>;

var<workgroup> sh_scores: array<f32, 16>;
var<workgroup> sh_red: array<f32, 128>;
var<workgroup> sh_m_new: f32;
var<workgroup> sh_alpha: f32;
var<workgroup> sh_l_sum: f32;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let h = wid.x;
    if (h >= params.n_heads) {
        return;
    }
    let tid = lid.x;
    let hd = params.head_dim;
    let kv_mul = params.n_heads / params.n_kv_heads;
    let kvh = h / kv_mul;
    let q_base = h * hd;
    let kv_stride = params.n_kv_heads * hd;

    var start_pos: u32 = 0u;
    if (params.window_size > 0u && params.seq_len > params.window_size) {
        start_pos = params.seq_len - params.window_size;
    }

    var o_acc: f32 = 0.0;
    var m_old: f32 = -1e30;
    if (tid == 0u) {
        sh_l_sum = 0.0;
    }
    workgroupBarrier();

    var tile_start = start_pos;
    var first_tile = true;
    while (tile_start < params.seq_len) {
        let tile_end = min(tile_start + 16u, params.seq_len);
        let tile_len = tile_end - tile_start;

        // Compute dot(Q, K) for each token in the 16-token tile
        for (var ti: u32 = 0u; ti < tile_len; ti = ti + 1u) {
            let pos = tile_start + ti;
            let k_base = pos * kv_stride + kvh * hd;
            var dot: f32 = 0.0;
            var d = tid;
            while (d < hd) {
                dot = dot + q_buf[q_base + d] * k_cache[k_base + d];
                d = d + 128u;
            }
            sh_red[tid] = dot;
            workgroupBarrier();

            var stride: u32 = 64u;
            while (stride > 0u) {
                if (tid < stride) {
                    sh_red[tid] = sh_red[tid] + sh_red[tid + stride];
                }
                workgroupBarrier();
                stride = stride >> 1u;
            }
            if (tid == 0u) {
                var sc = sh_red[0] * params.scale;
                if (params.softcap > 0.0) {
                    sc = tanh(sc / params.softcap) * params.softcap;
                }
                sh_scores[ti] = sc;
            }
            workgroupBarrier();
        }

        // Online running-max softmax update
        if (tid == 0u) {
            var m_tile: f32 = -1e30;
            for (var ti: u32 = 0u; ti < tile_len; ti = ti + 1u) {
                m_tile = max(m_tile, sh_scores[ti]);
            }
            let m_new = select(max(m_old, m_tile), m_tile, first_tile);
            let alpha = select(exp(m_old - m_new), 0.0, first_tile);
            sh_m_new = m_new;
            sh_alpha = alpha;
            var l_new = sh_l_sum * alpha;
            for (var ti: u32 = 0u; ti < tile_len; ti = ti + 1u) {
                let p = exp(sh_scores[ti] - m_new);
                sh_scores[ti] = p;
                l_new = l_new + p;
            }
            sh_l_sum = l_new;
        }
        workgroupBarrier();

        if (!first_tile) {
            o_acc = o_acc * sh_alpha;
        }
        if (tid < hd) {
            for (var ti: u32 = 0u; ti < tile_len; ti = ti + 1u) {
                let pos = tile_start + ti;
                let v_base = pos * kv_stride + kvh * hd;
                o_acc = o_acc + sh_scores[ti] * v_cache[v_base + tid];
            }
        }
        m_old = sh_m_new;
        first_tile = false;
        tile_start = tile_end;
        workgroupBarrier();
    }

    if (tid < hd && sh_l_sum > 0.0) {
        o_buf[q_base + tid] = o_acc / sh_l_sum;
    }
}
