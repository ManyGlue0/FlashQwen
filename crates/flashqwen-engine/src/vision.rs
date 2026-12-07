//! The image encoder: an mmproj GGUF holding a Qwen3-VL ViT (projector type `qwen3vl_merger`), and the image
//! preprocessing in front of it (decoding, the Qwen-VL "smart resize" to a multiple of 32 pixels, normalization).
//!
//! Pipeline (kernels/vision.cu): 16 x 16 patches (the Conv3D over two copies of a still image is one conv with the
//! two temporal kernels summed) -> + bias + the learned 48 x 48 position embedding resampled to the patch grid ->
//! 27 pre-LayerNorm blocks (attention over every patch with a 2D rope; GELU MLP) -> LayerNorm -> each 2 x 2 patches
//! concatenated -> Linear, GELU, Linear to the text model's width. One output row per merged token, in raster order
//! over a grid of (width / 32) x (height / 32).

use anyhow::{Context, Result, bail, ensure};
use flashqwen_core::{Model, codecs};
use flashqwen_core::gguf::Value;
use flashqwen_cuda::{Arg, DevBuf, Gpu};

use crate::ops::{self, Mat};

/// An RGB image, 8 bits per channel, rows top to bottom.
#[derive(Clone)]
pub struct Image {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}

/// Patches per MLP chunk: the hidden activations take MLP_ROWS x ff_pad values at a time.
const MLP_ROWS: usize = 1024;

/// Largest image accepted, in pixels (before the resize).
pub const MAX_IMAGE_PIXELS: u64 = 64 << 20;

/// Decode an image file's bytes (PNG, JPEG, WebP, GIF, BMP, PNM); alpha is dropped.
pub fn decode_image(bytes: &[u8]) -> Result<Image> {
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().context("reading the image")?;
    let (w, h) = reader.into_dimensions().context("reading the image size")?;
    ensure!(w > 0 && h > 0, "empty image");
    ensure!(w as u64 * h as u64 <= MAX_IMAGE_PIXELS, "image of {w} x {h} pixels (at most {} megapixels)", MAX_IMAGE_PIXELS >> 20);
    let img = image::load_from_memory(bytes).context("decoding the image")?.to_rgb8();
    let (w, h) = img.dimensions();
    Ok(Image { w: w as usize, h: h as usize, rgb: img.into_raw() })
}

/// An image ready for the encoder: `pix` [3][h][w] normalized, w and h multiples of 32.
#[derive(Clone)]
pub struct Prepared {
    pub w: usize,
    pub h: usize,
    pub pix: Vec<f32>,
    /// identifies the source image (its size and pixels) and the encoded size: equal hashes, equal embeddings
    pub hash: u64,
}

impl Prepared {
    /// The merged token grid (columns, rows).
    pub fn grid(&self) -> (usize, usize) {
        (self.w / 32, self.h / 32)
    }

    pub fn n_tokens(&self) -> usize {
        let (nx, ny) = self.grid();
        nx * ny
    }
}

/// Encoder shapes and preprocessing settings, from the mmproj metadata.
#[derive(Clone, Debug)]
pub struct VisionParams {
    pub d: usize,
    pub ff: usize,
    /// ff rounded up to 32 (the tensor-core matmul's K step): the MLP's hidden rows are padded with zeros
    pub ff_pad: usize,
    pub heads: usize,
    pub n_layer: usize,
    pub patch: usize,
    pub merge: usize,
    /// the position embedding grid's side
    pub side: usize,
    /// output width (the text model's embedding width)
    pub out: usize,
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// image token bounds: an image is resized to between min and max merged tokens
    pub min_tokens: usize,
    pub max_tokens: usize,
}

impl VisionParams {
    /// Resize and normalize an image for the encoder (within the token bounds).
    pub fn prepare(&self, img: &Image) -> Prepared {
        let p = self;
        let area = p.align() * p.align();
        let (w, h) = target_size(img.w, img.h, p.align(), p.min_tokens * area, p.max_tokens * area);
        let r = resize(img, w, h);
        let mut pix = vec![0f32; 3 * w * h];
        for (i, px) in r.rgb.chunks_exact(3).enumerate() {
            for c in 0..3 {
                pix[c * w * h + i] = (px[c] as f32 / 255.0 - p.mean[c]) / p.std[c];
            }
        }
        Prepared { w, h, pix, hash: image_hash(img, w, h) }
    }

    /// Pixels per merged token side (32).
    pub fn align(&self) -> usize {
        self.patch * self.merge
    }

    /// Device bytes the encoder's scratch takes at most for an image of `n_tokens` merged tokens: the largest of
    /// its phases (patch embedding; the blocks, the MLP over chunks of MLP_ROWS patches; the merger).
    pub fn scratch_bytes(&self, n_tokens: usize) -> usize {
        let n = n_tokens * self.merge * self.merge;
        let kp = 3 * self.patch * self.patch;
        let embed = n * (2 * kp + self.d);
        let blocks = n * 6 * self.d + MLP_ROWS.min(n) * self.ff_pad;
        let merger = n * 3 * self.d + n_tokens * self.out;
        4 * embed.max(blocks).max(merger)
    }
}

struct VLayer {
    ln1_w: u64,
    ln1_b: u64,
    qkv: Mat,
    qkv_b: u64,
    o: Mat,
    o_b: u64,
    ln2_w: u64,
    ln2_b: u64,
    up: Mat,
    up_b: u64,
    down: Mat,
    down_b: u64,
}

pub struct Vision {
    _bufs: Vec<DevBuf>,
    layers: Vec<VLayer>,
    patch: Mat,
    patch_b: u64,
    pos: u64,
    post_w: u64,
    post_b: u64,
    mm0: Mat,
    mm0_b: u64,
    mm2: Mat,
    mm2_b: u64,
    freq: u64,
    pub p: VisionParams,
    /// device bytes of the weights
    pub bytes: usize,
}

fn f32_tensor(model: &Model, name: &str) -> Result<Vec<f32>> {
    let t = model.require(name)?;
    ensure!(t.ty.id() == 0, "{name}: expected F32, found {}", t.ty.name());
    Ok(model.data(t).chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// round half to even at f32 precision, as llama.cpp's smart resize (Python's round)
fn round_even(x: f32) -> f32 {
    x.round_ties_even()
}

/// The Qwen-VL target size of a w x h image: each side a multiple of `align` near the original, scaled (keeping the
/// aspect ratio) into [min_px, max_px] pixels. As llama.cpp's calc_size_preserved_ratio (f32 arithmetic).
pub fn target_size(w: usize, h: usize, align: usize, min_px: usize, max_px: usize) -> (usize, usize) {
    let f = align as f32;
    let (wf, hf) = (w as f32, h as f32);
    let mut wb = (align).max((round_even(wf / f) as usize) * align);
    let mut hb = (align).max((round_even(hf / f) as usize) * align);
    if wb * hb > max_px {
        let beta = (hf * wf / max_px as f32).sqrt();
        hb = align.max(((hf / beta / f).floor() as usize) * align);
        wb = align.max(((wf / beta / f).floor() as usize) * align);
    } else if wb * hb < min_px {
        let beta = (min_px as f32 / (hf * wf)).sqrt();
        hb = ((hf * beta / f).ceil() as usize) * align;
        wb = ((wf * beta / f).ceil() as usize) * align;
    }
    (wb, hb)
}

/// Bicubic (a = -0.5) resampling coefficients of one axis, antialiased when shrinking (PIL's ImagingResample):
/// per output index the first source index and the normalized weights.
fn coeffs(src: usize, dst: usize) -> Vec<(usize, Vec<f32>)> {
    let cubic = |x: f64| {
        let a = -0.5;
        let x = x.abs();
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * a
        } else {
            0.0
        }
    };
    let scale = src as f64 / dst as f64;
    let fs = scale.max(1.0);
    let support = 2.0 * fs;
    (0..dst)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let lo = ((center - support + 0.5).floor().max(0.0)) as usize;
            let hi = ((center + support + 0.5).floor() as usize).min(src);
            let mut w: Vec<f64> = (lo..hi).map(|j| cubic((j as f64 - center + 0.5) / fs)).collect();
            let s: f64 = w.iter().sum();
            if s != 0.0 {
                w.iter_mut().for_each(|v| *v /= s);
            }
            (lo, w.into_iter().map(|v| v as f32).collect())
        })
        .collect()
}

/// Resize an RGB image to w x h (bicubic, rounded to 8 bits after each pass as PIL does).
pub fn resize(img: &Image, w: usize, h: usize) -> Image {
    if (img.w, img.h) == (w, h) {
        return img.clone();
    }
    let cx = coeffs(img.w, w);
    let mut tmp = vec![0u8; w * img.h * 3];
    for y in 0..img.h {
        let row = &img.rgb[y * img.w * 3..(y + 1) * img.w * 3];
        for (x, (lo, ws)) in cx.iter().enumerate() {
            for c in 0..3 {
                let v: f32 = ws.iter().enumerate().map(|(k, &wt)| wt * row[(lo + k) * 3 + c] as f32).sum();
                tmp[(y * w + x) * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    let cy = coeffs(img.h, h);
    let mut out = vec![0u8; w * h * 3];
    for (y, (lo, ws)) in cy.iter().enumerate() {
        for x in 0..w {
            for c in 0..3 {
                let v: f32 = ws.iter().enumerate().map(|(k, &wt)| wt * tmp[((lo + k) * w + x) * 3 + c] as f32).sum();
                out[(y * w + x) * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Image { w, h, rgb: out }
}

/// FNV-1a over the size and the pixels.
fn image_hash(img: &Image, w: usize, h: usize) -> u64 {
    let mut x: u64 = 0xcbf29ce484222325;
    let mut eat = |b: u8| {
        x ^= b as u64;
        x = x.wrapping_mul(0x100000001b3);
    };
    for v in [img.w, img.h, w, h] {
        v.to_le_bytes().into_iter().for_each(&mut eat);
    }
    img.rgb.iter().for_each(|&b| eat(b));
    x
}

impl Vision {
    /// Load the encoder of an mmproj GGUF. Image token bounds: `min_tokens` / `max_tokens` (0: 8 and 2116, the
    /// defaults llama.cpp takes for Qwen-VL).
    pub fn load(gpu: &Gpu, path: &str, min_tokens: usize, max_tokens: usize) -> Result<Self> {
        let model = Model::open(path).with_context(|| format!("opening the mmproj {path}"))?;
        let g = model.meta();
        let s = |k: &str| g.get(k).and_then(Value::as_str);
        let u = |k: &str| g.get(k).and_then(Value::as_u64).map(|v| v as usize).with_context(|| format!("{path}: no {k}"));
        ensure!(s("general.architecture") == Some("clip"), "{path} is not an mmproj (clip) GGUF");
        match s("clip.projector_type") {
            Some("qwen3vl_merger") => {}
            Some(t) => bail!("{path}: projector type {t} (FlashQwen runs qwen3vl_merger)"),
            None => bail!("{path}: no projector type"),
        }
        let deep = g.get("clip.vision.is_deepstack_layers").and_then(Value::as_arr).is_some_and(|a| a.iter().any(|v| v.as_u64() == Some(1)));
        ensure!(!deep, "{path}: deepstack layers (the Qwen4 text model has none)");
        let f3 = |k: &str| -> Result<[f32; 3]> {
            let a = g.get(k).and_then(Value::as_arr).with_context(|| format!("{path}: no {k}"))?;
            ensure!(a.len() == 3, "{k}: 3 values expected");
            Ok([0, 1, 2].map(|i| a[i].as_f64().unwrap_or(0.0) as f32))
        };
        let (d, ff, heads) = (u("clip.vision.embedding_length")?, u("clip.vision.feed_forward_length")?, u("clip.vision.attention.head_count")?);
        let patch = u("clip.vision.patch_size")?;
        let merge = u("clip.vision.spatial_merge_size").unwrap_or(2);
        ensure!(merge == 2, "spatial merge {merge} (2 expected)");
        ensure!(d % heads == 0 && [64, 72].contains(&(d / heads)), "vision head size {} (the kernels take 64 or 72)", d / heads);
        ensure!(d % 32 == 0, "vision width {d} is not a multiple of 32");
        let pos_t = model.require("v.position_embd.weight")?;
        let side = (pos_t.dims[1] as f64).sqrt() as usize;
        ensure!(side * side == pos_t.dims[1] as usize && pos_t.dims[0] as usize == d, "unexpected position embedding shape");
        let out = model.require("mm.2.weight")?.dims[1] as usize;
        let patch_area = (patch * merge) * (patch * merge);
        let min_px = g.get("clip.vision.image_min_pixels").and_then(Value::as_u64).map(|v| v as usize);
        let max_px = g.get("clip.vision.image_max_pixels").and_then(Value::as_u64).map(|v| v as usize);
        let max_tokens = if max_tokens > 0 { max_tokens } else { max_px.map_or(2116, |p| (p / patch_area).min(2116)) };
        let min_tokens = if min_tokens > 0 { min_tokens } else { min_px.map_or(8, |p| p / patch_area) }.min(max_tokens);
        let p = VisionParams {
            d,
            ff,
            ff_pad: ff.div_ceil(32) * 32,
            heads,
            n_layer: u("clip.vision.block_count")?,
            patch,
            merge,
            side,
            out,
            eps: g.get("clip.vision.attention.layer_norm_epsilon").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            mean: f3("clip.vision.image_mean")?,
            std: f3("clip.vision.image_std")?,
            min_tokens: min_tokens.max(1),
            max_tokens,
        };

        let mut bufs = Vec::new();
        let vecf = |name: &str, bufs: &mut Vec<DevBuf>| -> Result<u64> {
            let b = gpu.upload_f32(&f32_tensor(&model, name)?)?;
            let ptr = b.ptr;
            bufs.push(b);
            Ok(ptr)
        };
        let mat = |name: &str, bufs: &mut Vec<DevBuf>| -> Result<Mat> {
            let t = model.require(name)?.clone();
            ensure!(codecs::is_float(t.ty.id()) && t.dims[0] % 16 == 0, "{name}: format {} or width {} has no batched float matmul", t.ty.name(), t.dims[0]);
            let (b, m) = ops::upload_tensor(gpu, &model, &t)?;
            bufs.push(b);
            Ok(m)
        };
        // the two temporal kernels of the patch conv, summed (a still image is both frames)
        let pa = f32_tensor(&model, "v.patch_embd.weight")?;
        let pb = f32_tensor(&model, "v.patch_embd.weight.1")?;
        ensure!(pa.len() == d * 3 * patch * patch && pb.len() == pa.len(), "unexpected patch embedding shape");
        let pw: Vec<f32> = pa.iter().zip(&pb).map(|(a, b)| a + b).collect();
        let (pbuf, patch_m) = ops::upload_matrix(gpu, 0, 3 * patch * patch, flashqwen_cuda::as_bytes(&pw))?;
        bufs.push(pbuf);
        let patch_b = vecf("v.patch_embd.bias", &mut bufs)?;
        let pos = vecf("v.position_embd.weight", &mut bufs)?;
        let mut layers = Vec::with_capacity(p.n_layer);
        for l in 0..p.n_layer {
            let n = |s: &str| format!("v.blk.{l}.{s}");
            // ffn_down rows padded from ff to ff_pad values (zeros): the hidden activations are too
            let dt = model.require(&n("ffn_down.weight"))?.clone();
            ensure!(dt.ty.id() == 30 || dt.ty.id() == 0 || dt.ty.id() == 1, "{}: format {} (F32, F16 or BF16 expected)", dt.name, dt.ty.name());
            let es = if dt.ty.id() == 0 { 4 } else { 2 };
            let raw = model.data(&dt);
            let mut padded = vec![0u8; d * p.ff_pad * es];
            for r in 0..d {
                padded[r * p.ff_pad * es..(r * p.ff_pad + ff) * es].copy_from_slice(&raw[r * ff * es..(r + 1) * ff * es]);
            }
            let (db, down) = ops::upload_matrix(gpu, dt.ty.id(), p.ff_pad, &padded)?;
            bufs.push(db);
            layers.push(VLayer {
                ln1_w: vecf(&n("ln1.weight"), &mut bufs)?,
                ln1_b: vecf(&n("ln1.bias"), &mut bufs)?,
                qkv: mat(&n("attn_qkv.weight"), &mut bufs)?,
                qkv_b: vecf(&n("attn_qkv.bias"), &mut bufs)?,
                o: mat(&n("attn_out.weight"), &mut bufs)?,
                o_b: vecf(&n("attn_out.bias"), &mut bufs)?,
                ln2_w: vecf(&n("ln2.weight"), &mut bufs)?,
                ln2_b: vecf(&n("ln2.bias"), &mut bufs)?,
                up: mat(&n("ffn_up.weight"), &mut bufs)?,
                up_b: vecf(&n("ffn_up.bias"), &mut bufs)?,
                down,
                down_b: vecf(&n("ffn_down.bias"), &mut bufs)?,
            });
        }
        let post_w = vecf("v.post_ln.weight", &mut bufs)?;
        let post_b = vecf("v.post_ln.bias", &mut bufs)?;
        let mm0 = mat("mm.0.weight", &mut bufs)?;
        let mm0_b = vecf("mm.0.bias", &mut bufs)?;
        let mm2 = mat("mm.2.weight", &mut bufs)?;
        let mm2_b = vecf("mm.2.bias", &mut bufs)?;
        // the rope: hd / 2 rotated pairs, the first hd / 4 frequencies for the row, the rest for the column;
        // theta_scale = 10000^(-2 / (hd / 2)), as ggml's vision rope with n_dims = hd / 2
        let hd = d / heads;
        let ts = 10000f32.powf(-2.0 / (hd / 2) as f32);
        let freq: Vec<f32> = (0..hd / 4).map(|i| ts.powi(i as i32)).collect();
        let freq = gpu.upload_f32(&freq)?;
        let freq_p = freq.ptr;
        bufs.push(freq);
        let bytes = bufs.iter().map(|b| b.bytes).sum();
        Ok(Self { _bufs: bufs, layers, patch: patch_m, patch_b, pos, post_w, post_b, mm0, mm0_b, mm2, mm2_b, freq: freq_p, p, bytes })
    }

    /// Resize and normalize an image for the encoder (within the token bounds).
    pub fn prepare(&self, img: &Image) -> Prepared {
        self.p.prepare(img)
    }

    /// Encode a prepared image: [n_tokens][out] f32 on the device (queued on the GPU's stream).
    pub fn encode(&self, gpu: &Gpu, img: &Prepared) -> Result<DevBuf> {
        self.encode_to(gpu, img, usize::MAX)
    }

    /// `encode`, or with `stop` <= the layer count the patch rows [n][d] after `stop` blocks (a check against
    /// reference dumps).
    pub fn encode_to(&self, gpu: &Gpu, img: &Prepared, stop: usize) -> Result<DevBuf> {
        let p = &self.p;
        let (ps, d) = (p.patch, p.d);
        let (wp, hp) = (img.w / ps, img.h / ps);
        ensure!(img.w % p.align() == 0 && img.h % p.align() == 0 && img.pix.len() == 3 * img.w * img.h, "image not prepared");
        let n = wp * hp;
        let kp = 3 * ps * ps;
        let buf = |vals: usize| gpu.alloc(vals * 4);
        let launch = |name: &str, grid: (u32, u32), block: u32, args: &[Arg]| gpu.launch(name, grid, block, args);
        let rows = |cols: usize, t: usize| ((cols.div_ceil(256)) as u32, t as u32);
        let pix = gpu.upload_f32(&img.pix)?;
        let patches = buf(n * kp)?;
        launch("fq_vit_patch", (n as u32, 1), 256, &[(&pix).into(), Arg::I32(img.w as i32), Arg::I32(img.h as i32), Arg::I32(ps as i32), (&patches).into()])?;
        let x = buf(n * d)?;
        ops::mm_f(gpu, &self.patch, patches.ptr, kp, x.ptr, d, n, None)?;
        launch("fq_vit_pos", (n as u32, 1), 256, &[(&x).into(), Arg::Ptr(self.patch_b), Arg::Ptr(self.pos), Arg::I32(p.side as i32), Arg::I32(hp as i32), Arg::I32(wp as i32), Arg::I32(d as i32)])?;
        // (device frees are ordered on the stream: queued kernels finish with a buffer before it is reused)
        drop((pix, patches));
        let hb = buf(n * d)?;
        let qkv = buf(n * 3 * d)?;
        let att = buf(n * d)?;
        let up = buf(MLP_ROWS.min(n) * p.ff_pad)?;
        let ln = |src: u64, w: u64, b: u64, dst: u64, rows_: usize, width: usize| {
            launch("fq_layernorm", (rows_ as u32, 1), 256, &[Arg::Ptr(src), Arg::Ptr(w), Arg::Ptr(b), Arg::Ptr(dst), Arg::I32(width as i32), Arg::F32(p.eps)])
        };
        // out = act(y + b) (+ res), rows ld apart
        let bias = |y: u64, ld: usize, cols: usize, t: usize, b: u64, act: i32, res: u64, out: u64| {
            launch("fq_vit_bias", rows(cols, t), 256, &[Arg::Ptr(y), Arg::I32(ld as i32), Arg::I32(cols as i32), Arg::Ptr(b), Arg::I32(act), Arg::Ptr(res), Arg::Ptr(out)])
        };
        let hd = d / p.heads;
        let attn = format!("fq_vit_attn_{hd}");
        for (li, l) in self.layers.iter().enumerate() {
            if li == stop {
                gpu.sync()?;
                return Ok(x);
            }
            ln(x.ptr, l.ln1_w, l.ln1_b, hb.ptr, n, d)?;
            ops::mm_f(gpu, &l.qkv, hb.ptr, d, qkv.ptr, 3 * d, n, None)?;
            launch("fq_vit_qkv", (n as u32, 1), 256, &[(&qkv).into(), Arg::Ptr(l.qkv_b), Arg::I32(d as i32), Arg::I32(hd as i32), Arg::I32(wp as i32), Arg::Ptr(self.freq)])?;
            launch(&attn, (n.div_ceil(128) as u32, p.heads as u32), 128, &[(&qkv).into(), (&att).into(), Arg::I32(n as i32), Arg::I32(d as i32), Arg::F32(1.0 / (hd as f32).sqrt())])?;
            ops::mm_f(gpu, &l.o, att.ptr, d, hb.ptr, d, n, None)?;
            bias(hb.ptr, d, d, n, l.o_b, 0, x.ptr, x.ptr)?;
            ln(x.ptr, l.ln2_w, l.ln2_b, hb.ptr, n, d)?;
            // the MLP in chunks of patches (its output through att, free by now)
            for r0 in (0..n).step_by(MLP_ROWS) {
                let (c, o) = ((n - r0).min(MLP_ROWS), (r0 * d * 4) as u64);
                ops::mm_f(gpu, &l.up, hb.ptr + o, d, up.ptr, p.ff_pad, c, None)?;
                bias(up.ptr, p.ff_pad, p.ff, c, l.up_b, 1, 0, up.ptr)?;
                ops::mm_f(gpu, &l.down, up.ptr, p.ff_pad, att.ptr + o, d, c, None)?;
                bias(att.ptr + o, d, d, c, l.down_b, 0, x.ptr + o, x.ptr + o)?;
            }
        }
        if stop == self.layers.len() {
            gpu.sync()?;
            return Ok(x);
        }
        drop((qkv, att, up));
        ln(x.ptr, self.post_w, self.post_b, hb.ptr, n, d)?;
        // 2 x 2 patches are consecutive rows: the merge is a reshape to [n / 4][4 d]
        let (m, dm) = (n / 4, 4 * d);
        let t1 = buf(m * dm)?;
        ops::mm_f(gpu, &self.mm0, hb.ptr, dm, t1.ptr, dm, m, None)?;
        bias(t1.ptr, dm, dm, m, self.mm0_b, 2, 0, t1.ptr)?;
        let out = buf(m * p.out)?;
        ops::mm_f(gpu, &self.mm2, t1.ptr, dm, out.ptr, p.out, m, None)?;
        bias(out.ptr, p.out, p.out, m, self.mm2_b, 0, 0, out.ptr)?;
        drop((x, hb, t1));
        Ok(out)
    }
}

/// Expand a prompt's image placeholders: the k-th `image_token` becomes the k-th image's nx x ny tokens. Returns the
/// tokens and each image's first token (for `Engine::set_images`).
pub fn expand_images(ids: &[u32], image_token: u32, images: Vec<Prepared>) -> Result<(Vec<u32>, Vec<(usize, Prepared)>)> {
    let n = ids.iter().filter(|&&t| t == image_token).count();
    ensure!(n == images.len(), "the prompt has {n} image placeholders for {} images", images.len());
    let mut out = Vec::with_capacity(ids.len() + images.iter().map(Prepared::n_tokens).sum::<usize>());
    let mut placed = Vec::with_capacity(images.len());
    let mut it = images.into_iter();
    for &t in ids {
        if t == image_token {
            let img = it.next().unwrap();
            placed.push((out.len(), img.clone()));
            out.extend(std::iter::repeat_n(image_token, img.n_tokens()));
        } else {
            out.push(t);
        }
    }
    Ok((out, placed))
}
