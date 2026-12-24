//! Native Rust OpenCL audiovisual backend (`rupokar-native`) wired into Rupokar recipes.

use crate::jobs::audio;
use crate::jobs::contract::{refuse, Refusal, Task};
use crate::recipe::Recipe;
use crate::run::{self, BenchArgs, Plan};
use crate::{choose, machine};
use anyhow::{anyhow, bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Backends driven through `rupokar-native` rather than `sd-cli`.
pub fn is_native_backend(backend: &str) -> bool {
    backend.eq_ignore_ascii_case("opencl")
}

/// Exact MiniMax-H3 video/audio latent grid derived from recipe frame geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LatentGrid {
    pub lat_t: u32,
    pub lat_h: u32,
    pub lat_w: u32,
    pub audio_frames: u32,
}

/// Map pixel geometry and 17k+5 24 fps frame count to H3 latent dimensions.
pub fn latent_grid(width: u32, height: u32, frames: u32, fps: u32) -> Result<LatentGrid> {
    ensure!(
        width >= 32 && height >= 32 && width.is_multiple_of(32) && height.is_multiple_of(32),
        "native H3 dimensions must be positive multiples of 32 (got {width}x{height})"
    );
    ensure!(
        frames >= 5 && (frames - 5).is_multiple_of(17),
        "native H3 video frames must follow the 17k+5 grid (got {frames})"
    );
    ensure!(
        fps == 0 || fps == 24,
        "native H3 video cadence is fixed at 24 fps (got {fps})"
    );
    let k = (frames - 5) / 17;
    Ok(LatentGrid {
        lat_t: 5 * k + 2,
        lat_h: height / 16,
        lat_w: width / 16,
        audio_frames: (frames * 40).div_ceil(24),
    })
}

/// Device VRAM cap in MiB, honoring the smaller of the recipe budget and usable free VRAM.
pub fn cap_mib(plan: &Plan) -> Result<u64> {
    let max_gb =
        choose::max_vram_gb(plan.budget_gb, plan.card.free_gb(), plan.card.margin_gb()).map_err(|why| anyhow!(why))?;
    Ok(((max_gb * 1024.0).round() as u64).max(1024))
}

/// Dense host cache budget in MiB for `--prime-host-cache` or `--phase-host-cache`,
/// bounded by live free RAM so repeated DiT steps can retain layer slabs without swapping.
pub fn dense_mib(plan: &Plan, free_ram_mib: u64) -> u64 {
    if plan.engine_args.iter().any(|arg| arg == "--prime-host-cache") {
        free_ram_mib.saturating_sub(3072).clamp(1024, 7168)
    } else if plan.engine_args.iter().any(|arg| arg == "--phase-host-cache") {
        free_ram_mib.saturating_sub(3584).clamp(1024, 12288)
    } else {
        1024
    }
}

pub struct WorkFiles {
    pub report_json: PathBuf,
    pub rgb24: PathBuf,
    pub wav: PathBuf,
}

fn required_file<'a>(plan: &'a Plan, key: &str) -> Result<&'a Path> {
    plan.files
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, p)| p.as_path())
        .ok_or_else(|| anyhow!("native H3 recipe `{}` is missing `[files].{key}`", plan.id))
}

fn default_env(command: &mut Command, name: &str, value: &str) {
    if std::env::var_os(name).is_none() {
        command.env(name, value);
    }
}

/// Source bytes or local path for a reference image (`i2v` / `ref2v`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RefImage {
    /// Local file path (CLI `--ref-image` only; never accepted from untrusted HTTP payloads).
    Path(PathBuf),
    /// Decoded raw PNG or P6 PPM bytes supplied inline (HTTP `data:image/png;base64,...` or base64).
    Bytes(Vec<u8>),
}

/// Parameters for one native H3 audiovisual clip request (from CLI or `rupokar.job/1`).
#[derive(Clone, Debug, PartialEq)]
pub struct VideoRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub steps: u32,
    pub seed: i64,
    pub ref_image: Option<RefImage>,
    pub first_frame: Option<RefImage>,
    pub last_frame: Option<RefImage>,
    pub loras: Vec<(PathBuf, f32)>,
    pub teacache: Option<f64>,
    pub sparse_attn: Option<f32>,
    pub beta57_2step: bool,
}

/// Decode standard Base64 (ignoring ASCII whitespace and optional `data:...;base64,` prefix).
pub fn base64_decode(raw: &str) -> Result<Vec<u8>, String> {
    let body = match raw.trim().strip_prefix("data:") {
        Some(rest) => rest
            .split_once(";base64,")
            .map(|(_, b)| b)
            .ok_or_else(|| "data URI must be base64-encoded (`data:image/png;base64,...`)".to_string())?,
        None => raw.trim(),
    };
    let clean: Vec<u8> = body.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.is_empty() || !clean.len().is_multiple_of(4) {
        return Err("reference image base64 length is invalid".into());
    }
    let val = |b: u8| -> Result<u8, String> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err("reference image base64 contains an invalid character".into()),
        }
    };
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for (idx, chunk) in clean.chunks_exact(4).enumerate() {
        let last = idx + 1 == clean.len() / 4;
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] == b'=' {
            if !last || chunk[3] != b'=' {
                return Err("reference image base64 padding is invalid".into());
            }
            break;
        }
        let c = val(chunk[2])?;
        out.push((b << 4) | (c >> 2));
        if chunk[3] == b'=' {
            if !last {
                return Err("reference image base64 padding is invalid".into());
            }
            break;
        }
        let d = val(chunk[3])?;
        out.push((c << 6) | d);
    }
    Ok(out)
}

/// Parse a binary `P6` PPM (maxval 255) into `(width, height, rgb8)`.
fn parse_ppm(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    ensure!(bytes.starts_with(b"P6"), "PPM magic P6 required");
    let mut pos = 2usize;
    let mut fields = [0usize; 3];
    for field in &mut fields {
        loop {
            match bytes.get(pos) {
                Some(b'#') => {
                    while pos < bytes.len() && bytes[pos] != b'\n' {
                        pos += 1;
                    }
                }
                Some(b) if b.is_ascii_whitespace() => pos += 1,
                _ => break,
            }
        }
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        ensure!(pos > start, "missing PPM header integer");
        *field = std::str::from_utf8(&bytes[start..pos])?.parse()?;
    }
    ensure!(bytes.get(pos).is_some_and(u8::is_ascii_whitespace), "missing PPM whitespace before pixels");
    pos += 1;
    let [w, h, maxval] = fields;
    ensure!(w > 0 && h > 0 && maxval == 255, "PPM must be non-empty 8-bit (maxval 255)");
    let expected = w.checked_mul(h).and_then(|v| v.checked_mul(3)).ok_or_else(|| anyhow!("PPM size overflow"))?;
    let pixels = bytes.get(pos..).ok_or_else(|| anyhow!("truncated PPM"))?;
    ensure!(pixels.len() == expected, "PPM pixel length mismatch");
    Ok((u32::try_from(w)?, u32::try_from(h)?, pixels.to_vec()))
}

/// Decode raw PNG or P6 PPM bytes into 8-bit `(width, height, rgb8)`.
pub fn decode_image_rgb(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    if bytes.starts_with(b"P6") {
        return parse_ppm(bytes);
    }
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().context("reference image must be a valid PNG or P6 PPM")?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).context("failed to decode PNG frame")?;
    ensure!(info.width > 0 && info.height > 0, "reference image has zero size");
    let raw = &buf[..info.buffer_size()];
    let px = (info.width as usize).checked_mul(info.height as usize).ok_or_else(|| anyhow!("image overflow"))?;
    let rgb = match info.color_type {
        png::ColorType::Rgb => raw.to_vec(),
        png::ColorType::Rgba => {
            let mut out = Vec::with_capacity(px * 3);
            for c in raw.chunks_exact(4) {
                out.extend_from_slice(&c[..3]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity(px * 3);
            for &g in raw {
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity(px * 3);
            for c in raw.chunks_exact(2) {
                out.extend_from_slice(&[c[0], c[0], c[0]]);
            }
            out
        }
        other => bail!("unsupported PNG color type {other:?}"),
    };
    ensure!(rgb.len() == px * 3, "decoded PNG buffer length mismatch");
    Ok((info.width, info.height, rgb))
}

/// Center-aligned bilinear resize for RGB8 images.
fn bilinear_resize_rgb(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    let (sw_f, sh_f, dw_f, dh_f) = (sw as f32, sh as f32, dw as f32, dh as f32);
    let mut dst = vec![0u8; (dw as usize) * (dh as usize) * 3];
    for y in 0..dh {
        let sy = ((y as f32 + 0.5) * (sh_f / dh_f) - 0.5).clamp(0.0, sh_f - 1.0);
        let y0 = sy.floor() as u32;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for x in 0..dw {
            let sx = ((x as f32 + 0.5) * (sw_f / dw_f) - 0.5).clamp(0.0, sw_f - 1.0);
            let x0 = sx.floor() as u32;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            let i00 = ((y0 * sw + x0) * 3) as usize;
            let i10 = ((y0 * sw + x1) * 3) as usize;
            let i01 = ((y1 * sw + x0) * 3) as usize;
            let i11 = ((y1 * sw + x1) * 3) as usize;
            let di = ((y * dw + x) * 3) as usize;
            for c in 0..3 {
                let top = src[i00 + c] as f32 * (1.0 - fx) + src[i10 + c] as f32 * fx;
                let bot = src[i01 + c] as f32 * (1.0 - fx) + src[i11 + c] as f32 * fx;
                dst[di + c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    dst
}

/// Convert a PNG or P6 PPM reference image into a 32px-aligned binary `P6` PPM for `rupokar-native`.
pub fn write_ref_ppm(src: &RefImage, target_w: u32, target_h: u32, out_ppm: &Path) -> Result<(u32, u32)> {
    let raw_bytes;
    let bytes: &[u8] = match src {
        RefImage::Path(path) => {
            raw_bytes = std::fs::read(path).with_context(|| format!("could not read reference image {}", path.display()))?;
            &raw_bytes
        }
        RefImage::Bytes(b) => b.as_slice(),
    };
    let (w, h, rgb) = decode_image_rgb(bytes)?;
    let (out_w, out_h, out_rgb) =
        if w >= 32 && h >= 32 && w.is_multiple_of(32) && h.is_multiple_of(32) && w <= target_w && h <= target_h {
            (w, h, rgb)
        } else {
            (target_w, target_h, bilinear_resize_rgb(&rgb, w, h, target_w, target_h))
        };
    let header = format!("P6\n{out_w} {out_h}\n255\n");
    let mut ppm = Vec::with_capacity(header.len() + out_rgb.len());
    ppm.extend_from_slice(header.as_bytes());
    ppm.extend_from_slice(&out_rgb);
    std::fs::write(out_ppm, ppm).with_context(|| format!("could not write {}", out_ppm.display()))?;
    Ok((out_w, out_h))
}

fn decode_inline_image(val: Option<&Value>, label: &str) -> Result<Option<RefImage>, Refusal> {
    let Some(val) = val.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let text = val
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| refuse("invalid_params", format!("{label} must be a base64 PNG/PPM string")))?;
    let bytes = base64_decode(text).map_err(|e| refuse("invalid_params", e))?;
    decode_image_rgb(&bytes).map_err(|e| refuse("invalid_params", format!("{e:#}")))?;
    Ok(Some(RefImage::Bytes(bytes)))
}

fn extract_inline_ref(task: Task, params: &Value) -> Result<(Option<RefImage>, Option<RefImage>, Option<RefImage>), Refusal> {
    let first_raw = params
        .get("first_frame")
        .or_else(|| if task == Task::Flf2v { params.get("init_image") } else { None });
    let last_raw = params.get("last_frame").or_else(|| params.get("end_image"));
    let ref_raw = params
        .get("ref_image")
        .or_else(|| if task != Task::Flf2v { params.get("init_image") } else { None })
        .or_else(|| params.get("ref_images").and_then(Value::as_array).and_then(|a| a.first()));
    let first_frame = decode_inline_image(first_raw, "first_frame")?;
    let last_frame = decode_inline_image(last_raw, "last_frame")?;
    let ref_image = decode_inline_image(ref_raw, "reference image")?;
    Ok((ref_image, first_frame, last_frame))
}

/// Read and validate `vid_gen` job `params` against a native H3 recipe's defaults.
pub fn parse_job_request(task: Task, params: &Value, recipe: &Recipe) -> Result<VideoRequest, Refusal> {
    let prompt = params
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .ok_or_else(|| refuse("invalid_params", "a video job needs `params.prompt`"))?;
    let gen = &recipe.generate;
    let pick_u32 = |keys: &[&str], default: u32| -> Result<u32, Refusal> {
        for key in keys {
            if let Some(v) = params.get(*key).filter(|v| !v.is_null()) {
                let n = v
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| refuse("invalid_params", format!("`{key}` must be a positive integer")))?;
                return Ok(n);
            }
        }
        Ok(default)
    };
    let width = pick_u32(&["width"], gen.width)?;
    let height = pick_u32(&["height"], gen.height)?;
    let frames = pick_u32(&["video_frames", "frames"], gen.frames)?;
    let fps = pick_u32(&["fps"], if gen.fps > 0 { gen.fps } else { 24 })?;
    let steps = pick_u32(&["steps", "sample_steps"], gen.steps.max(1))?;
    if !(1..=32).contains(&steps) {
        return Err(refuse("invalid_params", format!("`steps` must be 1 to 32, not {steps}")));
    }
    let seed = match params.get("seed") {
        None | Some(Value::Null) => 42,
        Some(v) => v.as_i64().ok_or_else(|| refuse("invalid_params", "`seed` must be an integer"))?,
    };
    let beta57_2step = match params.get("beta57_2step") {
        None | Some(Value::Null) => false,
        Some(v) => v.as_bool().ok_or_else(|| refuse("invalid_params", "`beta57_2step` must be a boolean"))?,
    };
    if beta57_2step && steps != 2 {
        return Err(refuse("invalid_params", "`beta57_2step` requires `steps` = 2"));
    }
    let teacache = match params.get("teacache") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let th = v.as_f64().ok_or_else(|| refuse("invalid_params", "`teacache` must be a number in (0, 1]"))?;
            if !th.is_finite() || th <= 0.0 || th > 1.0 {
                return Err(refuse("invalid_params", "`teacache` threshold must be in (0, 1]"));
            }
            if steps < 3 {
                return Err(refuse("invalid_params", "`teacache` requires at least 3 steps"));
            }
            Some(th)
        }
    };
    let sparse_attn = match params.get("sparse_attn") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let tau = v.as_f64().ok_or_else(|| refuse("invalid_params", "`sparse_attn` must be a positive number"))?;
            if !tau.is_finite() || tau <= 0.0 || tau > 20.0 {
                return Err(refuse("invalid_params", "`sparse_attn` threshold must be in (0, 20]"));
            }
            Some(tau as f32)
        }
    };
    latent_grid(width, height, frames, fps).map_err(|e| refuse("invalid_params", format!("{e:#}")))?;
    let (ref_image, first_frame, last_frame) = extract_inline_ref(task, params)?;
    if matches!(task, Task::I2v | Task::Ref2v) && ref_image.is_none() && first_frame.is_none() {
        return Err(refuse(
            "invalid_params",
            format!("`{}` video job requires base64 PNG/PPM in `params.ref_image`, `params.first_frame`, or `params.init_image`", task.name()),
        ));
    }
    if task == Task::Flf2v && first_frame.is_none() && last_frame.is_none() {
        return Err(refuse(
            "invalid_params",
            "`flf2v` video job requires base64 PNG/PPM in `params.first_frame` and/or `params.last_frame`",
        ));
    }
    Ok(VideoRequest {
        prompt: prompt.to_string(),
        width,
        height,
        frames,
        fps: if fps == 0 { 24 } else { fps },
        steps,
        seed,
        ref_image,
        first_frame,
        last_frame,
        loras: Vec::new(),
        teacache,
        sparse_attn,
        beta57_2step,
    })
}

/// Format a finished native MP4 clip into the `rupokar.job/1` video job result.
pub fn job_result(mp4_bytes: &[u8], request: &VideoRequest, recipe: &str, took: Duration) -> Value {
    json!({
        "outputs": [{
            "kind": "video",
            "b64_json": audio::base64(mp4_bytes),
            "mime_type": "video/mp4",
            "frame_count": request.frames,
            "fps": request.fps,
            "width": request.width,
            "height": request.height,
        }],
        "recipe": recipe,
        "seconds": (took.as_secs_f64() * 10.0).round() / 10.0,
    })
}

/// Build the `rupokar-native h3-opencl-generate-av` command for an explicit `VideoRequest`.
#[allow(clippy::too_many_arguments)]
pub fn build_command_for_request(
    engine: &Path,
    plan: &Plan,
    request: &VideoRequest,
    output_mp4: &Path,
    work_dir: &Path,
    free_ram_mib: u64,
    extra: &[String],
) -> Result<(Command, WorkFiles, u64)> {
    ensure!(plan.recipe.is_video(), "native backend only runs video recipes");
    let grid = latent_grid(request.width, request.height, request.frames, request.fps)?;
    let cap = cap_mib(plan)?;
    // Pass the full admitted cap as requested cache; phase_memory::device_phase
    // clamps cache_cap to (engine_cap - arena - workspace_reserve).
    let vram_mib = cap;
    let dense = dense_mib(plan, free_ram_mib);
    let seed_u64 = u64::try_from(request.seed).unwrap_or_else(|_| request.seed.unsigned_abs());

    let tokenizer = required_file(plan, "tokenizer")?;
    let te = required_file(plan, "llm")?;
    let dit = required_file(plan, "diffusion-model")?;
    let vae = required_file(plan, "vae")?;
    let audio_vae = required_file(plan, "audio-vae")?;

    let work = WorkFiles {
        report_json: work_dir.join("report.json"),
        rgb24: work_dir.join("out.rgb24"),
        wav: work_dir.join("out.wav"),
    };

    let prompt_arg = if request.prompt.contains('\n') || request.prompt.starts_with('@') {
        let prompt_file = work_dir.join("prompt.txt");
        std::fs::write(&prompt_file, &request.prompt)
            .with_context(|| format!("could not write {}", prompt_file.display()))?;
        format!("@{}", prompt_file.display())
    } else {
        request.prompt.clone()
    };

    let v_shift = if plan.engine_args.iter().any(|arg| arg == "--uniform-schedule" || arg == "--piflow-final-scale") {
        "6.0"
    } else {
        "12.0"
    };
    let mut command = Command::new(engine);
    command
        .arg("h3-opencl-generate-av")
        .arg(tokenizer)
        .arg(te)
        .arg(&prompt_arg)
        .arg(dit)
        .arg(request.steps.max(1).to_string())
        .arg(&work.report_json)
        .arg(vae)
        .arg(&work.rgb24)
        .arg(audio_vae)
        .arg(&work.wav)
        .args([
            vram_mib.to_string(),
            "0".to_string(),
            dense.to_string(),
            grid.lat_t.to_string(),
            grid.lat_h.to_string(),
            grid.lat_w.to_string(),
            grid.audio_frames.to_string(),
            seed_u64.to_string(),
            v_shift.to_string(),
            "3.0".to_string(),
        ]);
    let mut engine_args = Vec::with_capacity(plan.engine_args.len());
    let mut skip_next = false;
    for arg in &plan.engine_args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if (arg == "--teacache" && request.teacache.is_some())
            || (arg == "--sparse-attn" && request.sparse_attn.is_some())
        {
            skip_next = true;
            continue;
        }
        engine_args.push(arg.as_str());
    }
    command
        .args(&engine_args)
        .args(["--phase-device-free-mib", &cap.to_string(), "--phase-device-name", &plan.card.name]);
    if let Some(th) = request.teacache {
        command.args(["--teacache", &th.to_string()]);
    }
    if let Some(tau) = request.sparse_attn {
        command.args(["--sparse-attn", &tau.to_string()]);
    }
    if request.beta57_2step && !engine_args.iter().any(|a| *a == "--beta57-2step") {
        command.arg("--beta57-2step");
    }
    if let Some((_, lora_path)) = plan.files.iter().find(|(k, _)| k == "lora") {
        command.arg("--lora").arg(format!("{}@1.0", lora_path.display()));
    }
    for (lora_path, strength) in &request.loras {
        command.arg("--lora").arg(format!("{}@{strength}", lora_path.display()));
    }
    if let Some(first_src) = &request.first_frame {
        let first_ppm = work_dir.join("first_frame.ppm");
        let (fw, fh) = write_ref_ppm(first_src, request.width, request.height, &first_ppm)?;
        println!("first   {}x{} -> {}", fw, fh, first_ppm.display());
        command.arg("--first-frame").arg(&first_ppm);
    }
    if let Some(last_src) = &request.last_frame {
        let last_ppm = work_dir.join("last_frame.ppm");
        let (lw, lh) = write_ref_ppm(last_src, request.width, request.height, &last_ppm)?;
        println!("last    {}x{} -> {}", lw, lh, last_ppm.display());
        command.arg("--last-frame").arg(&last_ppm);
    }
    if let Some(ref_src) = &request.ref_image {
        let ref_ppm = work_dir.join("ref.ppm");
        let (rw, rh) = write_ref_ppm(ref_src, request.width, request.height, &ref_ppm)?;
        println!("ref     {}x{} -> {}", rw, rh, ref_ppm.display());
        command.arg("--ref-image").arg(&ref_ppm);
    }
    command.args(extra);

    command.env("RUPOKAR_OUT_MP4", output_mp4);
    command.env("RUPOKAR_DEVICE_CAP_MIB", cap.to_string());
    default_env(&mut command, "RUPOKAR_DIT_DOTS_MIB", "64");
    default_env(&mut command, "RUPOKAR_FFN_CHUNK_TOKENS", "512");
    // Cap default layer prefetch to 1/3 of the host cache (max 640 MiB) so tight-RAM
    // machines keep at least 2/3 of their host cache persistent between steps.
    let prefetch_mib = (dense / 3).min(640);
    default_env(&mut command, "RUPOKAR_LAYER_PREFETCH_MIB", &prefetch_mib.to_string());
    default_env(&mut command, "RUPOKAR_VRAM_PIN_PREFIX", "1");

    Ok((command, work, cap))
}

/// Build the `rupokar-native h3-opencl-generate-av` command for a video recipe plan.
#[allow(clippy::too_many_arguments)]
pub fn build_command(
    engine: &Path,
    plan: &Plan,
    prompt: &str,
    seed: i64,
    ref_image: Option<&Path>,
    output_mp4: &Path,
    work_dir: &Path,
    free_ram_mib: u64,
    extra: &[String],
) -> Result<(Command, WorkFiles, u64)> {
    let gen = &plan.recipe.generate;
    let request = VideoRequest {
        prompt: prompt.to_string(),
        width: gen.width,
        height: gen.height,
        frames: gen.frames,
        fps: gen.fps,
        steps: gen.steps.max(1),
        seed,
        ref_image: ref_image.map(|p| RefImage::Path(p.to_path_buf())),
        first_frame: None,
        last_frame: None,
        loras: Vec::new(),
        teacache: None,
        sparse_attn: None,
        beta57_2step: false,
    };
    build_command_for_request(engine, plan, &request, output_mp4, work_dir, free_ram_mib, extra)
}

/// Run a single native H3 audiovisual clip via `rupokar-native`.
#[allow(clippy::too_many_arguments)]
pub fn run_clip(
    engine: &Path,
    plan: &Plan,
    prompt: &str,
    seed: i64,
    ref_image: Option<&Path>,
    first_frame: Option<&Path>,
    last_frame: Option<&Path>,
    loras: &[(PathBuf, f32)],
    teacache: Option<f64>,
    sparse_attn: Option<f32>,
    output_mp4: &Path,
    extra: &[String],
) -> Result<()> {
    run::ensure_ram(plan)?;
    ensure!(
        crate::doctor::ffmpeg_available(),
        "ffmpeg was not found on PATH; install ffmpeg before generating native video"
    );
    ensure!(
        !output_mp4.is_dir(),
        "output path {} is a directory; pass a file path such as clip.mp4",
        output_mp4.display()
    );
    if let Some(folder) = output_mp4.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(folder)
            .with_context(|| format!("output folder {} is not writable or could not be created", folder.display()))?;
    }
    let _ = std::fs::remove_file(output_mp4);
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output_mp4)
        .with_context(|| format!("output path {} is not writable", output_mp4.display()))?;
    let _ = std::fs::remove_file(output_mp4);
    for (role, path) in &plan.files {
        let meta = std::fs::metadata(path)
            .with_context(|| format!("missing required {role} file: {}", path.display()))?;
        ensure!(
            meta.is_file() && meta.len() > 0,
            "required {role} file is empty or invalid: {}",
            path.display()
        );
    }

    let work_dir = output_mp4.with_extension(format!("native-{}.work", std::process::id()));
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir)?;

    let free_ram_mib = machine::ram_free_mb();
    let gen = &plan.recipe.generate;
    let request = VideoRequest {
        prompt: prompt.to_string(),
        width: gen.width,
        height: gen.height,
        frames: gen.frames,
        fps: gen.fps,
        steps: gen.steps.max(1),
        seed,
        ref_image: ref_image.map(|p| RefImage::Path(p.to_path_buf())),
        first_frame: first_frame.map(|p| RefImage::Path(p.to_path_buf())),
        last_frame: last_frame.map(|p| RefImage::Path(p.to_path_buf())),
        loras: loras.to_vec(),
        teacache,
        sparse_attn,
        beta57_2step: false,
    };
    let (mut command, work, cap) =
        build_command_for_request(engine, plan, &request, output_mp4, &work_dir, free_ram_mib, extra)?;
    println!(
        "device  {} (opencl native), cap {} MiB, dense host cache {} MiB",
        plan.card.name,
        cap,
        dense_mib(plan, free_ram_mib)
    );

    let started = Instant::now();
    let status = command.status().with_context(|| format!("could not start {}", engine.display()))?;
    let _ = std::fs::remove_file(&work.rgb24);
    if !status.success() {
        bail!("the native engine exited with {status}; diagnostics in {}", work_dir.display());
    }
    if run::is_blank_video(output_mp4) {
        bail!(
            "the native engine reported success but {} is missing or one flat colour; diagnostics in {}",
            output_mp4.display(),
            work_dir.display()
        );
    }

    if let Ok(text) = std::fs::read_to_string(&work.report_json) {
        if let Ok(report) = serde_json::from_str::<serde_json::Value>(&text) {
            let sampling = report["sampling_s"].as_f64().unwrap_or(0.0);
            let vae = report["video_vae_s"].as_f64().unwrap_or(0.0);
            let peak_mb = report["dit_peak_device_bytes"].as_u64().unwrap_or(0) as f64 / (1024.0 * 1024.0);
            println!("native  sampling {sampling:.1} s, video VAE {vae:.1} s, DiT engine peak {peak_mb:.0} MiB");
        }
    }
    let _ = std::fs::remove_dir_all(&work_dir);
    println!("done in {:.1} s -> {}", started.elapsed().as_secs_f64(), output_mp4.display());
    Ok(())
}

/// Benchmark a native H3 audiovisual recipe, sampling GPU/RAM peaks and writing `receipt.json`.
pub fn bench_clip(engine: &Path, plan: &Plan, args: &BenchArgs, out: &Path, target: &Path) -> Result<()> {
    let free_ram_mib = machine::ram_free_mb();
    if free_ram_mib < args.min_free_ram_mb {
        bail!("only {free_ram_mib} MiB of RAM is free (need {}); not starting", args.min_free_ram_mb);
    }
    std::fs::create_dir_all(out)?;
    let _ = std::fs::remove_file(target);

    let work_dir = out.join(format!("native-{}.work", std::process::id()));
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir)?;

    let (mut command, work, cap) =
        build_command(engine, plan, &args.prompt, args.seed, None, target, &work_dir, free_ram_mib, &args.extra)?;
    let log_path = out.join("engine.log");
    let log = std::fs::File::create(&log_path)?;
    command.stdout(Stdio::from(log.try_clone()?)).stderr(Stdio::from(log));

    let base_vram = plan.card.used_now_mb().unwrap_or(0);
    let started = Instant::now();
    let mut child = command.spawn().with_context(|| format!("could not start {}", engine.display()))?;
    let stop = Arc::new(AtomicBool::new(false));
    let sampler = {
        let stop = stop.clone();
        let card = plan.card.clone();
        let pid = child.id();
        std::thread::spawn(move || {
            let (mut vram_mb, mut resident_mb, mut min_free_ram_mb) = (0u64, 0u64, u64::MAX);
            let mut process = machine::ProcessMemory::new(pid);
            while !stop.load(Ordering::Relaxed) {
                if let Some(used) = card.used_now_mb() {
                    vram_mb = vram_mb.max(used);
                }
                min_free_ram_mb = min_free_ram_mb.min(machine::ram_free_mb());
                if let Some(resident) = process.resident_mb() {
                    resident_mb = resident_mb.max(resident);
                }
                std::thread::sleep(Duration::from_millis(500));
            }
            (vram_mb, resident_mb, min_free_ram_mb)
        })
    };
    let status = child.wait().with_context(|| format!("lost {}", engine.display()));
    let wall_s = started.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    let (vram_mb, mut resident_mb, min_free_ram_mb) = sampler.join().unwrap_or((0, 0, u64::MAX));
    let mut private_mb = None;
    if let Some((resident, private)) = machine::process_peaks_mb(&child) {
        resident_mb = resident_mb.max(resident);
        private_mb = Some(private);
    }
    let status = status?;
    let _ = std::fs::remove_file(&work.rgb24);
    let _ = std::fs::remove_file(&work.wav);

    let report: Option<serde_json::Value> =
        std::fs::read_to_string(&work.report_json).ok().and_then(|s| serde_json::from_str(&s).ok());
    let clip_blank = run::is_blank_video(target);
    let receipt = serde_json::json!({
        "recipe": plan.id,
        "card": plan.card.name,
        "backend": plan.backend,
        "engine": engine,
        "budget_gb": args.budget_gb,
        "cap_mib": cap,
        "seed": args.seed,
        "ok": status.success() && !clip_blank && report.is_some(),
        "clip": target,
        "clip_blank": clip_blank,
        "frames": plan.recipe.generate.frames,
        "steps": plan.recipe.generate.steps.max(1),
        "wall_s": wall_s,
        "sampling_s": report.as_ref().and_then(|r| r["sampling_s"].as_f64()),
        "video_vae_s": report.as_ref().and_then(|r| r["video_vae_s"].as_f64()),
        "total_s": report.as_ref().and_then(|r| r["total_s"].as_f64()),
        "dit_vram_cache_hits": report.as_ref().and_then(|r| r["dit_vram_cache_hits"].as_u64()),
        "dit_peak_device_bytes": report.as_ref().and_then(|r| r["dit_peak_device_bytes"].as_u64()),
        "vram_rise_mb": vram_mb.saturating_sub(base_vram),
        "min_free_ram_mb": min_free_ram_mb,
        "peak_process_ram_mb": resident_mb,
        "peak_process_private_mb": private_mb,
    });
    std::fs::write(out.join("receipt.json"), serde_json::to_string_pretty(&receipt)?)?;
    println!("{}", serde_json::to_string_pretty(&receipt)?);
    if status.success() && !clip_blank {
        let _ = std::fs::remove_dir_all(&work_dir);
        return Ok(());
    }
    if !status.success() {
        bail!("the native engine exited with {status}; see {}", log_path.display());
    }
    bail!("the native engine reported success but the clip is missing or blank; this run does not count")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::Recipe;

    fn sample_plan(engine_args: &[&str], budget_gb: Option<f64>, free_vram_mb: u64) -> Plan {
        let toml = r#"
name = "Choloman H3"
roles = ["video"]
tasks = ["t2v"]
sigma_max = 1.0
[files]
diffusion-model = "dit.safetensors"
llm = "te.safetensors"
tokenizer = "tokenizer.json"
vae = "sol24.safetensors"
audio-vae = "audio.safetensors"
[generate]
steps = 8
cfg_scale = 1.0
sampler = "euler"
width = 512
height = 288
frames = 39
fps = 24
"#;
        let recipe: Recipe = toml::from_str(toml).unwrap();
        let files = vec![
            ("diffusion-model".into(), PathBuf::from("m/dit.safetensors")),
            ("llm".into(), PathBuf::from("m/te.safetensors")),
            ("tokenizer".into(), PathBuf::from("m/tokenizer.json")),
            ("vae".into(), PathBuf::from("m/sol24.safetensors")),
            ("audio-vae".into(), PathBuf::from("m/audio.safetensors")),
        ];
        Plan {
            id: "choloman-h3-w4a8-sol24".into(),
            recipe,
            files,
            backend: "opencl".into(),
            card: machine::Gpu::fake(
                "Intel(R) Arc(TM) Pro B60 Graphics",
                24576,
                24576u64.saturating_sub(free_vram_mb),
            ),
            card_nth: 0,
            budget_gb,
            ram_gb: 8.0,
            engine_args: engine_args.iter().map(|s| (*s).to_string()).collect(),
            engine_env: Default::default(),
        }
    }

    #[test]
    fn maps_h3_frame_grid_exactly() {
        assert_eq!(latent_grid(256, 256, 22, 24).unwrap(), LatentGrid { lat_t: 7, lat_h: 16, lat_w: 16, audio_frames: 37 });
        assert_eq!(latent_grid(512, 288, 39, 24).unwrap(), LatentGrid { lat_t: 12, lat_h: 18, lat_w: 32, audio_frames: 65 });
        assert_eq!(latent_grid(512, 288, 124, 24).unwrap(), LatentGrid { lat_t: 37, lat_h: 18, lat_w: 32, audio_frames: 207 });
        assert!(latent_grid(512, 288, 40, 24).is_err(), "non-17k+5 frame count");
        assert!(latent_grid(500, 288, 39, 24).is_err(), "non-32px width");
        assert!(latent_grid(512, 288, 39, 30).is_err(), "non-24fps cadence");
    }

    #[test]
    fn builds_opencl_command_with_4gib_cap_and_dense_scaling() {
        let plan = sample_plan(&["--prime-host-cache", "--phase-host-cache"], Some(4.0), 20480);
        let (cmd, _work, cap) = build_command(
            Path::new("rupokar-native.exe"),
            &plan,
            "rain alley",
            42,
            None,
            Path::new("out/clip.mp4"),
            Path::new("out/work"),
            16384,
            &[],
        )
        .unwrap();
        assert_eq!(cap, 4096);
        let args: Vec<String> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(args[0], "h3-opencl-generate-av");
        assert_eq!(args[1], "m/tokenizer.json");
        assert_eq!(args[2], "m/te.safetensors");
        assert_eq!(args[3], "rain alley");
        assert_eq!(args[4], "m/dit.safetensors");
        assert_eq!(args[5], "8");
        assert_eq!(args[11], "4096");
        assert_eq!(args[13], "7168");
        assert_eq!(&args[14..18], ["12", "18", "32", "65"]);
        assert_eq!(args[18], "42");
        assert!(args.contains(&"--prime-host-cache".to_string()));
        assert!(args.contains(&"--phase-host-cache".to_string()));
        assert!(args.contains(&"--phase-device-free-mib".to_string()));
        assert!(args.contains(&"4096".to_string()));
        assert!(args.contains(&"Intel(R) Arc(TM) Pro B60 Graphics".to_string()));
        assert_eq!(dense_mib(&plan, 5120), 2048, "tight host RAM scales down primed dense cache");
        let phase_only = sample_plan(&["--phase-host-cache"], Some(4.0), 20480);
        assert_eq!(dense_mib(&phase_only, 24576), 12288, "phase host cache scales up to 12 GiB on ample free RAM");
        assert_eq!(dense_mib(&phase_only, 6144), 2560, "phase host cache keeps >= 3.5 GiB OS headroom");
        assert_eq!(dense_mib(&sample_plan(&[], Some(4.0), 20480), 16384), 1024);
    }

    #[test]
    fn rejects_missing_native_file_keys() {
        let mut plan = sample_plan(&[], Some(4.0), 20480);
        plan.files.retain(|(k, _)| k != "tokenizer");
        let err = build_command(
            Path::new("rupokar-native.exe"),
            &plan,
            "x",
            42,
            None,
            Path::new("out/clip.mp4"),
            Path::new("out/work"),
            16384,
            &[],
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("tokenizer"), "{err}");
    }

    fn tiny_png(w: u32, h: u32, rgba: bool) -> Vec<u8> {
        let mut buf = Vec::new();
        let mut enc = png::Encoder::new(&mut buf, w, h);
        enc.set_color(if rgba { png::ColorType::Rgba } else { png::ColorType::Rgb });
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        let ch = if rgba { 4 } else { 3 };
        let data: Vec<u8> = (0..(w * h * ch) as usize).map(|i| (i * 19 % 251) as u8).collect();
        writer.write_image_data(&data).unwrap();
        drop(writer);
        buf
    }

    #[test]
    fn parses_http_video_request_overrides_and_rejects_bad_params() {
        let plan = sample_plan(&[], Some(4.0), 20480);
        let req =
            parse_job_request(Task::T2v, &json!({"prompt": "  ocean storm  ", "frames": 22, "seed": 99}), &plan.recipe)
                .unwrap();
        assert_eq!(
            req,
            VideoRequest {
                prompt: "ocean storm".into(),
                width: 512,
                height: 288,
                frames: 22,
                fps: 24,
                steps: 8,
                seed: 99,
                ref_image: None,
                first_frame: None,
                last_frame: None,
                loras: Vec::new(),
                teacache: None,
                sparse_attn: None,
                beta57_2step: false,
            }
        );
        let b57 = parse_job_request(
            Task::T2v,
            &json!({"prompt": "hi", "steps": 2, "beta57_2step": true, "sparse_attn": 5.0}),
            &plan.recipe,
        )
        .unwrap();
        assert!(b57.beta57_2step);
        assert_eq!(b57.sparse_attn, Some(5.0));
        assert!(parse_job_request(Task::T2v, &json!({"prompt": "hi", "steps": 4, "beta57_2step": true}), &plan.recipe).is_err(), "beta57 needs 2 steps");
        assert!(parse_job_request(Task::T2v, &json!({"frames": 22}), &plan.recipe).is_err(), "missing prompt");
        assert!(parse_job_request(Task::T2v, &json!({"prompt": "x", "frames": 40}), &plan.recipe).is_err(), "bad 17k+5");
        assert!(parse_job_request(Task::T2v, &json!({"prompt": "x", "steps": 99}), &plan.recipe).is_err(), "steps > 32");
        assert!(parse_job_request(Task::Ref2v, &json!({"prompt": "x"}), &plan.recipe).is_err(), "ref2v needs image");
        let uri = format!("data:image/png;base64,{}", audio::base64(&tiny_png(64, 64, true)));
        let ref_req = parse_job_request(Task::Ref2v, &json!({"prompt": "x", "init_image": uri}), &plan.recipe).unwrap();
        assert!(ref_req.ref_image.is_some());
        let res = job_result(b"MP4!", &req, &plan.id, Duration::from_secs_f64(12.34));
        assert_eq!(
            res["outputs"][0],
            json!({"kind": "video", "b64_json": "TVA0IQ==", "mime_type": "video/mp4", "frame_count": 22, "fps": 24, "width": 512, "height": 288})
        );
    }

    #[test]
    fn converts_png_to_aligned_ppm_and_resizes_odd_sizes() {
        let dir = std::env::temp_dir().join(format!("rupokar_ref_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // 64x64 RGBA PNG stays exact 64x64 P6 PPM
        let exact_ppm = dir.join("exact.ppm");
        let (ew, eh) = write_ref_ppm(&RefImage::Bytes(tiny_png(64, 64, true)), 512, 288, &exact_ppm).unwrap();
        assert_eq!((ew, eh), (64, 64));
        let (pw, ph, prgb) = parse_ppm(&std::fs::read(&exact_ppm).unwrap()).unwrap();
        assert_eq!((pw, ph, prgb.len()), (64, 64, 64 * 64 * 3));
        // Odd 50x40 RGB PNG resizes cleanly to target 128x64 P6 PPM
        let resized_ppm = dir.join("resized.ppm");
        let (rw, rh) = write_ref_ppm(&RefImage::Bytes(tiny_png(50, 40, false)), 128, 64, &resized_ppm).unwrap();
        assert_eq!((rw, rh), (128, 64));
        let (pw2, ph2, prgb2) = parse_ppm(&std::fs::read(&resized_ppm).unwrap()).unwrap();
        assert_eq!((pw2, ph2, prgb2.len()), (128, 64, 128 * 64 * 3));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn forwards_optional_lora_and_uniform_schedule_shift() {
        let mut plan = sample_plan(&["--uniform-schedule", "--phase-host-cache"], Some(4.0), 20480);
        plan.files.push(("lora".into(), PathBuf::from("models/turbo.safetensors")));
        let (cmd, _, _) = build_command(
            Path::new("rupokar-native.exe"),
            &plan,
            "barista greeting",
            77,
            None,
            Path::new("out/clip.mp4"),
            Path::new("out/work"),
            16384,
            &[],
        )
        .unwrap();
        let args: Vec<String> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(args.iter().any(|a| a == "6.0"), "expected 6.0 v_shift for uniform schedule: {args:?}");
        assert!(
            args.windows(2).any(|w| w[0] == "--lora" && w[1].ends_with("turbo.safetensors@1.0")),
            "missing --lora: {args:?}"
        );
        let piflow_plan = sample_plan(&["--piflow-final-scale", "0.5", "--phase-host-cache"], Some(4.0), 20480);
        let (pcmd, _, _) =
            build_command(Path::new("rupokar-native.exe"), &piflow_plan, "hi", 77, None, Path::new("out/c.mp4"), Path::new("out/w"), 16384, &[])
                .unwrap();
        let pargs: Vec<String> = pcmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(pargs.iter().any(|a| a == "6.0"), "expected 6.0 v_shift for piflow schedule: {pargs:?}");
        assert!(pargs.windows(2).any(|w| w[0] == "--piflow-final-scale" && w[1] == "0.5"));
    }

    #[test]
    fn parses_flf2v_first_last_frames_and_forwards_loras() {
        let plan = sample_plan(&["--uniform-schedule"], Some(4.0), 20480);
        assert!(parse_job_request(Task::Flf2v, &json!({"prompt": "wave"}), &plan.recipe).is_err());
        let uri = format!("data:image/png;base64,{}", audio::base64(&tiny_png(64, 64, false)));
        let mut req = parse_job_request(
            Task::Flf2v,
            &json!({"prompt": "wave", "first_frame": uri, "last_frame": uri, "frames": 22}),
            &plan.recipe,
        )
        .unwrap();
        assert!(req.first_frame.is_some() && req.last_frame.is_some());
        req.loras.push((PathBuf::from("loras/extra.safetensors"), 0.75));
        let dir = std::env::temp_dir().join(format!("rupokar_flf2v_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (cmd, _, _) =
            build_command_for_request(Path::new("rupokar-native.exe"), &plan, &req, &dir.join("out.mp4"), &dir, 16384, &[])
                .unwrap();
        let args: Vec<String> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(args.windows(2).any(|w| w[0] == "--first-frame" && w[1].ends_with("first_frame.ppm")));
        assert!(args.windows(2).any(|w| w[0] == "--last-frame" && w[1].ends_with("last_frame.ppm")));
        assert!(args.windows(2).any(|w| w[0] == "--lora" && w[1].ends_with("extra.safetensors@0.75")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_and_forwards_teacache_threshold() {
        let plan = sample_plan(&["--uniform-schedule"], Some(4.0), 20480);
        assert!(parse_job_request(Task::T2v, &json!({"prompt": "hi", "teacache": 0.0}), &plan.recipe).is_err());
        assert!(parse_job_request(Task::T2v, &json!({"prompt": "hi", "teacache": 1.5}), &plan.recipe).is_err());
        assert!(parse_job_request(Task::T2v, &json!({"prompt": "hi", "steps": 2, "teacache": 0.15}), &plan.recipe).is_err());
        let req =
            parse_job_request(Task::T2v, &json!({"prompt": "hi", "teacache": 0.15, "sparse_attn": 5.0}), &plan.recipe)
                .unwrap();
        assert_eq!(req.teacache, Some(0.15));
        assert_eq!(req.sparse_attn, Some(5.0));
        let (cmd, _, _) = build_command_for_request(
            Path::new("rupokar-native.exe"),
            &plan,
            &req,
            Path::new("out/clip.mp4"),
            Path::new("out/work"),
            16384,
            &[],
        )
        .unwrap();
        let args: Vec<String> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(args.windows(2).any(|w| w[0] == "--teacache" && w[1] == "0.15"), "missing --teacache: {args:?}");
        assert!(args.windows(2).any(|w| w[0] == "--sparse-attn" && w[1] == "5"), "missing --sparse-attn: {args:?}");
    }
}
