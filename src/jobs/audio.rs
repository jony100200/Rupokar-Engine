//! Audio jobs: music from a text prompt, made by audio.cpp's command line
//! (`audiocpp_cli`), one process per job.
//!
//! An audio recipe's measured settings name backends such as `audiocpp-vulkan`;
//! `[servers]` maps that backend to the `audiocpp_cli` binary, so the planner
//! picks the card, budget and RAM for an audio job the same way as for a picture.

use super::contract::{refuse, Refusal};
use crate::recipe::{AudioSpec, Recipe};
use crate::run::Plan;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

/// Backends served by audio.cpp start with this.
pub const BACKEND_PREFIX: &str = "audiocpp-";
/// Shortest and longest music an audio job may ask for, in seconds.
pub const MIN_SECONDS: f64 = 1.0;
pub const MAX_SECONDS: f64 = 600.0;

pub fn is_audio_backend(backend: &str) -> bool {
    backend.to_lowercase().starts_with(BACKEND_PREFIX)
}

/// The backend audio.cpp is asked for: `audiocpp-vulkan` -> `vulkan`.
pub fn engine_backend(backend: &str) -> String {
    backend.to_lowercase().trim_start_matches(BACKEND_PREFIX).to_string()
}

/// What an `audio_gen` job asks for, read from its `params`.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub prompt: String,
    /// Sung words; `None` makes an instrumental.
    pub lyrics: Option<String>,
    pub seconds: f64,
    pub seed: i64,
    pub steps: u32,
    pub guidance: f32,
    /// Optional musical hints passed to the model as they are: `bpm`, `keyscale`, `timesignature`, `language`.
    pub hints: Vec<(String, String)>,
}

/// Read and check the params of an audio job. Steps and guidance default to the recipe's.
pub fn request(params: &Value, recipe: &Recipe) -> Result<Request, Refusal> {
    let text = |key: &str| params.get(key).and_then(Value::as_str).map(str::trim).filter(|t| !t.is_empty());
    let prompt = text("prompt").ok_or_else(|| refuse("invalid_params", "an audio job needs `params.prompt`"))?;
    let instrumental = params.get("instrumental").and_then(Value::as_bool).unwrap_or(false);
    let lyrics = if instrumental { None } else { text("lyrics").map(str::to_string) };
    let spec = recipe.audio.as_ref();
    let default_seconds = spec.map_or(30.0, |s| s.seconds);
    let seconds = match params.get("duration") {
        None | Some(Value::Null) => default_seconds,
        Some(value) => value.as_f64().ok_or_else(|| refuse("invalid_params", "`duration` is seconds, a number"))?,
    };
    if !(MIN_SECONDS..=MAX_SECONDS).contains(&seconds) {
        return Err(refuse(
            "invalid_params",
            format!("`duration` must be {MIN_SECONDS} to {MAX_SECONDS} seconds, not {seconds}"),
        ));
    }
    let seed = params.get("seed").and_then(Value::as_i64).unwrap_or(0);
    let steps = params.get("steps").and_then(Value::as_u64).map_or(recipe.generate.steps, |s| s.clamp(1, 200) as u32);
    let guidance = params.get("guidance").and_then(Value::as_f64).map_or(recipe.generate.cfg_scale, |g| g as f32);
    let mut hints = Vec::new();
    for key in ["bpm", "keyscale", "timesignature", "language"] {
        let value = match params.get(key) {
            Some(Value::String(s)) if !s.trim().is_empty() => s.trim().to_string(),
            Some(Value::Number(n)) => n.to_string(),
            _ => continue,
        };
        if value.contains(['\n', '\r', '=']) {
            return Err(refuse("invalid_params", format!("`{key}` must be one plain value")));
        }
        hints.push((key.to_string(), value));
    }
    Ok(Request { prompt: prompt.to_string(), lyrics, seconds, seed, steps, guidance, hints })
}

/// The device audio.cpp names for a card, from `audiocpp_cli --list-devices`:
/// lines such as `Vulkan:2 "Intel(R) Arc(TM) Pro B60 Graphics" [GPU]`.
pub fn device_for(listing: &str, card: &str, nth: usize) -> Option<String> {
    let normal = |text: &str| text.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ");
    let card = normal(card);
    let devices: Vec<(String, String)> = listing
        .lines()
        .filter(|line| line.contains("[GPU]"))
        .filter_map(|line| {
            let (head, rest) = line.trim().split_once(' ')?;
            let index = head.rsplit(':').next()?.to_string();
            let name = rest.split('"').nth(1)?.to_string();
            Some((index, normal(&name)))
        })
        .collect();
    let exact = devices.iter().filter(|(_, name)| *name == card).nth(nth);
    let loose = || devices.iter().filter(|(_, name)| name.contains(&card) || card.contains(name.as_str())).nth(nth);
    exact.or_else(loose).map(|(index, _)| index.clone())
}

fn model_file(plan: &Plan) -> Option<&PathBuf> {
    plan.files.iter().find(|(option, _)| option == "model").map(|(_, path)| path)
}

/// The model path audio.cpp loads: the folder holding the recipe's `model` file.
pub fn model_path(plan: &Plan) -> Option<PathBuf> {
    model_file(plan)?.parent().map(Path::to_path_buf)
}

/// A `model` that is a `.json` model spec is passed as audio.cpp's spec override.
fn spec_override(plan: &Plan) -> Option<&PathBuf> {
    model_file(plan).filter(|path| path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")))
}

/// The command for one job.
pub fn command(binary: &Path, plan: &Plan, device: &str, request: &Request, output: &Path) -> Command {
    let spec = plan.recipe.audio.clone().unwrap_or_default();
    let mut command = Command::new(binary);
    command
        .args(["--task", "gen", "--family", &spec.family])
        .arg("--model")
        .arg(model_path(plan).unwrap_or_default())
        .args(["--backend", &engine_backend(&plan.backend), "--device", device])
        .args(["--task-route", &spec.route]);
    if let Some(spec_file) = spec_override(plan) {
        command.arg("--model-spec-override").arg(spec_file);
    }
    command
        .arg("--text")
        .arg(&request.prompt)
        .args(["--duration-seconds", &request.seconds.to_string()])
        .args(["--seed", &request.seed.to_string()])
        .args(["--num-inference-steps", &request.steps.to_string()])
        .args(["--guidance-scale", &request.guidance.to_string()]);
    command.arg("--lyrics").arg(request.lyrics.as_deref().unwrap_or(&spec.instrumental_lyrics));
    for option in &spec.load_options {
        command.args(["--load-option", option]);
    }
    for option in &spec.session_options {
        command.args(["--session-option", option]);
    }
    for option in &spec.request_options {
        command.args(["--request-option", option]);
    }
    for (key, value) in &request.hints {
        command.args(["--request-option", &format!("{key}={value}")]);
    }
    command.args(&plan.engine_args).arg("--out").arg(output);
    command.stdin(Stdio::null());
    command
}

/// What was measured on a finished WAV.
#[derive(Debug, PartialEq)]
pub struct WavInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub seconds: f64,
    /// Largest sample, 1.0 = full scale.
    pub peak: f64,
    /// Root mean square over all samples, 1.0 = full scale.
    pub rms: f64,
}

/// Read a PCM16 or float32 WAV and measure it.
pub fn read_wav(bytes: &[u8]) -> Result<WavInfo, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("the output is not a WAV file".into());
    }
    let (mut at, mut format, mut data) = (12usize, None, None);
    while at + 8 <= bytes.len() {
        let size = u32::from_le_bytes([bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]]) as usize;
        let body = &bytes[at + 8..(at + 8 + size).min(bytes.len())];
        match &bytes[at..at + 4] {
            b"fmt " if body.len() >= 16 => format = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        at += 8 + size + (size & 1);
    }
    let (Some(format), Some(data)) = (format, data) else { return Err("the WAV has no format or data".into()) };
    let tag = u16::from_le_bytes([format[0], format[1]]);
    let channels = u16::from_le_bytes([format[2], format[3]]).max(1);
    let sample_rate = u32::from_le_bytes([format[4], format[5], format[6], format[7]]);
    let bits = u16::from_le_bytes([format[14], format[15]]);
    let samples: Vec<f64> = match (tag, bits) {
        (1, 16) => data.chunks_exact(2).map(|s| f64::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0).collect(),
        (3, 32) => data.chunks_exact(4).map(|s| f64::from(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))).collect(),
        (0xFFFE, 16) => data.chunks_exact(2).map(|s| f64::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0).collect(),
        (0xFFFE, 32) => data.chunks_exact(4).map(|s| f64::from(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))).collect(),
        _ => return Err(format!("WAV format {tag} with {bits} bits is not read here")),
    };
    if sample_rate == 0 || samples.is_empty() {
        return Err("the WAV holds no audio".into());
    }
    if samples.iter().any(|s| !s.is_finite()) {
        return Err("the WAV holds samples that are not numbers".into());
    }
    let peak = samples.iter().fold(0.0f64, |m, s| m.max(s.abs()));
    let rms = (samples.iter().map(|s| s * s).sum::<f64>() / samples.len() as f64).sqrt();
    let seconds = samples.len() as f64 / f64::from(channels) / f64::from(sample_rate);
    Ok(WavInfo { sample_rate, channels, seconds, peak, rms })
}

/// Cut a PCM16 WAV to `seconds`, fading the last 10 ms out so the cut does not click.
/// ACE-Step makes at least 5.12 s (128 latent frames), so a shorter request comes back longer.
/// Other formats, and WAVs no longer than asked, are returned as they are.
pub fn trim_wav(bytes: &[u8], seconds: f64) -> Vec<u8> {
    let Ok(info) = read_wav(bytes) else { return bytes.to_vec() };
    if info.seconds <= seconds + 0.001 || bytes.len() < 44 || &bytes[36..40] != b"data" {
        return bytes.to_vec();
    }
    let bits = u16::from_le_bytes([bytes[34], bytes[35]]);
    if u16::from_le_bytes([bytes[20], bytes[21]]) != 1 || bits != 16 {
        return bytes.to_vec();
    }
    let channels = usize::from(info.channels);
    let frames = (seconds * f64::from(info.sample_rate)).round() as usize;
    let mut data = bytes[44..44 + frames * channels * 2].to_vec();
    let fade = (f64::from(info.sample_rate) * 0.01) as usize;
    for i in 0..fade.min(frames) {
        let gain = i as f64 / fade as f64;
        for c in 0..channels {
            let at = ((frames - 1 - i) * channels + c) * 2;
            let sample = f64::from(i16::from_le_bytes([data[at], data[at + 1]])) * gain;
            data[at..at + 2].copy_from_slice(&(sample.round() as i16).to_le_bytes());
        }
    }
    let mut out = bytes[..44].to_vec();
    out[4..8].copy_from_slice(&(36 + data.len() as u32).to_le_bytes());
    out[40..44].copy_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend(data);
    out
}

/// A WAV that is silent (under -60 dBFS RMS) is a failed job, not a result.
pub fn check(info: &WavInfo) -> Result<(), String> {
    if info.rms < 0.001 {
        return Err(format!("the music came out silent (RMS {:.5})", info.rms));
    }
    Ok(())
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (u32::from(chunk[0]) << 16)
            | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
            | u32::from(*chunk.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(B64[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// The job result for a finished WAV.
pub fn result(bytes: &[u8], info: &WavInfo, recipe: &str, took: Duration) -> Value {
    json!({
        "outputs": [{
            "kind": "audio",
            "b64_json": base64(bytes),
            "mime_type": "audio/wav",
            "sample_rate": info.sample_rate,
            "channels": info.channels,
            "duration": (info.seconds * 1000.0).round() / 1000.0,
            "peak": (info.peak * 10000.0).round() / 10000.0,
        }],
        "recipe": recipe,
        "seconds": (took.as_secs_f64() * 10.0).round() / 10.0,
    })
}

impl Default for AudioSpec {
    fn default() -> Self {
        AudioSpec {
            family: "ace_step".into(),
            route: "text2music".into(),
            seconds: 30.0,
            instrumental_lyrics: "[Instrumental]".into(),
            load_options: Vec::new(),
            session_options: Vec::new(),
            request_options: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::tests::recipe_with;

    fn audio_recipe() -> Recipe {
        let mut recipe = recipe_with(&["music"], "Arc", "audiocpp-vulkan", &[(16, 20.0, 6.0, 4.0)]);
        recipe.tasks = vec!["music".into()];
        recipe.audio = Some(AudioSpec::default());
        recipe
    }

    #[test]
    fn params_become_a_request() {
        let recipe = audio_recipe();
        let params = json!({"prompt": " calm lo-fi ", "duration": 60, "seed": 7, "bpm": 85, "keyscale": "C major"});
        let request = request(&params, &recipe).unwrap();
        assert_eq!(request.prompt, "calm lo-fi");
        assert_eq!((request.seconds, request.seed, request.lyrics.clone()), (60.0, 7, None));
        assert_eq!(request.steps, recipe.generate.steps);
        assert_eq!(request.hints, vec![("bpm".into(), "85".into()), ("keyscale".into(), "C major".into())]);
        let sung = super::request(&json!({"prompt": "pop", "lyrics": "la la"}), &recipe).unwrap();
        assert_eq!((sung.lyrics.as_deref(), sung.seconds), (Some("la la"), 30.0));
        let forced = super::request(&json!({"prompt": "pop", "lyrics": "la", "instrumental": true}), &recipe).unwrap();
        assert_eq!(forced.lyrics, None);
    }

    #[test]
    fn bad_params_are_refused() {
        let recipe = audio_recipe();
        for params in [
            json!({}),
            json!({"prompt": "x", "duration": 0.2}),
            json!({"prompt": "x", "duration": 9000}),
            json!({"prompt": "x", "duration": "long"}),
            json!({"prompt": "x", "bpm": "85\n--out x"}),
        ] {
            assert_eq!(request(&params, &recipe).unwrap_err().code, "invalid_params", "{params}");
        }
    }

    #[test]
    fn the_card_maps_to_its_device_index() {
        let listing = "available_devices=4\nVulkan:0 \"NVIDIA GeForce RTX 4060 Ti\" [GPU]\n\
                       Vulkan:1 \"AMD Radeon(TM) Graphics\" [IGPU]\nVulkan:2 \"Intel(R) Arc(TM) Pro B60 Graphics\" [GPU]\n\
                       CPU:0 \"AMD Ryzen 7 7700X\" [CPU]\n";
        assert_eq!(device_for(listing, "Intel(R) Arc(TM) Pro B60 Graphics", 0).as_deref(), Some("2"));
        assert_eq!(device_for(listing, "NVIDIA GeForce RTX 4060 Ti", 0).as_deref(), Some("0"));
        assert_eq!(device_for(listing, "AMD Radeon(TM) Graphics", 0), None);
        assert_eq!(device_for(listing, "Intel(R) Arc(TM) Pro B60 Graphics", 1), None);
        assert_eq!(engine_backend("audiocpp-Vulkan"), "vulkan");
        assert!(is_audio_backend("audiocpp-cuda") && !is_audio_backend("vulkan"));
    }

    fn wav(samples: &[i16], rate: u32, channels: u16) -> Vec<u8> {
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut out = b"RIFF".to_vec();
        out.extend((36 + data.len() as u32).to_le_bytes());
        out.extend(b"WAVEfmt ");
        out.extend(16u32.to_le_bytes());
        out.extend(1u16.to_le_bytes());
        out.extend(channels.to_le_bytes());
        out.extend(rate.to_le_bytes());
        out.extend((rate * u32::from(channels) * 2).to_le_bytes());
        out.extend((channels * 2).to_le_bytes());
        out.extend(16u16.to_le_bytes());
        out.extend(b"data");
        out.extend((data.len() as u32).to_le_bytes());
        out.extend(data);
        out
    }

    #[test]
    fn wavs_are_measured_and_silence_fails() {
        let tone: Vec<i16> = (0..4800).map(|i| if i % 2 == 0 { 16384 } else { -16384 }).collect();
        let info = read_wav(&wav(&tone, 4800, 2)).unwrap();
        assert_eq!((info.sample_rate, info.channels), (4800, 2));
        assert!((info.seconds - 0.5).abs() < 1e-9 && (info.peak - 0.5).abs() < 1e-9);
        assert!(check(&info).is_ok());
        let quiet = read_wav(&wav(&[0; 4800], 4800, 1)).unwrap();
        assert!(check(&quiet).is_err());
        assert!(read_wav(b"not a wav").is_err());
    }

    #[test]
    fn a_longer_wav_is_cut_to_the_asked_length_with_a_fade() {
        let tone = vec![16384i16; 4800 * 2];
        let long = wav(&tone, 4800, 2);
        let cut = trim_wav(&long, 0.5);
        let info = read_wav(&cut).unwrap();
        assert!((info.seconds - 0.5).abs() < 1e-9, "{info:?}");
        let last = i16::from_le_bytes([cut[cut.len() - 2], cut[cut.len() - 1]]);
        assert!(last.abs() < 400, "faded out, last sample {last}");
        assert_eq!(trim_wav(&long, 5.0), long, "a shorter WAV is left alone");
    }

    #[test]
    fn base64_matches_the_standard() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }
}
