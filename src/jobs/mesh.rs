//! `mesh` jobs: a picture goes in, a dense GLB comes out of trellis2.c's
//! `trellis2-image-to-gltf` or `pixal3d-image-to-gltf`. The program and the weight
//! folders come from the `[mesh]` section of `rupokar.toml`, the environment, or are
//! discovered; nothing is built in.
//!
//! `pixal3d+trellis2` runs Pixal3D for the shape, then `trellis2-texture-mesh` for TRELLIS.2's texture on it.
//! Body: `{"contract": "rupokar.job/1", "kind": "mesh", "image": "<path>", "pipeline": "trellis2" | "pixal3d" | "pixal3d+trellis2",
//! "profile": "512" | "1024" | "1024_cascade" | "1536_cascade", "shape_only": false, "seed": 1}`.
//! The image is a path on the host's machine; the GLB is written to the host's output folder and its
//! path is in `result.outputs[0].path`.

use crate::config::{binary, Config, MeshConfig};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const DEFAULT_TIMEOUT_MINUTES: u64 = 60;
/// Folder levels searched below a weight root.
const SEARCH_DEPTH: usize = 4;
/// Lines of generator output kept to explain a failure.
const TAIL: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pipeline {
    Trellis2,
    Pixal3d,
    /// Pixal3D's shape, then TRELLIS.2's texture painted on that mesh (`trellis2-texture-mesh`).
    Pixal3dTrellisTexture,
}

/// The program that paints TRELLIS.2's texture on a given mesh.
const TEXTURE_PROGRAM: &str = "trellis2-texture-mesh";
/// Free VRAM a Pixal3D job needs unless `[mesh] pixal3d_min_free_gb` says otherwise (12.7 GB peak measured).
pub const PIXAL3D_MIN_FREE_GB: f64 = 14.0;

impl Pipeline {
    pub fn name(self) -> &'static str {
        match self {
            Pipeline::Trellis2 => "trellis2",
            Pipeline::Pixal3d => "pixal3d",
            Pipeline::Pixal3dTrellisTexture => "pixal3d+trellis2",
        }
    }

    fn program(self) -> &'static str {
        match self {
            Pipeline::Trellis2 => "trellis2-image-to-gltf",
            Pipeline::Pixal3d | Pipeline::Pixal3dTrellisTexture => "pixal3d-image-to-gltf",
        }
    }

    fn profiles(self) -> &'static [&'static str] {
        match self {
            Pipeline::Trellis2 => &["512", "1024"],
            Pipeline::Pixal3d | Pipeline::Pixal3dTrellisTexture => &["1024_cascade", "1536_cascade"],
        }
    }

    /// Does the shape come from Pixal3D (and so need its VRAM)?
    pub fn uses_pixal3d(self) -> bool {
        self != Pipeline::Trellis2
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeshJob {
    pub image: PathBuf,
    pub pipeline: Pipeline,
    pub profile: Option<String>,
    pub shape_only: bool,
    pub seed: Option<u64>,
    /// `"refine": "hi3d"`: the generator's shape is rebuilt sharper by Hi3D at this resolution (512, 1024 or
    /// 1536), then TRELLIS.2's texture is painted on it. None: no refine.
    pub refine: Option<u32>,
}

/// Resolutions the Hi3D refiner takes.
pub const REFINE_RESOLUTIONS: [u32; 3] = [512, 1024, 1536];

/// Is this body a mesh job? Decided before the image-job parser sees it.
pub fn is_mesh(body: &Value) -> bool {
    body.get("kind").and_then(Value::as_str) == Some("mesh")
}

/// Read and check a mesh job: the picture must exist and the profile must fit the pipeline.
pub fn parse(body: &Value) -> Result<MeshJob, (&'static str, String)> {
    let bad = |code: &'static str, text: String| Err((code, text));
    let contract = body.get("contract").and_then(Value::as_str).unwrap_or("");
    if !contract.starts_with("rupokar.job/1") {
        return bad("unsupported_contract", format!("contract `{contract}` is not taken here; send rupokar.job/1"));
    }
    let image = body.get("image").and_then(Value::as_str).filter(|p| !p.is_empty());
    let Some(image) = image else { return bad("invalid_params", "a mesh job needs `image`, the picture's path".into()) };
    let image = PathBuf::from(image);
    if !image.is_file() {
        return bad("image_not_found", format!("the picture {} does not exist on the host", image.display()));
    }
    let pipeline = match body.get("pipeline").and_then(Value::as_str).unwrap_or("trellis2") {
        "trellis2" => Pipeline::Trellis2,
        "pixal3d" => Pipeline::Pixal3d,
        "pixal3d+trellis2" => Pipeline::Pixal3dTrellisTexture,
        other => return bad("invalid_params", format!("pipeline `{other}` is not `trellis2`, `pixal3d` or `pixal3d+trellis2`")),
    };
    let profile = match body.get("profile") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) if text.is_empty() => None,
        Some(Value::String(text)) => Some(text.clone()),
        Some(Value::Number(number)) => Some(number.to_string()),
        Some(_) => return bad("invalid_params", "`profile` must be text".into()),
    };
    if let Some(profile) = &profile {
        if !pipeline.profiles().contains(&profile.as_str()) {
            let names = pipeline.profiles().join(", ");
            return bad("invalid_params", format!("profile `{profile}` is not one of {names} for {}", pipeline.name()));
        }
    }
    let shape_only = match body.get("shape_only") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => return bad("invalid_params", "`shape_only` must be true or false".into()),
    };
    let seed = match body.get("seed") {
        None | Some(Value::Null) => None,
        Some(value) => match value.as_u64() {
            Some(seed) => Some(seed),
            None => return bad("invalid_params", "`seed` must be a whole number".into()),
        },
    };
    let refine = match body.get("refine") {
        None | Some(Value::Null) => None,
        Some(Value::String(kind)) if kind == "none" || kind.is_empty() => None,
        Some(Value::String(kind)) if kind == "hi3d" => {
            let resolution = match body.get("refine_resolution") {
                None | Some(Value::Null) => 512,
                Some(value) => value.as_u64().unwrap_or(0) as u32,
            };
            if !REFINE_RESOLUTIONS.contains(&resolution) {
                return bad("invalid_params", "`refine_resolution` must be 512, 1024 or 1536".into());
            }
            Some(resolution)
        }
        Some(other) => return bad("invalid_params", format!("refine `{other}` is not `hi3d` or `none`")),
    };
    Ok(MeshJob { image, pipeline, profile, shape_only, seed, refine })
}

/// The Hi3D refiner's command: the generator's shape `shape` and the job's picture in, the refined shape out.
/// The refiner prints its report as its last line. Err when `[mesh]` does not name all of its parts.
pub fn refine_command(mesh: &MeshConfig, job: &MeshJob, shape: &Path, output: &Path) -> Result<Command, String> {
    let Some([python, script, model, dino, clip]) = &mesh.hi3d else {
        return Err("the Hi3D refiner is not set up: name hi3d_python, hi3d_script, hi3d_model, hi3d_dino and hi3d_clip under [mesh]".into());
    };
    for (what, path) in [("hi3d_python", python), ("hi3d_script", script), ("hi3d_model", model), ("hi3d_dino", dino), ("hi3d_clip", clip)] {
        if !path.exists() {
            return Err(format!("{what} not found at {}", path.display()));
        }
    }
    let mut command = Command::new(python);
    command.arg(script).arg("--model").arg(model).arg("--dino").arg(dino).arg("--clip").arg(clip);
    command.arg("--image").arg(&job.image).arg("--coarse-mesh").arg(shape).arg("--output").arg(output);
    command.args(["--resolution", &job.refine.unwrap_or(512).to_string()]);
    command.args(["--seed", &job.seed.unwrap_or(0).to_string()]);
    command.args(["--device", mesh.hi3d_device.as_deref().unwrap_or("xpu")]);
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    Ok(command)
}

/// The first of the named path, its folder's executables, then the generator folders; `PATH` last.
fn find_program(config: &MeshConfig, pipeline: Pipeline) -> Result<PathBuf, String> {
    let named = match pipeline {
        Pipeline::Trellis2 => &config.trellis2,
        Pipeline::Pixal3d | Pipeline::Pixal3dTrellisTexture => &config.pixal3d,
    };
    if let Some(named) = named {
        return binary(&named.value)
            .ok_or_else(|| format!("{} not found at {} ({})", pipeline.program(), named.value.display(), named.source));
    }
    find_in_places(config, &[], pipeline.program(), pipeline.name())
}

/// A program in the `bin` folder, `extra` folders, beside rupokar or its `bin/`, then `PATH`.
fn find_in_places(config: &MeshConfig, extra: &[PathBuf], program: &str, key: &str) -> Result<PathBuf, String> {
    let mut places: Vec<PathBuf> = config.bin.iter().map(|b| b.value.clone()).collect();
    places.extend(extra.iter().cloned());
    if let Some(dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        places.push(dir.join("bin"));
        places.push(dir);
    }
    if let Some(path) = std::env::var_os("PATH") {
        places.extend(std::env::split_paths(&path));
    }
    places
        .iter()
        .find_map(|dir| binary(&dir.join(program)))
        .ok_or_else(|| format!("{program} is not installed: add `{key}` under [mesh] in rupokar.toml, or put it next to rupokar"))
}

/// Folders below `root` (itself included) down to `depth` levels, shallowest first.
fn folders(root: &Path, depth: usize) -> Vec<PathBuf> {
    let mut found = vec![root.to_path_buf()];
    let mut level = vec![root.to_path_buf()];
    for _ in 0..depth {
        let mut next = Vec::new();
        for dir in &level {
            let Ok(entries) = std::fs::read_dir(dir) else { continue };
            let mut subs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            subs.sort();
            next.extend(subs);
        }
        found.extend(next.iter().cloned());
        level = next;
    }
    found
}

fn name_has(dir: &Path, word: &str) -> bool {
    dir.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().contains(word))
}

fn discover(roots: &[PathBuf], matches: impl Fn(&Path) -> bool) -> Option<PathBuf> {
    roots.iter().flat_map(|root| folders(root, SEARCH_DEPTH)).find(|dir| matches(dir))
}

fn named_or_found(named: &Option<crate::config::Sourced<PathBuf>>, what: &str, found: impl FnOnce() -> Option<PathBuf>) -> Result<PathBuf, String> {
    if let Some(named) = named {
        return if named.value.exists() {
            Ok(named.value.clone())
        } else {
            Err(format!("{what} not found at {} ({})", named.value.display(), named.source))
        };
    }
    found().ok_or_else(|| format!("{what} was not found: set `weights` (folders to search) or the exact path under [mesh] in rupokar.toml"))
}

/// What a generator run needs, all found.
#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    pub program: PathBuf,
    pub model: PathBuf,
    pub dino: PathBuf,
    pub birefnet: Option<PathBuf>,
    /// For `pixal3d+trellis2`: `trellis2-texture-mesh` and the TRELLIS.2 weights it paints with.
    pub texture: Option<(PathBuf, PathBuf)>,
}

/// A weight package that has every file it names: how its weights are stored, for choosing between packages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Package {
    /// Every weight a safetensors file (the upstream release, or a full-precision package): any build loads it.
    Full,
    /// Some weights quantized to GGUF: needs a generator built with GGUF loading, so it is chosen last.
    Quantized,
}

/// Whether a weight file is there, not empty and starts as its kind says (GGUF magic, a safetensors header).
/// Ok(true) for a GGUF file.
fn weight_file_ok(path: &Path) -> Result<bool, String> {
    let mut head = [0u8; 8];
    let mut file = std::fs::File::open(path).map_err(|e| format!("{} cannot be opened ({e})", path.display()))?;
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    if len < 16 || file.read_exact(&mut head).is_err() {
        return Err(format!("{} is empty or cut short", path.display()));
    }
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        return if &head[..4] == b"GGUF" { Ok(true) } else { Err(format!("{} is not a GGUF file", path.display())) };
    }
    // safetensors: an 8-byte little-endian header length, then that much JSON.
    let header = u64::from_le_bytes(head);
    if header == 0 || header.saturating_add(8) > len {
        return Err(format!("{} is not a whole safetensors file", path.display()));
    }
    Ok(false)
}

/// Checks a TRELLIS.2 / Pixal3D weight folder file by file: every component its `model.json` names, or (the
/// upstream layout without one) every model `pipeline.json` lists, as `ckpts/<name>.safetensors`. Returns how it
/// is stored, or what is missing.
pub fn check_package(dir: &Path) -> Result<Package, String> {
    let mut files: Vec<PathBuf> = Vec::new();
    let manifest = dir.join("model.json");
    if manifest.is_file() {
        let text = std::fs::read_to_string(&manifest).map_err(|e| format!("{}: {e}", manifest.display()))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| format!("{} is not readable JSON ({e})", manifest.display()))?;
        let comps = v["components"].as_array().ok_or_else(|| format!("{} lists no components", manifest.display()))?;
        for c in comps {
            let w = c["weights"].as_str().ok_or_else(|| format!("{}: a component names no weights", manifest.display()))?;
            files.push(dir.join(w));
        }
    } else {
        let pipe = dir.join("pipeline.json");
        let text = std::fs::read_to_string(&pipe).map_err(|_| format!("{} has neither model.json nor pipeline.json", dir.display()))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| format!("{} is not readable JSON ({e})", pipe.display()))?;
        let models = v["args"]["models"].as_object().ok_or_else(|| format!("{} lists no models", pipe.display()))?;
        for m in models.values().filter_map(Value::as_str) {
            let name = m.rsplit('/').next().unwrap_or(m);
            files.push(dir.join("ckpts").join(format!("{name}.safetensors")));
        }
    }
    if files.is_empty() {
        return Err(format!("{} names no weight files", dir.display()));
    }
    let missing: Vec<String> = files.iter().filter(|f| !f.is_file()).map(|f| f.file_name().unwrap_or_default().to_string_lossy().into_owned()).collect();
    if !missing.is_empty() {
        return Err(format!("{} is missing {}", dir.display(), missing.join(", ")));
    }
    let mut quantized = false;
    for f in &files {
        quantized |= weight_file_ok(f)?;
    }
    Ok(if quantized { Package::Quantized } else { Package::Full })
}

fn weights(config: &MeshConfig, pipeline: Pipeline) -> Result<PathBuf, String> {
    let (named, family, label) = match pipeline {
        Pipeline::Trellis2 => (&config.trellis2_model, "trellis", "the TRELLIS.2 weights (a folder with model.json or pipeline.json and ckpts)"),
        Pipeline::Pixal3d | Pipeline::Pixal3dTrellisTexture => {
            (&config.pixal3d_model, "pixal", "the Pixal3D weights (a folder with model.json and ckpts)")
        }
    };
    if let Some(named) = named {
        if !named.value.exists() {
            return Err(format!("{label} not found at {} ({})", named.value.display(), named.source));
        }
        return check_package(&named.value)
            .map(|_| named.value.clone())
            .map_err(|why| format!("{label} at {} ({}) are incomplete: {why}", named.value.display(), named.source));
    }
    // Every candidate below the weight folders, checked file by file: a complete full-precision package wins
    // over a quantized one, then the shallowest. Incomplete ones are skipped, and named when none is left.
    let mut best: Option<(Package, PathBuf)> = None;
    let mut skipped = Vec::new();
    let candidates = config.weights.value.iter().flat_map(|root| folders(root, SEARCH_DEPTH));
    for dir in candidates.filter(|d| name_has(d, family) && d.join("ckpts").is_dir() && (d.join("model.json").is_file() || d.join("pipeline.json").is_file())) {
        match check_package(&dir) {
            Ok(kind) if best.as_ref().is_none_or(|(b, _)| kind < *b) => best = Some((kind, dir)),
            Ok(_) => {}
            Err(why) => skipped.push(why),
        }
    }
    match best {
        Some((_, dir)) => Ok(dir),
        None if skipped.is_empty() => Err(format!("{label} was not found: set `weights` (folders to search) or the exact path under [mesh] in rupokar.toml")),
        None => Err(format!("{label}: no complete package found ({})", skipped.join("; "))),
    }
}

pub fn resolve(config: &Config, pipeline: Pipeline) -> Result<Resolved, String> {
    resolve_for(config, pipeline, false)
}

/// [`resolve`], also finding the texture program when the job's shape is textured in a later stage (a refined
/// shape has no texture of its own).
pub fn resolve_for(config: &Config, pipeline: Pipeline, texture_stage: bool) -> Result<Resolved, String> {
    let mesh = &config.mesh;
    let program = find_program(mesh, pipeline)?;
    let roots = &mesh.weights.value;
    let model = weights(mesh, pipeline)?;
    let texture = match pipeline {
        _ if texture_stage && pipeline != Pipeline::Pixal3dTrellisTexture => {
            let beside: Vec<PathBuf> = program.parent().map(Path::to_path_buf).into_iter().collect();
            Some((find_in_places(mesh, &beside, TEXTURE_PROGRAM, "bin")?, weights(mesh, Pipeline::Trellis2)?))
        }
        Pipeline::Pixal3dTrellisTexture => {
            // Beside the shape program first: both come from the same trellis2.c build.
            let beside: Vec<PathBuf> = program.parent().map(Path::to_path_buf).into_iter().collect();
            Some((find_in_places(mesh, &beside, TEXTURE_PROGRAM, "bin")?, weights(mesh, Pipeline::Trellis2)?))
        }
        _ => None,
    };
    let dino = named_or_found(&mesh.dino, "the DINOv3 encoder (a folder with model.safetensors)", || {
        discover(roots, |d| name_has(d, "dinov3") && d.join("model.safetensors").is_file())
    })?;
    // BiRefNet is optional: transparent pictures need none, and the generator finds its own.
    let birefnet = match &mesh.birefnet {
        Some(named) if named.value.is_file() => Some(named.value.clone()),
        Some(named) => return Err(format!("BiRefNet not found at {} ({})", named.value.display(), named.source)),
        None => discover(roots, |d| name_has(d, "birefnet") && d.join("model.gguf").is_file()).map(|d| d.join("model.gguf")),
    };
    Ok(Resolved { program, model, dino, birefnet, texture })
}

/// The pipeline a job really runs: a Pixal3D one moves to TRELLIS.2 when the card has less free VRAM than
/// Pixal3D needs. `free_gb` is the card's free VRAM, `None` when it could not be read (the job runs as asked).
/// Returns the pipeline and, when it changed, why, in words for the result.
pub fn fit_to_card(pipeline: Pipeline, mesh: &MeshConfig, free_gb: Option<f64>) -> (Pipeline, Option<String>) {
    let need = mesh.pixal3d_min_free_gb.unwrap_or(PIXAL3D_MIN_FREE_GB);
    match free_gb {
        Some(free) if pipeline.uses_pixal3d() && free < need => (
            Pipeline::Trellis2,
            Some(format!("{} needs {need:.1} GB of free VRAM and the card has {free:.1} GB; ran trellis2 instead", pipeline.name())),
        ),
        _ => (pipeline, None),
    }
}

/// Free VRAM of the card the generator runs on: the card whose name contains `[mesh] card`, else the only
/// discrete card. `None` when it cannot be told which card or read how full it is.
pub fn card_free_gb(mesh: &MeshConfig) -> Option<f64> {
    let gpus = crate::machine::probe(false).gpus;
    let card = match &mesh.card {
        Some(part) => gpus.iter().find(|g| g.name.to_lowercase().contains(&part.to_lowercase())),
        None if gpus.len() == 1 => gpus.first(),
        None => None,
    };
    card.and_then(|g| g.free_gb())
}

/// The engine's device number for a job: `[mesh] device` when it is set, else the Vulkan device whose name
/// contains `[mesh] card`, else the only discrete Vulkan card. A number written in a config stops being
/// right when a card is added or removed (the Arc B60 was 2 beside the RTX and is 1 alone), a name does not.
/// `None` leaves the engine on its own default (device 0).
pub fn device_number(mesh: &MeshConfig) -> Option<u32> {
    static FOUND: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    if mesh.device.is_some() {
        return mesh.device;
    }
    if mesh.backend.as_deref().is_some_and(|b| !b.eq_ignore_ascii_case("vulkan")) {
        return None;
    }
    let listing = FOUND.get_or_init(|| {
        // A wedged graphics driver can hold vulkaninfo for minutes: a job must not wait on it.
        let mut child = Command::new("vulkaninfo").arg("--summary").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().ok()?;
        let mut stdout = child.stdout.take()?;
        let (send, receive) = mpsc::channel();
        std::thread::spawn(move || {
            let mut text = String::new();
            let _ = stdout.read_to_string(&mut text);
            let _ = send.send(text);
        });
        let listing = receive.recv_timeout(Duration::from_secs(8)).ok();
        if listing.is_none() {
            let _ = child.kill();
        }
        let _ = child.wait();
        listing
    });
    vulkan_device_for(listing.as_deref()?, mesh.card.as_deref())
}

/// The device number in a `vulkaninfo --summary` listing (the order ggml's Vulkan backend numbers them in):
/// the first card whose name contains `card`, or with no `card` the only discrete one.
pub fn vulkan_device_for(listing: &str, card: Option<&str>) -> Option<u32> {
    let mut devices: Vec<(u32, bool, String)> = Vec::new();
    let mut current: Option<u32> = None;
    for line in listing.lines().map(str::trim) {
        if let Some(number) = line.strip_prefix("GPU").and_then(|rest| rest.strip_suffix(':')).and_then(|n| n.parse().ok()) {
            current = Some(number);
            devices.push((number, false, String::new()));
        } else if let (Some(_), Some((key, value))) = (current, line.split_once('=')) {
            let Some(device) = devices.last_mut() else { continue };
            match key.trim() {
                "deviceType" => device.1 = value.contains("DISCRETE_GPU"),
                "deviceName" => device.2 = value.trim().to_string(),
                _ => {}
            }
        }
    }
    match card {
        Some(part) => devices.iter().find(|d| d.2.to_lowercase().contains(&part.to_lowercase())).map(|d| d.0),
        None => {
            let mut discrete = devices.iter().filter(|d| d.1);
            match (discrete.next(), discrete.next()) {
                (Some(only), None) => Some(only.0),
                _ => None,
            }
        }
    }
}

/// The second stage of `pixal3d+trellis2`: TRELLIS.2's texture painted on the Pixal3D mesh `shape`.
pub fn texture_command(resolved: &Resolved, job: &MeshJob, mesh: &MeshConfig, shape: &Path, output: &Path) -> Option<Command> {
    let (program, model) = resolved.texture.as_ref()?;
    let mut command = Command::new(program);
    command.arg("--model").arg(model).arg("--dino").arg(&resolved.dino).arg("--input").arg(shape).arg("--image").arg(&job.image).arg("--output").arg(output);
    if let Some(birefnet) = &resolved.birefnet {
        command.arg("--birefnet").arg(birefnet);
    }
    if let Some(seed) = job.seed {
        command.arg("--seed").arg(seed.to_string());
    }
    if let Some(backend) = &mesh.backend {
        command.arg("--backend").arg(backend);
    }
    if let Some(device) = device_number(mesh) {
        command.args(["--device", &device.to_string()]);
    }
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    Some(command)
}

/// Where a job's GLB is written: the host's output folder, one name per job.
pub fn output_path(config: &Config, id: &str) -> PathBuf {
    config.output.value.join(format!("mesh-{id}.glb"))
}

pub fn command(resolved: &Resolved, job: &MeshJob, mesh: &MeshConfig, output: &Path) -> Command {
    let mut command = Command::new(&resolved.program);
    command
        .arg("--model")
        .arg(&resolved.model)
        .arg("--dino")
        .arg(&resolved.dino)
        .arg("--image")
        .arg(&job.image)
        .arg("--output")
        .arg(output);
    if let Some(birefnet) = &resolved.birefnet {
        command.arg("--birefnet").arg(birefnet);
    }
    if let Some(profile) = &job.profile {
        command.arg("--pipeline").arg(profile);
    }
    // The hybrid's first stage is the shape alone; its texture comes from the second.
    if job.shape_only || job.pipeline == Pipeline::Pixal3dTrellisTexture || job.refine.is_some() {
        command.arg("--shape-only");
    }
    if let Some(seed) = job.seed {
        command.arg("--seed").arg(seed.to_string());
    }
    if let Some(backend) = &mesh.backend {
        command.arg("--backend").arg(backend);
    }
    if let Some(device) = device_number(mesh) {
        command.args(["--device", &device.to_string()]);
    }
    // One model on the card at a time: 6.3 GB peak instead of 14.4 GB on the RTX, measured.
    if !mesh.keep_models_loaded {
        command.arg("--no-model-cache");
    }
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    command
}

pub fn timeout(mesh: &MeshConfig) -> Duration {
    Duration::from_secs(mesh.timeout_minutes.unwrap_or(DEFAULT_TIMEOUT_MINUTES) * 60)
}

/// How a generator run ended.
#[derive(Debug, PartialEq)]
pub enum Ended {
    Done,
    Cancelled,
    Failed(String, String),
}

fn pump(from: impl Read + Send + 'static, lines: mpsc::Sender<String>) {
    std::thread::spawn(move || {
        // Progress bars end lines with `\r`; both ends count as a line.
        let mut reader = BufReader::new(from);
        let mut buffer = Vec::new();
        loop {
            buffer.clear();
            match reader.read_until(b'\n', &mut buffer) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let text = String::from_utf8_lossy(&buffer);
                    for part in text.split(['\r', '\n']).map(str::trim).filter(|p| !p.is_empty()) {
                        if lines.send(part.to_string()).is_err() {
                            return;
                        }
                    }
                }
            }
        }
    });
}

/// Memory of a process and everything it started, in MB. The reader exists only while a job runs, so
/// an idle host holds none of it.
struct Tree {
    system: sysinfo::System,
    root: sysinfo::Pid,
}

impl Tree {
    fn new(root: u32) -> Tree {
        Tree { system: sysinfo::System::new(), root: sysinfo::Pid::from_u32(root) }
    }

    fn mb(&mut self) -> f64 {
        self.system.refresh_processes(sysinfo::ProcessesToUpdate::All, true);
        let mut family = vec![self.root];
        let mut bytes = 0u64;
        let mut at = 0;
        while at < family.len() {
            let pid = family[at];
            at += 1;
            if let Some(process) = self.system.process(pid) {
                bytes += process.memory();
            }
            family.extend(self.system.processes().iter().filter(|(_, p)| p.parent() == Some(pid)).map(|(id, _)| *id));
        }
        bytes as f64 / 1_048_576.0
    }
}

/// Sample the generator's memory this often.
const PEAK_EVERY: Duration = Duration::from_millis(500);

/// Run the generator until it ends, is cancelled or runs out of time. Each output line goes to `on_line`;
/// `peak_mb` is raised to the most memory the generator (with its child programs) held, as sampled.
pub fn execute(
    mut command: Command,
    output: &Path,
    limit: Duration,
    cancelled: &dyn Fn() -> bool,
    on_line: &mut dyn FnMut(&str),
    tie: &dyn Fn(&std::process::Child),
    peak_mb: &mut f64,
) -> Ended {
    if let Some(dir) = output.parent() {
        if let Err(why) = std::fs::create_dir_all(dir) {
            return Ended::Failed("output_failed".into(), format!("could not create {}: {why}", dir.display()));
        }
    }
    let _ = std::fs::remove_file(output);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(why) => return Ended::Failed("engine_unavailable".into(), format!("could not start the generator: {why}")),
    };
    tie(&child);
    let (sender, lines) = mpsc::channel();
    if let Some(out) = child.stdout.take() {
        pump(out, sender.clone());
    }
    if let Some(err) = child.stderr.take() {
        pump(err, sender.clone());
    }
    drop(sender);
    let started = Instant::now();
    let mut tree = Tree::new(child.id());
    let mut sampled = Instant::now() - PEAK_EVERY;
    let mut tail: Vec<String> = Vec::new();
    fn note(tail: &mut Vec<String>, line: String, on_line: &mut dyn FnMut(&str)) {
        on_line(&line);
        tail.push(line);
        if tail.len() > TAIL {
            tail.remove(0);
        }
    }
    let status = loop {
        match lines.recv_timeout(Duration::from_millis(50)) {
            Ok(line) => note(&mut tail, line, on_line),
            Err(mpsc::RecvTimeoutError::Timeout | mpsc::RecvTimeoutError::Disconnected) => {}
        }
        if sampled.elapsed() >= PEAK_EVERY {
            sampled = Instant::now();
            *peak_mb = peak_mb.max(tree.mb());
        }
        if cancelled() {
            let _ = child.kill();
            let _ = child.wait();
            let _ = std::fs::remove_file(output);
            return Ended::Cancelled;
        }
        if started.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            return Ended::Failed("timeout".into(), format!("the generator ran longer than {} minutes", limit.as_secs() / 60));
        }
        if let Ok(Some(status)) = child.try_wait() {
            break status;
        }
    };
    // The program has ended; read what it still said.
    while let Ok(line) = lines.recv_timeout(Duration::from_millis(200)) {
        note(&mut tail, line, on_line);
    }
    if !status.success() {
        let why = if tail.is_empty() { "no output".to_string() } else { tail.join(" | ") };
        return Ended::Failed("generation_failed".into(), format!("the generator exited with {status}: {why}"));
    }
    match std::fs::metadata(output) {
        Ok(meta) if meta.len() > 0 => Ended::Done,
        _ => Ended::Failed("generation_failed".into(), "the generator finished but wrote no GLB".into()),
    }
}

pub fn result(job: &MeshJob, output: &Path, seconds: f64, peak_mb: f64) -> Value {
    let bytes = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);
    json!({
        "outputs": [{"kind": "mesh", "path": output.to_string_lossy(), "mime_type": "model/gltf-binary", "bytes": bytes}],
        "pipeline": job.pipeline.name(),
        "profile": job.profile,
        "shape_only": job.shape_only,
        "seed": job.seed,
        "seconds": seconds,
        "peak_ram_mb": (peak_mb * 10.0).round() / 10.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(extra: Value) -> Value {
        let image = std::env::current_exe().unwrap();
        let mut base = json!({"contract": "rupokar.job/1", "kind": "mesh", "image": image.to_string_lossy()});
        for (key, value) in extra.as_object().unwrap() {
            base[key] = value.clone();
        }
        base
    }

    #[test]
    fn a_mesh_body_is_recognised_and_read() {
        assert!(is_mesh(&body(json!({}))));
        assert!(!is_mesh(&json!({"mode": "img_gen"})));
        let job = parse(&body(json!({"pipeline": "pixal3d", "profile": "1536_cascade", "shape_only": true, "seed": 7}))).unwrap();
        assert_eq!((job.pipeline, job.profile.as_deref(), job.shape_only, job.seed), (Pipeline::Pixal3d, Some("1536_cascade"), true, Some(7)));
        let plain = parse(&body(json!({}))).unwrap();
        assert_eq!((plain.pipeline, plain.profile, plain.shape_only, plain.seed), (Pipeline::Trellis2, None, false, None));
        assert_eq!(parse(&body(json!({"profile": 1024}))).unwrap().profile.as_deref(), Some("1024"));
    }

    #[test]
    fn a_refine_is_read_checked_and_needs_all_its_parts() {
        assert_eq!(parse(&body(json!({}))).unwrap().refine, None);
        assert_eq!(parse(&body(json!({"refine": "none"}))).unwrap().refine, None);
        assert_eq!(parse(&body(json!({"refine": "hi3d"}))).unwrap().refine, Some(512));
        assert_eq!(parse(&body(json!({"refine": "hi3d", "refine_resolution": 1024}))).unwrap().refine, Some(1024));
        assert_eq!(parse(&body(json!({"refine": "hi3d", "refine_resolution": 700}))).unwrap_err().0, "invalid_params");
        assert_eq!(parse(&body(json!({"refine": "sharpen"}))).unwrap_err().0, "invalid_params");
        let job = parse(&body(json!({"refine": "hi3d", "refine_resolution": 1024, "seed": 3}))).unwrap();
        // A refined shape is made without a texture: the generator is told so.
        let resolved = Resolved { program: "gen".into(), model: "m".into(), dino: "d".into(), birefnet: None, texture: None };
        let generator: Vec<String> = command(&resolved, &job, &MeshConfig::default(), Path::new("s.glb")).get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(generator.contains(&"--shape-only".to_string()), "{generator:?}");
        let why = refine_command(&MeshConfig::default(), &job, Path::new("s.glb"), Path::new("r.glb")).unwrap_err();
        assert!(why.contains("hi3d_python"), "{why}");
        let dir = std::env::temp_dir().join(format!("rupokar_mesh_refine_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let parts = ["python.exe", "run_hi3d.py", "hi3d", "dino", "clip"].map(|n| {
            let p = dir.join(n);
            std::fs::write(&p, b"x").unwrap();
            p
        });
        let mesh = MeshConfig { hi3d: Some(parts.clone()), hi3d_device: Some("cuda".into()), ..MeshConfig::default() };
        let refine = refine_command(&mesh, &job, Path::new("s.glb"), Path::new("r.glb")).unwrap();
        let args: Vec<String> = refine.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(refine.get_program(), parts[0].as_os_str());
        let has = |flag: &str, value: &str| args.windows(2).any(|w| w[0] == flag && w[1] == value);
        assert!(has("--resolution", "1024") && has("--seed", "3") && has("--device", "cuda") && has("--coarse-mesh", "s.glb") && has("--output", "r.glb"), "{args:?}");
        std::fs::remove_file(&parts[2]).unwrap();
        assert!(refine_command(&mesh, &job, Path::new("s.glb"), Path::new("r.glb")).unwrap_err().contains("hi3d_model"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bad_mesh_bodies_are_refused_with_a_reason() {
        let code = |extra: Value| parse(&body(extra)).unwrap_err().0;
        assert_eq!(code(json!({"image": "no/such/picture.png"})), "image_not_found");
        assert_eq!(code(json!({"image": null})), "invalid_params");
        assert_eq!(code(json!({"pipeline": "other"})), "invalid_params");
        assert_eq!(code(json!({"pipeline": "pixal3d", "profile": "512"})), "invalid_params");
        assert_eq!(code(json!({"shape_only": "yes"})), "invalid_params");
        assert_eq!(code(json!({"seed": -1})), "invalid_params");
        assert_eq!(code(json!({"contract": "rupokar.job/2"})), "unsupported_contract");
    }

    #[test]
    fn weights_are_found_below_the_named_folders_and_named_paths_must_exist() {
        let root = std::env::temp_dir().join(format!("rupokar_mesh_find_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (dir, file) in [("a/dinov3-x", "model.safetensors"), ("a/BiRefNet", "model.gguf")] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
            std::fs::write(root.join(dir).join(file), "x").unwrap();
        }
        package(&root.join("a/b/Pixal3D"), &[("flow.safetensors", &safetensors())]);
        let program = root.join("pixal3d-image-to-gltf");
        std::fs::write(&program, "x").unwrap();
        let mut config = crate::config::resolve(None, &Default::default(), &Default::default(), None).unwrap();
        config.mesh.weights.value = vec![root.clone()];
        config.mesh.pixal3d = Some(crate::config::Sourced { value: program.clone(), source: "t".into() });
        let found = resolve(&config, Pipeline::Pixal3d).unwrap();
        assert_eq!(found.model, root.join("a/b/Pixal3D"));
        assert_eq!((found.dino, found.program), (root.join("a/dinov3-x"), program));
        assert_eq!(found.birefnet, Some(root.join("a/BiRefNet/model.gguf")));
        let why = resolve(&config, Pipeline::Trellis2).unwrap_err();
        assert!(why.contains("trellis2-image-to-gltf"), "{why}");
        config.mesh.dino = Some(crate::config::Sourced { value: root.join("gone"), source: "config file".into() });
        assert!(resolve(&config, Pipeline::Pixal3d).unwrap_err().contains("not found at"));
        let _ = std::fs::remove_dir_all(root);
    }

    /// A package folder with a `model.json` naming `files`, each written with its bytes.
    fn package(dir: &Path, files: &[(&str, &[u8])]) {
        std::fs::create_dir_all(dir.join("ckpts")).unwrap();
        let comps: Vec<Value> = files.iter().map(|(f, _)| json!({"role": f, "weights": format!("ckpts/{f}")})).collect();
        std::fs::write(dir.join("model.json"), json!({"components": comps}).to_string()).unwrap();
        for (f, bytes) in files {
            std::fs::write(dir.join("ckpts").join(f), bytes).unwrap();
        }
    }

    /// A tiny well-formed safetensors file.
    fn safetensors() -> Vec<u8> {
        let header = b"{}      ";
        let mut v = (header.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(header);
        v.extend_from_slice(&[0u8; 8]);
        v
    }
    const GGUF: &[u8] = b"GGUF\x03\0\0\0\0\0\0\0\0\0\0\0\0\0";

    #[test]
    fn incomplete_packages_are_skipped_and_a_full_one_wins_over_a_quantized_one() {
        let root = std::env::temp_dir().join(format!("rupokar_mesh_pkg_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let st = safetensors();
        // Sorted first and shallow, but missing its flow file.
        package(&root.join("a/trellis2-Q4"), &[("ss_flow.gguf", GGUF), ("dec.safetensors", &st)]);
        std::fs::remove_file(root.join("a/trellis2-Q4/ckpts/ss_flow.gguf")).unwrap();
        package(&root.join("a/trellis2-Q5"), &[("ss_flow.gguf", GGUF), ("dec.safetensors", &st)]);
        // The upstream layout: pipeline.json and ckpts, no model.json.
        std::fs::create_dir_all(root.join("b/x/TRELLIS.2-4B/ckpts")).unwrap();
        std::fs::write(root.join("b/x/TRELLIS.2-4B/pipeline.json"), json!({"args": {"models": {"flow": "ckpts/ss_flow_bf16", "dec": "other/repo/ckpts/dec_fp16"}}}).to_string()).unwrap();
        std::fs::write(root.join("b/x/TRELLIS.2-4B/ckpts/ss_flow_bf16.safetensors"), &st).unwrap();
        let mut config = crate::config::resolve(None, &Default::default(), &Default::default(), None).unwrap();
        config.mesh.weights.value = vec![root.join("a"), root.join("b")];
        assert_eq!(check_package(&root.join("a/trellis2-Q4")).unwrap_err(), format!("{} is missing ss_flow.gguf", root.join("a/trellis2-Q4").display()));
        assert_eq!(check_package(&root.join("a/trellis2-Q5")).unwrap(), Package::Quantized);
        assert_eq!(weights(&config.mesh, Pipeline::Trellis2).unwrap(), root.join("a/trellis2-Q5"), "the upstream one is not whole yet");
        std::fs::write(root.join("b/x/TRELLIS.2-4B/ckpts/dec_fp16.safetensors"), &st).unwrap();
        assert_eq!(check_package(&root.join("b/x/TRELLIS.2-4B")).unwrap(), Package::Full);
        assert_eq!(weights(&config.mesh, Pipeline::Trellis2).unwrap(), root.join("b/x/TRELLIS.2-4B"), "complete full precision wins");
        std::fs::write(root.join("b/x/TRELLIS.2-4B/ckpts/dec_fp16.safetensors"), b"").unwrap();
        assert!(check_package(&root.join("b/x/TRELLIS.2-4B")).unwrap_err().contains("empty"));
        config.mesh.trellis2_model = Some(crate::config::Sourced { value: root.join("a/trellis2-Q4"), source: "config file".into() });
        assert!(weights(&config.mesh, Pipeline::Trellis2).unwrap_err().contains("incomplete"), "a named package is checked too");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn the_hybrid_finds_the_texture_program_beside_the_shape_program_and_the_trellis_weights() {
        let root = std::env::temp_dir().join(format!("rupokar_mesh_hybrid_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for dir in ["w/dinov3-x", "bin"] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        for file in ["w/dinov3-x/model.safetensors", "bin/pixal3d-image-to-gltf"] {
            std::fs::write(root.join(file), "x").unwrap();
        }
        package(&root.join("w/Pixal3D"), &[("flow.safetensors", &safetensors())]);
        package(&root.join("w/TRELLIS.2-4B"), &[("flow.safetensors", &safetensors())]);
        let mut config = crate::config::resolve(None, &Default::default(), &Default::default(), None).unwrap();
        config.mesh.weights.value = vec![root.join("w")];
        config.mesh.pixal3d = Some(crate::config::Sourced { value: root.join("bin/pixal3d-image-to-gltf"), source: "t".into() });
        let why = resolve(&config, Pipeline::Pixal3dTrellisTexture).unwrap_err();
        assert!(why.contains("trellis2-texture-mesh"), "{why}");
        std::fs::write(root.join("bin/trellis2-texture-mesh"), "x").unwrap();
        let found = resolve(&config, Pipeline::Pixal3dTrellisTexture).unwrap();
        assert_eq!(found.model, root.join("w/Pixal3D"));
        assert_eq!(found.texture, Some((root.join("bin/trellis2-texture-mesh"), root.join("w/TRELLIS.2-4B"))));
        let job = parse(&body(json!({"pipeline": "pixal3d+trellis2"}))).unwrap();
        let args: Vec<String> = command(&found, &job, &config.mesh, Path::new("s.glb")).get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(args.contains(&"--shape-only".to_string()), "the first stage is the shape alone: {args:?}");
        let texture = texture_command(&found, &job, &config.mesh, Path::new("s.glb"), Path::new("o.glb")).unwrap();
        let args: Vec<String> = texture.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(args.windows(2).any(|w| w == ["--input", "s.glb"]) && args.windows(2).any(|w| w == ["--output", "o.glb"]), "{args:?}");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn the_card_is_found_by_name_or_as_the_only_discrete_one() {
        let one = "GPU0:\n\tdeviceType = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU\n\tdeviceName = AMD Radeon(TM) Graphics\nGPU1:\n\tdeviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n\tdeviceName = Intel(R) Arc(TM) Pro B60 Graphics\n";
        assert_eq!(vulkan_device_for(one, None), Some(1), "the only discrete card");
        assert_eq!(vulkan_device_for(one, Some("b60")), Some(1));
        assert_eq!(vulkan_device_for(one, Some("radeon")), Some(0));
        assert_eq!(vulkan_device_for(one, Some("RTX")), None, "a card that is not in the machine");
        let two = format!("{one}GPU2:\n\tdeviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n\tdeviceName = NVIDIA GeForce RTX 4060 Ti\n");
        assert_eq!(vulkan_device_for(&two, None), None, "two discrete cards: the config must name one");
        assert_eq!(vulkan_device_for(&two, Some("B60")), Some(1));
        let fixed = MeshConfig { device: Some(5), ..MeshConfig::default() };
        assert_eq!(device_number(&fixed), Some(5), "a written number is used as it is");
    }

    #[test]
    fn pixal3d_moves_to_trellis2_on_a_card_without_room() {
        let mesh = MeshConfig::default();
        assert_eq!(fit_to_card(Pipeline::Pixal3d, &mesh, Some(20.0)), (Pipeline::Pixal3d, None));
        let (to, why) = fit_to_card(Pipeline::Pixal3dTrellisTexture, &mesh, Some(9.5));
        assert_eq!(to, Pipeline::Trellis2);
        assert!(why.unwrap().contains("needs 14.0 GB"));
        assert_eq!(fit_to_card(Pipeline::Pixal3d, &mesh, None), (Pipeline::Pixal3d, None), "unknown free VRAM: run as asked");
        assert_eq!(fit_to_card(Pipeline::Trellis2, &mesh, Some(2.0)), (Pipeline::Trellis2, None));
        let low = MeshConfig { pixal3d_min_free_gb: Some(8.0), ..MeshConfig::default() };
        assert_eq!(fit_to_card(Pipeline::Pixal3d, &low, Some(9.5)).0, Pipeline::Pixal3d);
    }
}
