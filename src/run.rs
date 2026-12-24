//! Drive the engine: choose what to run and where, build its arguments, run it, check the result.

use crate::choose::{self, Candidate, Card};
use crate::config::Config;
use crate::recipe::{ModelDirs, Recipe};
use crate::{machine, recipe};
use anyhow::{anyhow, bail, Context, Result};
use clap::Args;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// What to run and where, shared by `run` and `serve`.
#[derive(Args)]
pub struct Common {
    /// Recipe name (file name in the recipes folder, without .toml). Leave out to pick by --role.
    #[arg(required_unless_present = "role")]
    pub recipe: Option<String>,
    /// Pick the fastest recipe with this role that fits the machine right now.
    #[arg(long, conflicts_with = "recipe")]
    pub role: Option<String>,
    /// Only use a card whose name contains this text.
    #[arg(long)]
    pub card: Option<String>,
    /// Use at most this much VRAM, in GB. Default: the measured setting's budget, capped by what is free.
    #[arg(long)]
    pub budget_gb: Option<f64>,
    /// Extra arguments passed to the engine unchanged.
    #[arg(last = true)]
    pub extra: Vec<String>,
}

#[derive(Args)]
pub struct RunArgs {
    #[command(flatten)]
    pub common: Common,
    #[arg(long, short)]
    pub prompt: String,
    /// Image file name, written to the configured output folder unless it is an absolute path.
    #[arg(long, short, default_value = "rupokar.png")]
    pub output: PathBuf,
    #[arg(long, default_value_t = 1)]
    pub count: u32,
    #[arg(long, default_value_t = 1234)]
    pub seed: i64,
    /// Optional reference image (PNG or P6 PPM) for i2v/ref2v video recipes.
    #[arg(long)]
    pub ref_image: Option<PathBuf>,
    /// Optional first-frame anchor image (PNG or P6 PPM) for flf2v/i2v video recipes.
    #[arg(long)]
    pub first_frame: Option<PathBuf>,
    /// Optional last-frame anchor image (PNG or P6 PPM) for flf2v video recipes.
    #[arg(long)]
    pub last_frame: Option<PathBuf>,
    /// Optional LoRA file(s) for native video recipes, as `PATH` or `PATH@STRENGTH` (repeatable).
    #[arg(long)]
    pub lora: Vec<String>,
    /// Optional TeaCache step-reuse threshold in (0, 1] for native video (e.g. 0.15).
    #[arg(long)]
    pub teacache: Option<f64>,
    /// Optional block-sparse attention threshold tau in (0, 20] for long native video clips (e.g. 5.0).
    #[arg(long)]
    pub sparse_attn: Option<f32>,
}

#[derive(Args)]
pub struct BenchArgs {
    /// Recipe name (file name in the recipes folder, without .toml).
    pub recipe: String,
    /// Card to measure on, by text its name contains. Needed when there are several.
    #[arg(long)]
    pub card: Option<String>,
    /// Backend to measure. Default: the one the recipe was measured with on this card, or the only engine.
    #[arg(long)]
    pub backend: Option<String>,
    /// VRAM budget in GB to measure at. Default: what is free on the card, less the margin.
    #[arg(long)]
    pub budget_gb: Option<f64>,
    #[arg(long, default_value = "a red apple on a wooden table, studio lighting")]
    pub prompt: String,
    #[arg(long, default_value_t = 1234)]
    pub seed: i64,
    /// Folder for the images, engine log and receipt.json. Default: `bench-<recipe>` in the output folder.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Refuse to start with less free RAM than this.
    #[arg(long, default_value_t = 6000)]
    pub min_free_ram_mb: u64,
    /// Extra arguments passed to the engine unchanged.
    #[arg(last = true)]
    pub extra: Vec<String>,
}

/// What is going to run: the recipe, its files, the card and the limits.
pub struct Plan {
    pub id: String,
    pub recipe: Recipe,
    pub files: Vec<(String, PathBuf)>,
    pub backend: String,
    pub card: machine::Gpu,
    /// Position of the card among cards of the same name, to tell twins apart.
    pub card_nth: usize,
    /// The VRAM budget wanted, before it is capped by what is free.
    pub budget_gb: Option<f64>,
    /// Free system RAM the setting was measured to need.
    pub ram_gb: f64,
    /// Engine options the setting was measured with.
    pub engine_args: Vec<String>,
    /// Engine environment the setting was measured with.
    pub engine_env: BTreeMap<String, String>,
}

/// Keep the cards the user asked for, and take one out with its place among its twins.
pub(crate) fn take_card(gpus: &mut Vec<machine::Gpu>, index: usize) -> (machine::Gpu, usize) {
    let nth = gpus[..index].iter().filter(|gpu| gpu.name == gpus[index].name).count();
    (gpus.remove(index), nth)
}

pub(crate) fn wanted_cards(gpus: &mut Vec<machine::Gpu>, card: Option<&String>) {
    if let Some(text) = card {
        let text = text.to_lowercase();
        // Twins keep their order, so the nth of a name is still the engine's nth.
        gpus.retain(|gpu| gpu.name.to_lowercase().contains(&text));
    }
}

/// Choose the recipe (the named one, or the best for the role), the card and the measured setting.
pub fn plan(config: &Config, common: &Common, machine: machine::Machine) -> Result<Plan> {
    let recipes = recipes_for(config, common.recipe.as_deref(), common.role.as_deref())?;
    let has_engine = |backend: &str| config.engines.contains_key(&backend.to_lowercase());
    plan_among(config, recipes, common, machine, &has_engine)
}

/// The named recipe, or every recipe with the role (all of them when neither is given).
pub fn recipes_for(config: &Config, recipe: Option<&str>, role: Option<&str>) -> Result<BTreeMap<String, Recipe>> {
    let mut recipes = match recipe {
        Some(id) => [(id.to_string(), recipe::load(&config.recipes.value, id)?)].into_iter().collect(),
        None => recipe::load_all(&config.recipes.value)?,
    };
    if let Some(role) = role {
        recipes.retain(|_, recipe| recipe.has_role(role));
        if recipes.is_empty() {
            bail!("no recipe in {} has the role `{role}`", config.recipes.value.display());
        }
    }
    Ok(recipes)
}

/// Choose among these recipes the card and measured setting; `has_engine` says which backends can run.
pub fn plan_among(
    config: &Config,
    mut recipes: BTreeMap<String, Recipe>,
    common: &Common,
    mut machine: machine::Machine,
    has_engine: &dyn Fn(&str) -> bool,
) -> Result<Plan> {
    let models = ModelDirs::new(&config.models.value);
    let mut files: BTreeMap<&str, Vec<(String, PathBuf)>> = Default::default();
    let mut candidates = Vec::new();
    for (id, recipe) in &recipes {
        let missing = match models.resolve(recipe) {
            Ok(found) => files.insert(id, found).and(None),
            Err(note) => Some(note),
        };
        candidates.push(Candidate { id, recipe, missing });
    }
    wanted_cards(&mut machine.gpus, common.card.as_ref());
    let cards: Vec<Card> =
        machine.gpus.iter().map(|gpu| Card { name: &gpu.name, free_vram_gb: gpu.free_gb(), margin_gb: gpu.margin_gb() }).collect();
    let (choice, notes) = choose::choose(&candidates, &cards, machine.ram_free_gb, common.budget_gb, has_engine);
    for note in &notes {
        println!("note    {note}");
    }
    let Some(choice) = choice else {
        let what = match &common.role {
            Some(role) => format!("no recipe with the role `{role}`"),
            None => "nothing asked for".to_string(),
        };
        let cards = if cards.is_empty() { " (no card found)" } else { "" };
        bail!("{what} can run on this machine right now{cards}: {}; see `rupokar doctor`", notes.join("; "));
    };
    let tier = choice.tier.clone();
    println!(
        "chose   {} ({}) on {}, measured at a {} GB budget with {}",
        choice.id, choice.recipe.name, cards[choice.card].name, tier.budget_gb, tier.backend
    );
    println!("why     {}", choice.why);
    let (id, card) = (choice.id.to_string(), choice.card);
    let files = files.remove(id.as_str()).unwrap_or_default();
    let (card, card_nth) = take_card(&mut machine.gpus, card);
    let Some(recipe) = recipes.remove(&id) else { bail!("recipe {id} is gone") };
    let budget_gb = Some(f64::from(tier.budget_gb));
    if !tier.engine_args.is_empty() {
        println!("with    {} (measured with this setting)", tier.engine_args.join(" "));
    }
    Ok(Plan {
        id,
        recipe,
        files,
        backend: tier.backend,
        card,
        card_nth,
        budget_gb,
        ram_gb: tier.ram_gb,
        engine_args: tier.engine_args,
        engine_env: tier.engine_env,
    })
}

/// For measuring: the named recipe on the named card, whether or not anything was measured there before.
fn bench_plan(config: &Config, args: &BenchArgs, mut machine: machine::Machine) -> Result<Plan> {
    let recipe = recipe::load(&config.recipes.value, &args.recipe)?;
    let files = ModelDirs::new(&config.models.value).resolve(&recipe).map_err(|note| anyhow!(note))?;
    wanted_cards(&mut machine.gpus, args.card.as_ref());
    let index = match machine.gpus.len() {
        0 => bail!("no card found to measure on; `rupokar doctor` lists the cards"),
        1 => 0,
        _ => {
            let names: Vec<&str> = machine.gpus.iter().map(|gpu| gpu.name.as_str()).collect();
            bail!("several cards are present ({}); pick one with --card", names.join(", "))
        }
    };
    let (card, card_nth) = take_card(&mut machine.gpus, index);
    let measured: std::collections::BTreeSet<String> =
        recipe.measured.iter().filter(|m| m.applies_to(&card.name)).map(|m| m.backend.to_lowercase()).collect();
    let backend = match (&args.backend, measured.len(), config.engines.len()) {
        (Some(backend), _, _) => backend.to_lowercase(),
        (None, 1, _) => measured.into_iter().next().unwrap_or_default(),
        (None, _, 1) => config.engines.keys().next().cloned().unwrap_or_default(),
        _ => bail!("pick the backend to measure with --backend"),
    };
    // Measuring takes its engine options from the command line, not from an earlier setting.
    Ok(Plan {
        id: args.recipe.clone(),
        recipe,
        files,
        backend,
        card,
        card_nth,
        budget_gb: args.budget_gb,
        ram_gb: 0.0,
        engine_args: Vec::new(),
        engine_env: BTreeMap::new(),
    })
}

/// The device and VRAM budget the engine is started with.
pub struct Launch {
    /// The engine's name for the card, when it has to be named.
    pub device: Option<String>,
    pub max_vram_gb: f64,
    /// The RAM budget, when the engine takes one (`--max-ram`).
    pub max_ram_gb: Option<f64>,
}

/// Whether the engine lists an option in its help.
fn engine_has_option(binary: &Path, option: &str) -> bool {
    Command::new(binary)
        .arg("--help")
        .stderr(Stdio::null())
        .output()
        .map(|out| String::from_utf8_lossy(&out.stdout).split_whitespace().any(|word| word == option))
        .unwrap_or(false)
}

/// Map the card to the engine's device name and settle the VRAM budget.
/// The device is named whenever the engine lists more than one GPU.
pub fn launch(binary: &Path, plan: &Plan) -> Result<Launch> {
    let output = Command::new(binary)
        .arg("--list-devices")
        .stderr(Stdio::null())
        .output()
        .with_context(|| format!("could not run {} --list-devices", binary.display()))?;
    let listing = String::from_utf8_lossy(&output.stdout);
    let Some(device) = choose::device_for(&listing, &plan.card.name, plan.card_nth) else {
        let devices: Vec<String> =
            choose::gpu_devices(&listing).iter().map(|(name, what)| format!("{name} = {what}")).collect();
        bail!(
            "the {} engine does not list {}; it lists: {}",
            plan.backend,
            plan.card.name,
            if devices.is_empty() { "no GPU".to_string() } else { devices.join(", ") }
        );
    };
    let free = plan.card.free_gb();
    let margin = plan.card.margin_gb();
    let max_vram_gb = choose::max_vram_gb(plan.budget_gb, free, margin).map_err(|why| anyhow!(why))?;
    let only_device = choose::gpu_devices(&listing).len() == 1;
    let budget = plan.budget_gb.map_or("no budget set".to_string(), |b| format!("budget {b} GB"));
    let free = free.map_or("free VRAM unknown".to_string(), |f| format!("{f:.1} GB free"));
    println!(
        "device  {device}{}, --max-vram {max_vram_gb} ({budget}, {free} less the {} GB margin)",
        if only_device { " (the engine's only GPU)" } else { "" },
        margin
    );
    let max_ram_gb = engine_has_option(binary, "--max-ram").then(|| {
        let free_ram_gb = machine::ram_free_mb() as f64 / 1024.0;
        choose::max_ram_gb(free_ram_gb, plan.ram_gb)
    });
    if let Some(ram) = max_ram_gb {
        println!("ram     --max-ram {ram} (free RAM less the {} GB margin)", choose::RAM_MARGIN_GB);
    }
    Ok(Launch { device: (!only_device).then_some(device), max_vram_gb, max_ram_gb })
}

/// Refuse to start when free RAM is short right now.
pub fn ensure_ram(plan: &Plan) -> Result<()> {
    let free_gb = machine::ram_free_mb() as f64 / 1024.0;
    choose::check_ram(free_gb, plan.ram_gb).map_err(|why| anyhow!(why))
}

/// The engine or server with the recipe's files and settings and the chosen device and budget.
pub fn base_command(binary: &Path, plan: &Plan, launch: &Launch) -> Command {
    let mut command = Command::new(binary);
    for (option, path) in &plan.files {
        command.arg(format!("--{option}")).arg(path);
    }
    let generate = &plan.recipe.generate;
    command
        .args(["--steps", &generate.steps.to_string()])
        .args(["--cfg-scale", &generate.cfg_scale.to_string()])
        .args(["--sampling-method", &generate.sampler])
        .args(["-W", &generate.width.to_string(), "-H", &generate.height.to_string()]);
    if generate.flash_attention {
        command.arg("--diffusion-fa");
    }
    if let Some(device) = &launch.device {
        command.args(["--backend", device]);
    }
    command.args(["--max-vram", &launch.max_vram_gb.to_string()]);
    if let Some(ram) = launch.max_ram_gb {
        command.args(["--max-ram", &ram.to_string()]);
    }
    command.args(&plan.engine_args);
    if let Some((name, value)) = queue_env(&plan.backend, &plan.card.name) {
        if std::env::var_os(name).is_none() {
            command.env(name, value);
        }
    }
    for (name, value) in &plan.engine_env {
        if std::env::var_os(name).is_none() {
            command.env(name, value);
        }
    }
    command
}

/// The environment that puts a Vulkan engine on the card's graphics queue, when it needs it.
/// On Intel Arc (B60, driver 32.0.101.8805, measured 2026-11-27) a long job on the compute
/// queue freezes as soon as another program also computes there (whisper subtitles, torch XPU);
/// both wait until one is killed. On the graphics queue the picture shares the card with them,
/// and its steps are faster (2.5 s vs 3.9 s). A value already set by the user wins.
pub fn queue_env(backend: &str, card: &str) -> Option<(&'static str, &'static str)> {
    let intel = card.to_lowercase().contains("intel");
    (backend.eq_ignore_ascii_case("vulkan") && intel).then_some(("GGML_VK_ALLOW_GRAPHICS_QUEUE", "1"))
}

fn engine_command(
    engine: &Path,
    plan: &Plan,
    launch: &Launch,
    (prompt, seed, count): (&str, i64, u32),
    output: &Path,
    extra: &[String],
) -> Command {
    let mut command = base_command(engine, plan, launch);
    command.args(["--seed", &seed.to_string()]);
    if plan.recipe.is_video() {
        command.args(video_args(&plan.recipe.generate));
    } else {
        command.args(["-b", &count.to_string()]);
    }
    command.arg("-p").arg(prompt);
    command.arg("-o").arg(output).args(extra);
    command
}

/// Engine options that turn a run into one clip of the recipe's length.
fn video_args(generate: &recipe::Generate) -> Vec<String> {
    let mut args = vec!["-M".to_string(), "vid_gen".to_string()];
    if generate.frames > 0 {
        args.extend(["--video-frames".to_string(), generate.frames.to_string()]);
    }
    if generate.fps > 0 {
        args.extend(["--fps".to_string(), generate.fps.to_string()]);
    }
    args
}

/// A clip's file name: the given one, with `.mp4` in place of a picture extension.
fn video_output(output: &Path) -> PathBuf {
    match output.extension().and_then(|e| e.to_str()).map(str::to_lowercase).as_deref() {
        Some("mp4" | "mov" | "mkv" | "webm" | "avi" | "webp") => output.to_path_buf(),
        _ => output.with_extension("mp4"),
    }
}

/// True when a clip is missing or tiny, or its middle frame is one flat colour (needs ffmpeg on PATH;
/// without it only the size is checked).
pub fn is_blank_video(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return true;
    };
    if meta.len() < 4096 {
        return true;
    }
    match middle_frame(path) {
        Some(frame) => {
            let blank = is_blank(&frame);
            let _ = std::fs::remove_file(frame);
            blank
        }
        None => false,
    }
}

/// The clip's frame at one second as a PNG next to it, or None when ffmpeg cannot make it.
fn middle_frame(path: &Path) -> Option<PathBuf> {
    let frame = path.with_extension("frame.png");
    let status = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error", "-y", "-ss", "1", "-i"])
        .arg(path)
        .args(["-frames:v", "1"])
        .arg(&frame)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .ok()?;
    (status.success() && frame.exists()).then_some(frame)
}

/// The files the engine writes for `count` images: the name itself, or `name_<i>` for several.
fn output_files(output: &Path, count: u32) -> Vec<PathBuf> {
    if count <= 1 {
        return vec![output.to_path_buf()];
    }
    let stem = output.file_stem().and_then(|s| s.to_str()).unwrap_or("image");
    let extension = output.extension().and_then(|e| e.to_str()).unwrap_or("png");
    (0..count).map(|i| output.with_file_name(format!("{stem}_{i}.{extension}"))).collect()
}

pub fn run(config: &Config, all_cards: bool, args: RunArgs) -> Result<()> {
    let plan = plan(config, &args.common, machine::probe(all_cards))?;
    let engine = config.engine(&plan.backend)?;
    let video = plan.recipe.is_video();
    let mut output = config.output.value.join(&args.output);
    if video {
        output = video_output(&output);
    }
    if crate::native_video::is_native_backend(&plan.backend) {
        let mut parsed_loras = Vec::with_capacity(args.lora.len());
        for spec in &args.lora {
            let (p, s) = if Path::new(spec).exists() {
                (PathBuf::from(spec), 1.0f32)
            } else if let Some((p, raw)) = spec.rsplit_once('@') {
                let strength: f32 = raw.parse().map_err(|_| {
                    anyhow!("invalid LoRA strength `{raw}` in `--lora {spec}` (expected path or path@strength)")
                })?;
                anyhow::ensure!(
                    strength.is_finite() && strength.abs() <= 10.0,
                    "LoRA strength `{strength}` in `--lora {spec}` must be finite and within [-10, 10]"
                );
                (PathBuf::from(p), strength)
            } else {
                (PathBuf::from(spec), 1.0f32)
            };
            parsed_loras.push((p, s));
        }
        return crate::native_video::run_clip(
            &engine,
            &plan,
            &args.prompt,
            args.seed,
            args.ref_image.as_deref(),
            args.first_frame.as_deref(),
            args.last_frame.as_deref(),
            &parsed_loras,
            args.teacache,
            args.sparse_attn,
            &output,
            &args.common.extra,
        );
    }
    let launch = launch(&engine, &plan)?;
    ensure_ram(&plan)?;
    if let Some(folder) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(folder)?;
    }
    let images = if video { vec![output.clone()] } else { output_files(&output, args.count) };
    for image in &images {
        // An image left from an earlier run must not pass for this one.
        let _ = std::fs::remove_file(image);
    }
    let what = (args.prompt.as_str(), args.seed, args.count);
    let mut command = engine_command(&engine, &plan, &launch, what, &output, &args.common.extra);
    command.args(config.engine_args());
    let started = Instant::now();
    let status = command.status().with_context(|| format!("could not start {}", engine.display()))?;
    if !status.success() {
        bail!("the engine exited with {status}");
    }
    let blank = |path: &&PathBuf| if video { is_blank_video(path) } else { is_blank(path) };
    if let Some(blank) = images.iter().find(blank) {
        bail!("the engine reported success but {} is missing or one flat colour; this run failed", blank.display());
    }
    let names: Vec<String> = images.iter().map(|image| image.display().to_string()).collect();
    println!("done in {:.1} s -> {}", started.elapsed().as_secs_f64(), names.join(", "));
    Ok(())
}

pub fn bench(config: &Config, all_cards: bool, args: BenchArgs) -> Result<()> {
    let plan = bench_plan(config, &args, machine::probe(all_cards))?;
    let engine = config.engine(&plan.backend)?;
    let out = match &args.out {
        Some(out) => out.clone(),
        None => config.output.value.join(format!("bench-{}", plan.id)),
    };
    let video = plan.recipe.is_video();
    let target = if video { out.join("clip.mp4") } else { out.join("img.png") };
    if crate::native_video::is_native_backend(&plan.backend) {
        return crate::native_video::bench_clip(&engine, &plan, &args, &out, &target);
    }
    let launch = launch(&engine, &plan)?;
    let free_ram = machine::ram_free_mb();
    if free_ram < args.min_free_ram_mb {
        bail!("only {free_ram} MiB of RAM is free (need {}); not starting", args.min_free_ram_mb);
    }
    std::fs::create_dir_all(&out)?;
    let images = if video { vec![target.clone()] } else { output_files(&target, 2) };
    for image in &images {
        let _ = std::fs::remove_file(image);
    }
    let log_path = out.join("engine.log");
    let log = std::fs::File::create(&log_path)?;
    let what = (args.prompt.as_str(), args.seed, 2);
    let mut command = engine_command(&engine, &plan, &launch, what, &target, &args.extra);
    command.args(config.engine_args());
    command.arg("-v").stdout(Stdio::from(log.try_clone()?)).stderr(Stdio::from(log));

    let base_vram = plan.card.used_now_mb().unwrap_or(0);
    let started = Instant::now();
    let mut child = command.spawn().with_context(|| format!("could not start {}", engine.display()))?;
    let stop = Arc::new(AtomicBool::new(false));
    let sampler = {
        let stop = stop.clone();
        let card = plan.card.clone();
        let pid = child.id();
        std::thread::spawn(move || {
            let mut peaks = Peaks { min_free_ram_mb: u64::MAX, ..Peaks::default() };
            let mut process = machine::ProcessMemory::new(pid);
            while !stop.load(Ordering::Relaxed) {
                if let Some(used) = card.used_now_mb() {
                    peaks.vram_mb = peaks.vram_mb.max(used);
                }
                peaks.min_free_ram_mb = peaks.min_free_ram_mb.min(machine::ram_free_mb());
                if let Some(resident) = process.resident_mb() {
                    peaks.resident_mb = peaks.resident_mb.max(resident);
                }
                std::thread::sleep(Duration::from_millis(500));
            }
            peaks
        })
    };
    let status = child.wait().with_context(|| format!("lost {}", engine.display()));
    let wall_s = started.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    let mut peaks = sampler.join().unwrap_or_default();
    if let Some((resident, private)) = machine::process_peaks_mb(&child) {
        peaks.resident_mb = peaks.resident_mb.max(resident);
        peaks.private_mb = Some(private);
    }
    let status = status?;

    let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
    let sampling: Vec<f64> = log_text
        .lines()
        .filter_map(|line| line.split("sampling completed, taking ").nth(1))
        .filter_map(|rest| rest.split('s').next()?.trim().parse().ok())
        .collect();
    let engine_plan = log_text
        .lines()
        .find_map(|line| line.split("auto-fit: ").nth(1))
        .map(|rest| rest.split(" --- ").next().unwrap_or(rest).trim().to_string());

    let blank: Vec<bool> = images.iter().map(|image| if video { is_blank_video(image) } else { is_blank(image) }).collect();
    let images_ok = !blank.iter().any(|b| *b);
    let stats: Vec<Option<PixelStats>> = images.iter().map(|image| pixel_stats(image)).collect();

    if video {
        let timing = video_timing(&log_text);
        let steps = plan.recipe.generate.steps.max(1);
        let receipt = serde_json::json!({
            "recipe": plan.id,
            "card": plan.card.name,
            "backend": plan.backend,
            "device": launch.device,
            "engine": engine,
            "budget_gb": args.budget_gb,
            "max_vram_gb": launch.max_vram_gb,
            "max_ram_gb": launch.max_ram_gb,
            "seed": args.seed,
            "ok": status.success() && timing.sampling_s.is_some() && images_ok,
            "clip": target,
            "clip_blank": blank[0],
            "frames": plan.recipe.generate.frames,
            "steps": steps,
            "wall_s": wall_s,
            "sampling_s": timing.sampling_s,
            "sampling_weight_load_s": timing.load_s,
            "warm_sampling_s": timing.warm_s(),
            "s_per_step": timing.warm_s().map(|w| (w / f64::from(steps) * 10.0).round() / 10.0),
            "generate_s": timing.generate_s,
            "vram_rise_mb": peaks.vram_mb.saturating_sub(base_vram),
            "min_free_ram_mb": peaks.min_free_ram_mb,
            "peak_process_ram_mb": peaks.resident_mb,
            "peak_process_private_mb": peaks.private_mb,
            "engine_plan": engine_plan,
        });
        std::fs::write(out.join("receipt.json"), serde_json::to_string_pretty(&receipt)?)?;
        println!("{}", serde_json::to_string_pretty(&receipt)?);
        if !status.success() {
            bail!("the engine exited with {status}; see {}", log_path.display());
        }
        if !images_ok {
            bail!("the engine reported success but the clip is missing or blank; this run does not count");
        }
        return Ok(());
    }

    let receipt = serde_json::json!({
        "recipe": plan.id,
        "card": plan.card.name,
        "backend": plan.backend,
        "device": launch.device,
        "engine": engine,
        "budget_gb": args.budget_gb,
        "max_vram_gb": launch.max_vram_gb,
        "max_ram_gb": launch.max_ram_gb,
        "seed": args.seed,
        "ok": status.success() && sampling.len() == 2 && images_ok,
        "images_blank": blank,
        "wall_s": wall_s,
        "first_image_sampling_s": sampling.first(),
        "warm_image_sampling_s": if sampling.len() == 2 { sampling.last() } else { None },
        "vram_rise_mb": peaks.vram_mb.saturating_sub(base_vram),
        "min_free_ram_mb": peaks.min_free_ram_mb,
        "peak_process_ram_mb": peaks.resident_mb,
        "peak_process_private_mb": peaks.private_mb,
        "pixel_stats": stats,
        "engine_plan": engine_plan,
    });
    std::fs::write(out.join("receipt.json"), serde_json::to_string_pretty(&receipt)?)?;
    println!("{}", serde_json::to_string_pretty(&receipt)?);
    if !status.success() {
        bail!("the engine exited with {status}; see {}", log_path.display());
    }
    if !images_ok {
        bail!("the engine reported success but an image is blank; this run does not count");
    }
    Ok(())
}

/// Times a video run's engine log reports. The diffusion weights load during the first
/// step, so that load is taken out of the sampling time to give the warm figure.
#[derive(Default, Debug, PartialEq)]
struct VideoTiming {
    sampling_s: Option<f64>,
    load_s: f64,
    generate_s: Option<f64>,
}

impl VideoTiming {
    fn warm_s(&self) -> Option<f64> {
        self.sampling_s.map(|s| ((s - self.load_s).max(0.0) * 10.0).round() / 10.0)
    }
}

fn seconds_after(line: &str, marker: &str) -> Option<f64> {
    line.split(marker).nth(1)?.split('s').next()?.trim().parse().ok()
}

fn video_timing(log: &str) -> VideoTiming {
    let mut timing = VideoTiming::default();
    let mut sampling = false;
    for line in log.split(['\n', '\r']) {
        if line.contains("generate_video ") && !line.contains("completed") {
            sampling = true;
        } else if let Some(s) = seconds_after(line, "sampling completed, taking ") {
            timing.sampling_s = Some(s);
            sampling = false;
        } else if let Some(s) = seconds_after(line, "generate_video completed in ") {
            timing.generate_s = Some(s);
        } else if sampling {
            if let Some(s) = seconds_after(line, "loading tensors completed, taking ") {
                timing.load_s += s;
            }
        }
    }
    timing
}

/// What the bench sampler saw while the engine ran.
#[derive(Default)]
struct Peaks {
    vram_mb: u64,
    min_free_ram_mb: u64,
    /// The engine process's resident memory (working set), mapped file pages included.
    resident_mb: u64,
    /// Memory the engine process owns outright (private bytes), which cannot be dropped back to a file.
    /// Only the operating system's own peak is used; it is unknown where that cannot be read.
    private_mb: Option<u64>,
}

/// Plain numbers to compare images by without looking at them.
#[derive(serde::Serialize, Debug, PartialEq)]
pub struct PixelStats {
    pub mean: f64,
    pub std: f64,
    /// Mean absolute difference between neighbouring pixels: near 0 for a flat or smeared image.
    pub edge: f64,
}

/// Mean, spread and edge strength of an image's luma.
pub fn pixel_stats(path: &Path) -> Option<PixelStats> {
    let file = std::fs::File::open(path).ok()?;
    let mut decoder = png::Decoder::new(file);
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().ok()?;
    let mut buffer = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buffer).ok()?;
    let (width, height, channels) = (info.width as usize, info.height as usize, info.color_type.samples());
    if width == 0 || height == 0 {
        return None;
    }
    let luma: Vec<f64> =
        buffer[..info.buffer_size()]
            .chunks_exact(channels)
            .map(|p| {
                if channels >= 3 {
                    0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64
                } else {
                    p[0] as f64
                }
            })
            .collect();
    let n = luma.len() as f64;
    let mean = luma.iter().sum::<f64>() / n;
    let std = (luma.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
    let (mut edge_sum, mut edge_n) = (0.0, 0usize);
    for y in 0..height {
        for x in 0..width {
            let v = luma[y * width + x];
            if x + 1 < width {
                edge_sum += (v - luma[y * width + x + 1]).abs();
                edge_n += 1;
            }
            if y + 1 < height {
                edge_sum += (v - luma[(y + 1) * width + x]).abs();
                edge_n += 1;
            }
        }
    }
    let round = |v: f64| (v * 100.0).round() / 100.0;
    Some(PixelStats { mean: round(mean), std: round(std), edge: round(edge_sum / edge_n.max(1) as f64) })
}

/// True when the file is missing, unreadable, or one flat colour.
/// An engine can exit 0 after writing a pure white image, so timing alone proves nothing.
pub fn is_blank(path: &Path) -> bool {
    let Ok(file) = std::fs::File::open(path) else {
        return true;
    };
    let Ok(mut reader) = png::Decoder::new(file).read_info() else {
        return true;
    };
    let mut buffer = vec![0u8; reader.output_buffer_size()];
    let Ok(info) = reader.next_frame(&mut buffer) else {
        return true;
    };
    let pixels = &buffer[..info.buffer_size()];
    let (min, max) = pixels.iter().fold((u8::MAX, u8::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    max.saturating_sub(min) < 8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_png(name: &str, pixels: &[u8]) -> PathBuf {
        let path = std::env::temp_dir().join(format!("rupokar_test_{}_{name}.png", std::process::id()));
        let mut encoder = png::Encoder::new(std::fs::File::create(&path).unwrap(), 4, 4);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.write_header().unwrap().write_image_data(pixels).unwrap();
        path
    }

    #[test]
    fn vulkan_on_intel_uses_the_graphics_queue() {
        assert_eq!(queue_env("vulkan", "Intel(R) Arc(TM) Pro B60 Graphics"), Some(("GGML_VK_ALLOW_GRAPHICS_QUEUE", "1")));
        assert_eq!(queue_env("vulkan", "NVIDIA GeForce RTX 4060 Ti"), None);
        assert_eq!(queue_env("cuda", "NVIDIA GeForce RTX 4060 Ti"), None);
    }

    #[test]
    fn a_white_image_is_blank() {
        let path = write_png("white", &[255u8; 48]);
        assert!(is_blank(&path));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_real_image_is_not_blank() {
        let pixels: Vec<u8> = (0..48).map(|i| (i * 5) as u8).collect();
        let path = write_png("real", &pixels);
        assert!(!is_blank(&path));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn pixel_stats_tell_flat_from_detailed() {
        let flat = write_png("flat", &[128u8; 48]);
        assert_eq!(pixel_stats(&flat), Some(PixelStats { mean: 128.0, std: 0.0, edge: 0.0 }));
        let checker: Vec<u8> = (0..16).flat_map(|i| [if (i % 4 + i / 4) % 2 == 0 { 0u8 } else { 255u8 }; 3]).collect();
        let checker = write_png("checker", &checker);
        let stats = pixel_stats(&checker).unwrap();
        assert!(stats.std > 100.0 && stats.edge > 200.0, "{stats:?}");
        assert_eq!(pixel_stats(Path::new("no_such_image.png")), None);
        let _ = std::fs::remove_file(flat);
        let _ = std::fs::remove_file(checker);
    }

    #[test]
    fn a_missing_image_is_blank() {
        assert!(is_blank(Path::new("no_such_image.png")));
    }

    #[test]
    fn video_timing_takes_the_weight_load_out_of_sampling() {
        let log = "[I] loading tensors completed, taking 0.20s (read) --- x\n\
                   [I] generate_video 864x480x56 --- video.cpp:2047\n\
                   [I] loading tensors completed, taking 104.12s (read: 102.22s) --- x\n\
                   |===| 8/8 - 44.37s/it\r[I] sampling completed, taking 461.47s --- video.cpp:2144\n\
                   [I] loading tensors completed, taking 21.65s --- x\n\
                   [I] generate_video completed in 530.65s --- video.cpp:2421\n";
        let timing = video_timing(log);
        assert_eq!(timing.sampling_s, Some(461.47));
        assert_eq!(timing.load_s, 104.12);
        assert_eq!(timing.generate_s, Some(530.65));
        assert_eq!(timing.warm_s(), Some(357.4));
        assert_eq!(video_timing("nothing").warm_s(), None);
    }

    #[test]
    fn clips_get_a_video_name_and_length() {
        assert_eq!(video_output(Path::new("out/a.png")), PathBuf::from("out/a.mp4"));
        assert_eq!(video_output(Path::new("out/a.webm")), PathBuf::from("out/a.webm"));
        let generate: recipe::Generate =
            toml::from_str("steps = 8\ncfg_scale = 1.0\nsampler = \"euler\"\nwidth = 864\nheight = 480\nframes = 56\nfps = 24").unwrap();
        assert_eq!(video_args(&generate), ["-M", "vid_gen", "--video-frames", "56", "--fps", "24"]);
        assert!(is_blank_video(Path::new("no_such_clip.mp4")));
    }

    #[test]
    fn several_images_are_numbered() {
        assert_eq!(output_files(Path::new("out/a.png"), 1), vec![PathBuf::from("out/a.png")]);
        let two = output_files(Path::new("out/a.png"), 2);
        assert_eq!(two, vec![PathBuf::from("out/a_0.png"), PathBuf::from("out/a_1.png")]);
    }
}
