//! What engine a job needs. At submission, from files alone: the recipes that
//! can do the job (or an ad-hoc file set), its ControlNet, LoRAs and upscaler.
//! In the queue, when the job's turn comes: the card, budget and setting, with
//! the free memory of that moment.

use super::contract::{check_name, refuse, FileKind, Job, Mode, ModelFile, Refusal};
use crate::config::Config;
use crate::machine::Machine;
use crate::recipe::{self, FileSpec, Generate, ModelDirs, Recipe};
use crate::run::{self, Common, Plan};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const MODEL_EXTENSIONS: [&str; 7] = ["gguf", "safetensors", "sft", "ckpt", "pt", "pth", "bin"];
const LORA_EXTENSIONS: [&str; 5] = ["safetensors", "gguf", "pt", "ckpt", "sft"];

/// The VRAM budget for a file set nothing was measured with, when no recipe gives a smaller one.
pub const ADHOC_BUDGET_GB: f64 = 4.0;

/// Card and budget limits `serve` was started with.
#[derive(Clone, Default)]
pub struct Limits {
    pub card: Option<String>,
    pub budget_gb: Option<f64>,
}

pub enum Models {
    /// Recipes that can do the job; the plan picks the fastest that fits.
    Recipes(BTreeMap<String, Recipe>),
    /// Files no recipe covers: engine option -> file.
    AdHoc { files: Vec<(String, PathBuf)>, sigma_max: Option<f64> },
    /// No model needed (upscaling): whatever engine runs, or one without a model.
    Any,
}

/// A LoRA to place: its index in `params.lora`, the file, and its path in the staging folder.
pub struct LoraFile {
    pub index: usize,
    pub source: PathBuf,
    pub staged: String,
}

/// What a job needs from the engine, settled at submission.
pub struct Want {
    pub models: Models,
    pub control_net: Option<PathBuf>,
    pub loras: Vec<LoraFile>,
    pub upscaler: Option<PathBuf>,
}

/// The engine that runs now: what it was started with.
#[derive(Clone, Debug, PartialEq)]
pub struct Loaded {
    pub recipe: Option<String>,
    pub files: Vec<(String, PathBuf)>,
    pub control_net: Option<PathBuf>,
    pub sigma_max: Option<f64>,
}

impl Loaded {
    /// The recipe id, or what an ad-hoc set is called in the run log.
    pub fn label(&self) -> String {
        self.recipe.clone().unwrap_or_else(|| "ad-hoc".into())
    }
}

impl Want {
    /// True when the running engine can take the job as it is, so it is not reloaded.
    pub fn fits(&self, loaded: &Loaded) -> bool {
        let net = self.control_net.is_none() || self.control_net == loaded.control_net;
        let models = match &self.models {
            Models::Recipes(recipes) => loaded.recipe.as_ref().is_some_and(|id| recipes.contains_key(id)),
            Models::AdHoc { files, .. } => loaded.recipe.is_none() && &loaded.files == files,
            Models::Any => true,
        };
        net && models
    }
}

/// The ComfyUI folders each kind of file usually sits in, tried before any other folder.
fn folders(kind: FileKind) -> &'static [&'static str] {
    match kind {
        FileKind::Checkpoint => &["checkpoints"],
        FileKind::DiffusionModel => &["diffusion_models", "unet"],
        FileKind::TextEncoder => &["text_encoders", "clip"],
        FileKind::Vae => &["vae"],
        FileKind::ControlNet => &["controlnet", "control_net"],
        FileKind::UpscaleModel => &["upscale_models"],
    }
}

fn has_extension(name: &str, extensions: &[&str]) -> bool {
    Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| extensions.contains(&e.to_lowercase().as_str()))
}

/// Patterns for a file named without its extension: in its usual folders first, then anywhere.
fn spec_for(folders: &[&str], name: &str, extensions: &[&str]) -> FileSpec {
    let mut names = vec![name.to_string()];
    if !has_extension(name, extensions) {
        names = extensions.iter().map(|ext| format!("{name}.{ext}")).collect();
    }
    let mut patterns = Vec::new();
    for folder in folders {
        patterns.extend(names.iter().map(|file| format!("{folder}/{file}")));
    }
    if folders.is_empty() {
        patterns.extend(names.iter().cloned());
    }
    patterns.extend(names.iter().map(|file| format!("**/{file}")));
    FileSpec::Patterns(patterns)
}

fn find_model(models: &ModelDirs, kind: FileKind, name: &str) -> Option<PathBuf> {
    models.find(&spec_for(folders(kind), name, &MODEL_EXTENSIONS))
}

/// The last part of a name or path, without extension, in lower case.
fn stem(name: &str) -> String {
    let file = name.replace('\\', "/");
    let file = file.rsplit('/').next().unwrap_or("");
    let path = Path::new(file);
    let known = has_extension(file, &MODEL_EXTENSIONS);
    let stem = if known { path.file_stem().and_then(|s| s.to_str()).unwrap_or(file) } else { file };
    stem.to_lowercase()
}

/// The engine option for a text encoder, by its file name and the loader's type.
pub fn encoder_option(model_type: Option<&str>, name: &str) -> Option<&'static str> {
    let file = stem(name);
    if file.contains("clip_l") || file.contains("clip-l") {
        return Some("clip_l");
    }
    if file.contains("clip_g") || file.contains("clip-g") {
        return Some("clip_g");
    }
    if file.contains("t5") {
        return Some("t5xxl");
    }
    if ["qwen", "llama", "gemma", "mistral", "glm", "phi"].iter().any(|word| file.contains(word)) {
        return Some("llm");
    }
    match model_type.map(str::to_lowercase).as_deref() {
        Some(
            "qwen_image" | "lumina2" | "flux2" | "hidream" | "hunyuan_image" | "hunyuan_video" | "omnigen2" | "ovis"
            | "minimax",
        ) => Some("llm"),
        Some("wan" | "chroma" | "ltxv" | "mochi" | "pixart") => Some("t5xxl"),
        _ => None,
    }
}

fn is_model_file(file: &ModelFile) -> bool {
    matches!(file.kind, FileKind::Checkpoint | FileKind::DiffusionModel | FileKind::TextEncoder | FileKind::Vae)
}

/// True when the recipe's files are all present and include every model file the job named.
fn has_files(recipe: &Recipe, models: &ModelDirs, files: &[&ModelFile]) -> bool {
    let wanted: BTreeSet<String> = files.iter().map(|file| stem(&file.name)).collect();
    match models.resolve(recipe) {
        Ok(found) => {
            let have: BTreeSet<String> = found.iter().map(|(_, path)| stem(&path.to_string_lossy())).collect();
            wanted.is_subset(&have)
        }
        Err(_) => false,
    }
}

/// Recipes whose files are all present and include every model file the job named.
fn recipes_with_files(
    recipes: BTreeMap<String, Recipe>,
    models: &ModelDirs,
    files: &[&ModelFile],
) -> BTreeMap<String, Recipe> {
    recipes.into_iter().filter(|(_, recipe)| has_files(recipe, models, files)).collect()
}

/// A file set for files no recipe covers, or a refusal naming what is missing or unknown.
fn adhoc_files(models: &ModelDirs, files: &[&ModelFile]) -> Result<Vec<(String, PathBuf)>, Refusal> {
    let mut set: Vec<(String, PathBuf)> = Vec::new();
    let mut missing = Vec::new();
    for file in files {
        let option = match file.kind {
            FileKind::Checkpoint => "model",
            FileKind::DiffusionModel => "diffusion-model",
            FileKind::Vae => "vae",
            _ => match encoder_option(file.model_type.as_deref(), &file.name) {
                Some(option) => option,
                None => {
                    let kind = file.model_type.as_deref().unwrap_or("no type");
                    return Err(refuse(
                        "unsupported_model",
                        format!("no engine option takes the text encoder `{}` ({kind})", file.name),
                    ));
                }
            },
        };
        if set.iter().any(|(taken, _)| taken == option) {
            return Err(refuse("unsupported_model", format!("two files want the engine option `{option}`")));
        }
        match find_model(models, file.kind, &file.name) {
            Some(path) => set.push((option.to_string(), path)),
            None => missing.push(file.name.clone()),
        }
    }
    if !missing.is_empty() {
        return Err(refuse("model_not_found", format!("model files not found: {}", missing.join(", "))));
    }
    Ok(set)
}

/// Flow models (those with an LLM or T5 text encoder) count sigmas from 1.0.
fn adhoc_sigma_max(files: &[(String, PathBuf)]) -> Option<f64> {
    files.iter().any(|(option, _)| option == "llm" || option == "t5xxl").then_some(1.0)
}

fn recipe_models(config: &Config, job: &Job, models: &ModelDirs) -> Result<Models, Refusal> {
    let task = job.task.name();
    let named: Vec<&ModelFile> = job.model.files.iter().filter(|file| is_model_file(file)).collect();
    let (mut recipes, by_files) = if job.model.role.is_some() || job.model.recipe.is_some() {
        let recipes = run::recipes_for(config, job.model.recipe.as_deref(), job.model.role.as_deref())
            .map_err(|e| refuse("unknown_model", format!("{e:#}")))?;
        // Among a role's recipes, those with the files the workflow named come first,
        // so a loaded recipe of the same role does not stand in for the named model.
        let mut recipes = recipes;
        let main_named = named.iter().any(|f| matches!(f.kind, FileKind::Checkpoint | FileKind::DiffusionModel));
        if job.model.role.is_some() && main_named && recipes.values().any(|recipe| has_files(recipe, models, &named)) {
            recipes.retain(|_, recipe| has_files(recipe, models, &named));
        }
        (recipes, false)
    } else if named.iter().any(|f| matches!(f.kind, FileKind::Checkpoint | FileKind::DiffusionModel)) {
        let all = recipe::load_all(&config.recipes.value).map_err(|e| refuse("invalid_recipe", format!("{e:#}")))?;
        let matching = recipes_with_files(all, models, &named);
        if matching.is_empty() {
            let files = adhoc_files(models, &named)?;
            let sigma_max = adhoc_sigma_max(&files);
            if job.sigmas_relative && sigma_max.is_none() {
                return Err(refuse(
                    "unsupported_sigmas",
                    "the model's largest sigma is not known, so relative sigmas cannot be used",
                ));
            }
            return Ok(Models::AdHoc { files, sigma_max });
        }
        (matching, true)
    } else {
        return Err(refuse("invalid_model", "name a role, a recipe, or the model files"));
    };
    let ids = |recipes: &BTreeMap<String, Recipe>| recipes.keys().cloned().collect::<Vec<_>>().join(", ");
    let before = ids(&recipes);
    recipes.retain(|_, recipe| recipe.can(task));
    if recipes.is_empty() {
        let what = if by_files { "the recipes with these files" } else { "the recipes asked for" };
        return Err(refuse("unsupported_task", format!("{what} ({before}) cannot do `{task}`")));
    }
    if job.sigmas_relative {
        recipes.retain(|_, recipe| recipe.sigma_max.is_some());
        if recipes.is_empty() {
            return Err(refuse(
                "unsupported_sigmas",
                format!("no recipe among {before} gives `sigma_max`, so relative sigmas cannot be used"),
            ));
        }
    }
    Ok(Models::Recipes(recipes))
}

/// Folders LoRAs are looked for in: the configured ones, or the `loras` folder of each model folder.
fn lora_roots(config: &Config) -> Vec<PathBuf> {
    if !config.loras.value.is_empty() {
        return config.loras.value.clone();
    }
    config.models.value.iter().map(|dir| dir.join("loras")).collect()
}

fn job_loras(config: &Config, params: &Value) -> Result<Vec<LoraFile>, Refusal> {
    let Some(list) = params.get("lora") else { return Ok(Vec::new()) };
    let list = list.as_array().ok_or_else(|| refuse("invalid_params", "`params.lora` must be a list"))?;
    let roots = lora_roots(config);
    let dirs = ModelDirs::new(&roots);
    let (mut found, mut missing) = (Vec::new(), Vec::new());
    for (index, entry) in list.iter().enumerate() {
        let name = entry
            .get("path")
            .or_else(|| entry.get("name"))
            .and_then(Value::as_str)
            .ok_or_else(|| refuse("invalid_params", "each LoRA needs a `path`"))?;
        check_name("LoRA", name)?;
        if let Some(raw_strength) = entry.get("multiplier").or_else(|| entry.get("strength")).filter(|v| !v.is_null()) {
            let val = raw_strength
                .as_f64()
                .ok_or_else(|| refuse("invalid_params", format!("LoRA `{name}` strength must be a number")))?;
            if !val.is_finite() || val.abs() > 10.0 {
                return Err(refuse(
                    "invalid_params",
                    format!("LoRA `{name}` strength `{val}` must be finite and within [-10, 10]"),
                ));
            }
        }
        let Some(source) = dirs.find(&spec_for(&[], name, &LORA_EXTENSIONS)) else {
            missing.push(name.to_string());
            continue;
        };
        let staged = roots
            .iter()
            .find_map(|root| source.strip_prefix(root).ok())
            .map(|relative| relative.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|| source.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default());
        found.push(LoraFile { index, source, staged });
    }
    if !missing.is_empty() {
        let places: Vec<String> = roots.iter().map(|root| root.display().to_string()).collect();
        return Err(refuse(
            "lora_not_found",
            format!("LoRAs not found: {} (looked in {})", missing.join(", "), places.join(", ")),
        ));
    }
    Ok(found)
}

/// Settle what a job needs, or refuse it.
pub fn want(config: &Config, job: &Job) -> Result<Want, Refusal> {
    let models = ModelDirs::new(&config.models.value);
    let named = |kind: FileKind| job.model.files.iter().find(|file| file.kind == kind).map(|file| file.name.clone());
    let mut want = Want { models: Models::Any, control_net: None, loras: Vec::new(), upscaler: None };
    if job.mode == Mode::Upscale {
        let name = job.params.get("upscaler").and_then(Value::as_str).map(str::to_string);
        let Some(name) = name.or_else(|| named(FileKind::UpscaleModel)) else {
            return Err(refuse("invalid_params", "an upscale job names its upscaler in `params.upscaler`"));
        };
        check_name("upscaler", &name)?;
        let path = find_model(&models, FileKind::UpscaleModel, &name)
            .ok_or_else(|| refuse("model_not_found", format!("upscaler not found: {name}")))?;
        want.upscaler = Some(path);
        return Ok(want);
    }
    want.models = recipe_models(config, job, &models)?;
    if job.mode == Mode::AudioGen {
        let Models::Recipes(recipes) = &want.models else {
            return Err(refuse("invalid_model", "a music job names a role, a recipe or a music model's file"));
        };
        if let Some(recipe) = recipes.values().next() {
            super::audio::request(&job.params, recipe)?;
        }
        return Ok(want);
    }
    if job.mode == Mode::VidGen {
        if let Models::Recipes(recipes) = &want.models {
            let native_only = !recipes.is_empty()
                && recipes.values().all(|r| {
                    !r.measured.is_empty() && r.measured.iter().all(|m| crate::native_video::is_native_backend(&m.backend))
                });
            if native_only {
                if let Some(recipe) = recipes.values().next() {
                    crate::native_video::parse_job_request(job.task, &job.params, recipe)?;
                }
            }
        }
    }
    if let Some(name) = job.control_net.clone().or_else(|| named(FileKind::ControlNet)) {
        let path = find_model(&models, FileKind::ControlNet, &name)
            .ok_or_else(|| refuse("model_not_found", format!("ControlNet not found: {name}")))?;
        want.control_net = Some(path);
    }
    want.loras = job_loras(config, &job.params)?;
    Ok(want)
}

/// A recipe for a file set nothing was measured with.
fn adhoc_recipe(sigma_max: Option<f64>) -> Recipe {
    Recipe {
        name: "ad-hoc file set".into(),
        roles: Vec::new(),
        files: BTreeMap::new(),
        generate: Generate::fallback(),
        measured: Vec::new(),
        tasks: Vec::new(),
        sigma_max,
        audio: None,
    }
}

/// Card, backend and budget for a file set with no measured setting: the card with the most free
/// VRAM, the backend recipes were measured with there, and the smallest budget measured there.
fn adhoc_plan(
    config: &Config,
    files: Vec<(String, PathBuf)>,
    sigma_max: Option<f64>,
    limits: &Limits,
    mut machine: Machine,
    has_server: &dyn Fn(&str) -> bool,
) -> Result<Plan, String> {
    run::wanted_cards(&mut machine.gpus, limits.card.as_ref());
    let index = (0..machine.gpus.len())
        .max_by(|a, b| machine.gpus[*a].free_gb().unwrap_or(0.0).total_cmp(&machine.gpus[*b].free_gb().unwrap_or(0.0)))
        .ok_or("no card found to run on; `rupokar doctor` lists the cards")?;
    let (card, card_nth) = run::take_card(&mut machine.gpus, index);
    let recipes = recipe::load_all(&config.recipes.value).unwrap_or_default();
    let tiers: Vec<&recipe::Measured> = recipes
        .values()
        .flat_map(|recipe| recipe.measured.iter())
        .filter(|tier| tier.applies_to(&card.name) && has_server(&tier.backend))
        .collect();
    let backend = match tiers.iter().min_by(|a, b| a.warm_s.total_cmp(&b.warm_s)) {
        Some(tier) => tier.backend.to_lowercase(),
        None if config.servers.len() == 1 => config.servers.keys().next().cloned().unwrap_or_default(),
        None => {
            return Err(format!(
                "nothing measured on {} says which backend to use; name the card's server only",
                card.name
            ))
        }
    };
    let measured =
        tiers.iter().filter(|tier| tier.backend.eq_ignore_ascii_case(&backend)).map(|tier| f64::from(tier.budget_gb));
    let budget = measured.fold(ADHOC_BUDGET_GB, f64::min);
    let budget_gb = Some(limits.budget_gb.map_or(budget, |limit| limit.min(budget)));
    println!("chose   an ad-hoc file set on {} with {backend}, at the smallest budget measured there", card.name);
    Ok(Plan {
        id: "ad-hoc".into(),
        recipe: adhoc_recipe(sigma_max),
        files,
        backend,
        card,
        card_nth,
        budget_gb,
        ram_gb: 0.0,
        engine_args: Vec::new(),
        engine_env: Default::default(),
    })
}

/// The plan for a job's turn: the setting that fits the machine as it is now.
pub fn plan(config: &Config, models: Models, limits: &Limits, machine: Machine) -> Result<Plan, String> {
    let has_server = |backend: &str| {
        let key = backend.to_lowercase();
        config.servers.contains_key(&key)
            || (crate::native_video::is_native_backend(&key) && config.engines.contains_key(&key))
    };
    match models {
        Models::Recipes(recipes) => {
            let common = Common {
                recipe: None,
                role: None,
                card: limits.card.clone(),
                budget_gb: limits.budget_gb,
                extra: Vec::new(),
            };
            run::plan_among(config, recipes, &common, machine, &has_server).map_err(|e| format!("{e:#}"))
        }
        Models::AdHoc { files, sigma_max } => adhoc_plan(config, files, sigma_max, limits, machine, &has_server),
        Models::Any => adhoc_plan(config, Vec::new(), None, limits, machine, &has_server),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_encoders_map_to_engine_options() {
        assert_eq!(encoder_option(None, "clip/clip_l"), Some("clip_l"));
        assert_eq!(encoder_option(Some("sd3"), "clip_g.safetensors"), Some("clip_g"));
        assert_eq!(encoder_option(Some("wan"), "umt5_xxl_fp8"), Some("t5xxl"));
        assert_eq!(encoder_option(Some("qwen_image"), "text_encoders/Qwen2.5-VL-7B"), Some("llm"));
        assert_eq!(encoder_option(Some("lumina2"), "encoder"), Some("llm"));
        assert_eq!(encoder_option(Some("minimax"), "molmo2-8b-h3"), Some("llm"));
        assert_eq!(encoder_option(Some("stable_diffusion"), "mystery"), None);
    }

    #[test]
    fn stems_drop_folders_and_known_extensions() {
        assert_eq!(stem("sub/folder/Model-Q5"), "model-q5");
        assert_eq!(stem("sub\\x\\model.v2.gguf"), "model.v2");
        assert_eq!(stem("model.v2"), "model.v2");
    }

    #[test]
    fn patterns_try_usual_folders_first() {
        let FileSpec::Patterns(patterns) = spec_for(&["vae"], "flux/ae", &["safetensors"]) else { panic!() };
        assert_eq!(patterns, vec!["vae/flux/ae.safetensors", "**/flux/ae.safetensors"]);
        let FileSpec::Patterns(patterns) = spec_for(&[], "x.gguf", &["gguf"]) else { panic!() };
        assert_eq!(patterns, vec!["x.gguf", "**/x.gguf"]);
    }

    #[test]
    fn a_running_engine_fits_when_it_has_what_the_job_needs() {
        let loaded = Loaded { recipe: Some("a".into()), files: Vec::new(), control_net: None, sigma_max: None };
        let recipes: BTreeMap<String, Recipe> = [("a".to_string(), adhoc_recipe(None))].into_iter().collect();
        let want = |models, net: Option<&str>| Want {
            models,
            control_net: net.map(PathBuf::from),
            loras: vec![],
            upscaler: None,
        };
        assert!(want(Models::Recipes(recipes), None).fits(&loaded));
        assert!(!want(Models::Any, Some("cn")).fits(&loaded));
        assert!(want(Models::Any, None).fits(&loaded));
        let adhoc = Models::AdHoc { files: vec![("model".into(), "m".into())], sigma_max: None };
        assert!(!want(adhoc, None).fits(&loaded));
    }
}
