//! Where things are on this machine. Nothing here is built in: every path comes
//! from `rupokar.toml`, the environment or the command line.

use anyhow::{bail, Context, Result};
use clap::Args;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const FILE_NAME: &str = "rupokar.toml";

/// The config file as written. Relative paths are relative to the file.
#[derive(Deserialize, Default, Debug)]
#[serde(deny_unknown_fields)]
pub struct FileConfig {
    /// Backend name -> `sd-cli` binary.
    #[serde(default)]
    pub engines: BTreeMap<String, PathBuf>,
    /// Backend name -> `sd-server` binary.
    #[serde(default)]
    pub servers: BTreeMap<String, PathBuf>,
    #[serde(default)]
    pub models: Vec<PathBuf>,
    pub recipes: Option<PathBuf>,
    pub output: Option<PathBuf>,
    /// LoRA folder, or several.
    pub loras: Option<Folders>,
    /// CPU threads the engine uses, model loading included (`-t`). Unset: the engine's own choice
    /// (all physical cores). Fewer can load faster from a slow or USB disk; measure with `bench`.
    pub threads: Option<u32>,
    /// The 3D generator (trellis2.c) used by `mesh` jobs.
    pub mesh: Option<MeshFile>,
}

/// The `[mesh]` section as written. Every key is optional: what is not named is discovered.
#[derive(Deserialize, Default, Debug)]
#[serde(deny_unknown_fields)]
pub struct MeshFile {
    /// `trellis2-image-to-gltf`, with or without the executable suffix.
    pub trellis2: Option<PathBuf>,
    /// `pixal3d-image-to-gltf`.
    pub pixal3d: Option<PathBuf>,
    /// Folder searched for both programs when they are not named.
    pub bin: Option<PathBuf>,
    /// Folders searched for the weight packages (TRELLIS.2, Pixal3D, DINOv3, BiRefNet).
    pub weights: Option<Folders>,
    pub trellis2_model: Option<PathBuf>,
    pub pixal3d_model: Option<PathBuf>,
    pub dino: Option<PathBuf>,
    pub birefnet: Option<PathBuf>,
    /// `--backend` of the generator (`cuda`, `vulkan`); unset: the build's own.
    pub backend: Option<String>,
    /// `--device` of the generator.
    pub device: Option<u32>,
    /// Minutes before a mesh job is stopped. Unset: 60.
    pub timeout_minutes: Option<u64>,
    /// Keep every model on the card between stages (faster, about 14 GB of VRAM). Unset: one at a time.
    pub keep_models_loaded: Option<bool>,
    /// Part of the name of the card `device` is (`B60`), for reading its free VRAM. Unset: the only discrete card.
    pub card: Option<String>,
    /// Free VRAM (GB) a Pixal3D job needs; with less it runs on TRELLIS.2 and says so. Unset: 14.
    pub pixal3d_min_free_gb: Option<f64>,
    /// The Hi3D refiner (`"refine": "hi3d"` in a mesh job): the Python that runs it, its `run_hi3d.py`, the Hi3D
    /// weights folder, the DINOv2-large and CLIP ViT-L/14 folders, and the torch device (`xpu`, `cuda`). All five
    /// paths must be named for the refiner to be offered.
    pub hi3d_python: Option<PathBuf>,
    pub hi3d_script: Option<PathBuf>,
    pub hi3d_model: Option<PathBuf>,
    pub hi3d_dino: Option<PathBuf>,
    pub hi3d_clip: Option<PathBuf>,
    pub hi3d_device: Option<String>,
}

/// Where the 3D generator and its weights are, as far as they were named. `mesh::find_*` discovers the rest.
#[derive(Debug, Clone, Default)]
pub struct MeshConfig {
    pub trellis2: Option<Sourced<PathBuf>>,
    pub pixal3d: Option<Sourced<PathBuf>>,
    pub bin: Option<Sourced<PathBuf>>,
    pub weights: Sourced<Vec<PathBuf>>,
    pub trellis2_model: Option<Sourced<PathBuf>>,
    pub pixal3d_model: Option<Sourced<PathBuf>>,
    pub dino: Option<Sourced<PathBuf>>,
    pub birefnet: Option<Sourced<PathBuf>>,
    pub backend: Option<String>,
    pub device: Option<u32>,
    pub timeout_minutes: Option<u64>,
    pub keep_models_loaded: bool,
    pub card: Option<String>,
    pub pixal3d_min_free_gb: Option<f64>,
    /// The Hi3D refiner: python, script, weights, DINOv2, CLIP (see [`MeshFile`]) and its torch device.
    pub hi3d: Option<[PathBuf; 5]>,
    pub hi3d_device: Option<String>,
}

/// One folder or a list of them.
#[derive(Deserialize, Debug)]
#[serde(untagged)]
pub enum Folders {
    One(PathBuf),
    Many(Vec<PathBuf>),
}

impl Folders {
    fn into_vec(self) -> Vec<PathBuf> {
        match self {
            Folders::One(path) => vec![path],
            Folders::Many(paths) => paths,
        }
    }
}

/// Command-line overrides, the last word on every value.
#[derive(Args, Default, Debug)]
pub struct Overrides {
    /// Config file to use instead of the one next to the executable or in the user config folder.
    #[arg(long, global = true, value_name = "FILE")]
    pub config: Option<PathBuf>,
    /// Engine binary for a backend, as BACKEND=PATH (e.g. cuda=path/to/sd-cli). Repeatable.
    #[arg(long, global = true, value_name = "BACKEND=PATH")]
    pub engine: Vec<String>,
    /// Server binary for a backend, as BACKEND=PATH (e.g. cuda=path/to/sd-server). Repeatable.
    #[arg(long, global = true, value_name = "BACKEND=PATH")]
    pub server: Vec<String>,
    /// Model folder. Repeatable; replaces the configured folders.
    #[arg(long, global = true, value_name = "DIR")]
    pub models: Vec<PathBuf>,
    /// Folder holding recipe files (*.toml).
    #[arg(long, global = true, value_name = "DIR")]
    pub recipes: Option<PathBuf>,
    /// Folder images are written to.
    #[arg(long, global = true, value_name = "DIR")]
    pub output_dir: Option<PathBuf>,
    /// LoRA folder for `serve`. Repeatable; replaces the configured folders.
    #[arg(long, global = true, value_name = "DIR")]
    pub loras: Vec<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Sourced<T> {
    pub value: T,
    pub source: String,
}

fn sourced<T>(value: T, source: impl Into<String>) -> Sourced<T> {
    Sourced { value, source: source.into() }
}

#[derive(Debug, Clone)]
pub struct Config {
    /// The config file that was read, and how it was found.
    pub file: Option<Sourced<PathBuf>>,
    pub engines: BTreeMap<String, Sourced<PathBuf>>,
    pub servers: BTreeMap<String, Sourced<PathBuf>>,
    pub models: Sourced<Vec<PathBuf>>,
    pub recipes: Sourced<PathBuf>,
    pub output: Sourced<PathBuf>,
    /// LoRA folders `serve` resolves job LoRAs in. Empty: the `loras` folder of each model folder.
    pub loras: Sourced<Vec<PathBuf>>,
    /// Engine CPU threads (`-t`), when set.
    pub threads: Sourced<Option<u32>>,
    /// The 3D generator for `mesh` jobs.
    pub mesh: MeshConfig,
}

impl Config {
    /// Options every engine start gets from the configuration.
    pub fn engine_args(&self) -> Vec<String> {
        match self.threads.value {
            Some(n) => vec!["-t".into(), n.to_string()],
            None => Vec::new(),
        }
    }
}

/// The first config file that exists: the one named explicitly, the one next
/// to the executable, then the one in the user config folder.
pub fn find_file(
    explicit: Option<Sourced<PathBuf>>,
    exe_dir: Option<&Path>,
    user_dir: Option<&Path>,
) -> Result<Option<Sourced<PathBuf>>> {
    if let Some(explicit) = explicit {
        if !explicit.value.is_file() {
            bail!("config file not found: {} ({})", explicit.value.display(), explicit.source);
        }
        return Ok(Some(explicit));
    }
    let candidates = [(exe_dir, "next to the executable"), (user_dir, "user config folder")];
    for (dir, how) in candidates {
        if let Some(path) = dir.map(|d| d.join(FILE_NAME)).filter(|p| p.is_file()) {
            return Ok(Some(sourced(path, how)));
        }
    }
    Ok(None)
}

fn backend_path(text: &str, option: &str) -> Result<(String, PathBuf)> {
    match text.split_once('=') {
        Some((backend, path)) if !backend.is_empty() && !path.is_empty() => {
            Ok((backend.to_lowercase(), PathBuf::from(path)))
        }
        _ => bail!("{option} takes BACKEND=PATH, for example {option} cuda=path/to/binary; got `{text}`"),
    }
}

/// Later layers win: defaults, config file, environment, command line.
pub fn resolve(
    file: Option<(Sourced<PathBuf>, FileConfig)>,
    env: &BTreeMap<String, String>,
    cli: &Overrides,
    exe_dir: Option<&Path>,
) -> Result<Config> {
    let default_recipes = exe_dir.map(|d| d.join("recipes")).filter(|p| p.is_dir()).unwrap_or_else(|| "recipes".into());
    let mut config = Config {
        file: None,
        engines: BTreeMap::new(),
        servers: BTreeMap::new(),
        models: sourced(Vec::new(), "not set"),
        recipes: sourced(default_recipes, "default"),
        output: sourced(PathBuf::from("."), "default, the current folder"),
        loras: sourced(Vec::new(), "not set"),
        threads: sourced(None, "not set, the engine's own choice"),
        mesh: MeshConfig::default(),
    };

    if let Some((found, file)) = file {
        const SOURCE: &str = "config file";
        let base = found.value.parent().map(Path::to_path_buf).unwrap_or_default();
        let at = |path: PathBuf| sourced(base.join(path), SOURCE);
        config.engines.extend(file.engines.into_iter().map(|(k, v)| (k.to_lowercase(), at(v))));
        config.servers.extend(file.servers.into_iter().map(|(k, v)| (k.to_lowercase(), at(v))));
        if !file.models.is_empty() {
            config.models = sourced(file.models.into_iter().map(|p| base.join(p)).collect(), SOURCE);
        }
        if let Some(path) = file.recipes {
            config.recipes = at(path);
        }
        if let Some(path) = file.output {
            config.output = at(path);
        }
        if let Some(loras) = file.loras {
            config.loras = sourced(loras.into_vec().into_iter().map(|p| base.join(p)).collect(), SOURCE);
        }
        if let Some(threads) = file.threads.filter(|n| *n > 0) {
            config.threads = sourced(Some(threads), SOURCE);
        }
        if let Some(mesh) = file.mesh {
            let (at, list) = (&at, |f: Folders| f.into_vec().into_iter().map(|p| base.join(p)).collect::<Vec<_>>());
            let m = &mut config.mesh;
            m.trellis2 = mesh.trellis2.map(at);
            m.pixal3d = mesh.pixal3d.map(at);
            m.bin = mesh.bin.map(at);
            if let Some(weights) = mesh.weights {
                m.weights = sourced(list(weights), SOURCE);
            }
            m.trellis2_model = mesh.trellis2_model.map(at);
            m.pixal3d_model = mesh.pixal3d_model.map(at);
            m.dino = mesh.dino.map(at);
            m.birefnet = mesh.birefnet.map(at);
            m.backend = mesh.backend.filter(|b| !b.is_empty());
            m.device = mesh.device;
            m.timeout_minutes = mesh.timeout_minutes.filter(|n| *n > 0);
            m.keep_models_loaded = mesh.keep_models_loaded.unwrap_or(false);
            m.card = mesh.card.filter(|c| !c.trim().is_empty());
            m.pixal3d_min_free_gb = mesh.pixal3d_min_free_gb.filter(|g| *g >= 0.0);
            m.hi3d = match (mesh.hi3d_python, mesh.hi3d_script, mesh.hi3d_model, mesh.hi3d_dino, mesh.hi3d_clip) {
                (Some(python), Some(script), Some(model), Some(dino), Some(clip)) => Some([python, script, model, dino, clip].map(|p| base.join(p))),
                _ => None,
            };
            m.hi3d_device = mesh.hi3d_device.filter(|d| !d.trim().is_empty());
        }
        config.file = Some(found);
    }

    for (name, value) in env.iter().filter(|(_, v)| !v.is_empty()) {
        let source = format!("environment {name}");
        if let Some(backend) = name.strip_prefix("RUPOKAR_ENGINE_") {
            config.engines.insert(backend.to_lowercase(), sourced(value.into(), source));
        } else if let Some(backend) = name.strip_prefix("RUPOKAR_SERVER_") {
            config.servers.insert(backend.to_lowercase(), sourced(value.into(), source));
        } else {
            match name.as_str() {
                "RUPOKAR_MESH_TRELLIS2" => config.mesh.trellis2 = Some(sourced(value.into(), source)),
                "RUPOKAR_MESH_PIXAL3D" => config.mesh.pixal3d = Some(sourced(value.into(), source)),
                "RUPOKAR_MESH_BIN" => config.mesh.bin = Some(sourced(value.into(), source)),
                "RUPOKAR_MESH_WEIGHTS" => config.mesh.weights = sourced(std::env::split_paths(value).collect(), source),
                "RUPOKAR_MESH_BACKEND" => config.mesh.backend = Some(value.clone()),
                "RUPOKAR_MODELS" => config.models = sourced(std::env::split_paths(value).collect(), source),
                "RUPOKAR_RECIPES" => config.recipes = sourced(value.into(), source),
                "RUPOKAR_OUTPUT" => config.output = sourced(value.into(), source),
                "RUPOKAR_LORAS" => config.loras = sourced(std::env::split_paths(value).collect(), source),
                "RUPOKAR_THREADS" => {
                    let n: u32 = value
                        .trim()
                        .parse()
                        .map_err(|_| anyhow::anyhow!("{source}: `{value}` is not a thread count"))?;
                    config.threads = sourced((n > 0).then_some(n), source);
                }
                _ => {}
            }
        }
    }

    const CLI: &str = "command line";
    for text in &cli.engine {
        let (backend, path) = backend_path(text, "--engine")?;
        config.engines.insert(backend, sourced(path, CLI));
    }
    for text in &cli.server {
        let (backend, path) = backend_path(text, "--server")?;
        config.servers.insert(backend, sourced(path, CLI));
    }
    if !cli.models.is_empty() {
        config.models = sourced(cli.models.clone(), CLI);
    }
    if let Some(path) = &cli.recipes {
        config.recipes = sourced(path.clone(), CLI);
    }
    if let Some(path) = &cli.output_dir {
        config.output = sourced(path.clone(), CLI);
    }
    if !cli.loras.is_empty() {
        config.loras = sourced(cli.loras.clone(), CLI);
    }
    Ok(config)
}

/// Read the real environment and files.
pub fn load(cli: &Overrides) -> Result<Config> {
    let env: BTreeMap<String, String> = std::env::vars().filter(|(k, _)| k.starts_with("RUPOKAR_")).collect();
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
    let explicit = match (&cli.config, env.get("RUPOKAR_CONFIG").filter(|v| !v.is_empty())) {
        (Some(path), _) => Some(sourced(path.clone(), "command line")),
        (None, Some(path)) => Some(sourced(PathBuf::from(path), "environment RUPOKAR_CONFIG")),
        (None, None) => None,
    };
    let found = find_file(explicit, exe_dir.as_deref(), user_dir().as_deref())?;
    let file = match found {
        Some(found) => {
            let text = std::fs::read_to_string(&found.value)
                .with_context(|| format!("could not read {}", found.value.display()))?;
            let parsed: FileConfig =
                toml::from_str(&text).with_context(|| format!("{} is not valid", found.value.display()))?;
            Some((found, parsed))
        }
        None => None,
    };
    resolve(file, &env, cli, exe_dir.as_deref())
}

/// `%APPDATA%\rupokar` on Windows, `$XDG_CONFIG_HOME/rupokar` or `~/.config/rupokar` elsewhere.
fn user_dir() -> Option<PathBuf> {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    let base = if cfg!(windows) {
        var("APPDATA")
    } else {
        var("XDG_CONFIG_HOME").or_else(|| var("HOME").map(|home| home.join(".config")))
    };
    base.map(|dir| dir.join("rupokar"))
}

/// A configured binary, with the platform's executable suffix added when the file needs it.
pub fn binary(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        return Some(path.to_path_buf());
    }
    let suffix = std::env::consts::EXE_SUFFIX;
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    Some(PathBuf::from(name)).filter(|p| !suffix.is_empty() && p.is_file())
}

impl Config {
    fn binary_for(&self, map: &BTreeMap<String, Sourced<PathBuf>>, what: &str, backend: &str) -> Result<PathBuf> {
        let Some(entry) = map.get(&backend.to_lowercase()) else {
            bail!("no {what} is configured for the {backend} backend. {}", self.hint());
        };
        binary(&entry.value)
            .with_context(|| format!("{what} for {backend} not found at {} ({})", entry.value.display(), entry.source))
    }

    /// The `sd-cli` binary for a backend.
    pub fn engine(&self, backend: &str) -> Result<PathBuf> {
        self.binary_for(&self.engines, "engine", backend)
    }

    /// The `sd-server` binary for a backend.
    pub fn server(&self, backend: &str) -> Result<PathBuf> {
        self.binary_for(&self.servers, "server", backend)
    }

    fn hint(&self) -> String {
        match &self.file {
            Some(file) => format!("Add it to {}.", file.value.display()),
            None => format!("Put a {FILE_NAME} next to the executable; `rupokar config` shows what is set."),
        }
    }

    /// What `rupokar config` prints: every value and where it came from.
    pub fn report(&self) -> String {
        let mut lines = Vec::new();
        let mut line = |key: &str, path: &Path, source: &str, exists: bool| {
            let missing = if exists { "" } else { "  NOT FOUND" };
            lines.push(format!("{key:<15} {}  [{source}]{missing}", path.display()));
        };
        match &self.file {
            Some(file) => line("config file", &file.value, &file.source, true),
            None => line(
                "config file",
                Path::new("none"),
                "looked next to the executable and in the user config folder",
                true,
            ),
        }
        line("recipes", &self.recipes.value, &self.recipes.source, self.recipes.value.is_dir());
        line("output", &self.output.value, &self.output.source, true);
        if self.models.value.is_empty() {
            line("models", Path::new("none"), "not set", true);
        }
        for path in &self.models.value {
            line("models", path, &self.models.source, path.is_dir());
        }
        for path in &self.loras.value {
            line("loras", path, &self.loras.source, path.is_dir());
        }
        let threads = self.threads.value.map_or("engine default".to_string(), |n| n.to_string());
        line("threads", Path::new(&threads), &self.threads.source, true);
        for (what, map) in [("engine", &self.engines), ("server", &self.servers)] {
            if map.is_empty() {
                line(what, Path::new("none"), "not set", true);
            }
            for (backend, entry) in map {
                line(&format!("{what} {backend}"), &entry.value, &entry.source, binary(&entry.value).is_some());
            }
        }
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rupokar_cfg_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn file(text: &str) -> Option<(Sourced<PathBuf>, FileConfig)> {
        Some((sourced(PathBuf::from("base").join(FILE_NAME), "next to the executable"), toml::from_str(text).unwrap()))
    }

    const TEXT: &str = "recipes = \"r\"\noutput = \"out\"\nmodels = [\"m1\", \"m2\"]\n[engines]\ncuda = \"e/sd-cli\"\nVulkan = \"v/sd-cli\"\n[servers]\ncuda = \"e/sd-server\"\n";

    #[test]
    fn the_file_next_to_the_executable_wins_over_the_user_folder() {
        let (exe, user) = (temp("exe"), temp("user"));
        std::fs::write(user.join(FILE_NAME), "").unwrap();
        let found = find_file(None, Some(&exe), Some(&user)).unwrap().unwrap();
        assert_eq!(found.value, user.join(FILE_NAME));
        std::fs::write(exe.join(FILE_NAME), "").unwrap();
        let found = find_file(None, Some(&exe), Some(&user)).unwrap().unwrap();
        assert_eq!((found.value, found.source.as_str()), (exe.join(FILE_NAME), "next to the executable"));
        let _ = (std::fs::remove_dir_all(exe), std::fs::remove_dir_all(user));
    }

    #[test]
    fn an_explicit_config_file_must_exist() {
        let exe = temp("explicit");
        std::fs::write(exe.join(FILE_NAME), "").unwrap();
        let missing = sourced(exe.join("other.toml"), "command line");
        assert!(find_file(Some(missing), Some(&exe), None).is_err());
        let _ = std::fs::remove_dir_all(exe);
    }

    #[test]
    fn no_file_and_no_overrides_leaves_only_defaults() {
        let config = resolve(None, &BTreeMap::new(), &Overrides::default(), None).unwrap();
        assert!(config.engines.is_empty() && config.models.value.is_empty());
        assert_eq!(config.recipes, sourced(PathBuf::from("recipes"), "default"));
        assert!(config.engine("cuda").is_err());
    }

    #[test]
    fn file_paths_are_relative_to_the_file() {
        let config = resolve(file(TEXT), &BTreeMap::new(), &Overrides::default(), None).unwrap();
        let base = Path::new("base");
        assert_eq!(config.engines["cuda"], sourced(base.join("e/sd-cli"), "config file"));
        assert_eq!(config.engines["vulkan"].value, base.join("v/sd-cli"));
        assert_eq!(config.servers["cuda"].value, base.join("e/sd-server"));
        assert_eq!(config.models.value, vec![base.join("m1"), base.join("m2")]);
        assert_eq!(config.recipes.value, base.join("r"));
        assert_eq!(config.output.value, base.join("out"));
    }

    #[test]
    fn environment_beats_the_file_and_the_command_line_beats_both() {
        let models = std::env::join_paths(["x", "y"]).unwrap().into_string().unwrap();
        let env: BTreeMap<String, String> = [
            ("RUPOKAR_ENGINE_CUDA", "env/sd-cli"),
            ("RUPOKAR_SERVER_VULKAN", "env/sd-server"),
            ("RUPOKAR_MODELS", models.as_str()),
            ("RUPOKAR_RECIPES", "env-recipes"),
            ("RUPOKAR_OUTPUT", ""),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();

        let config = resolve(file(TEXT), &env, &Overrides::default(), None).unwrap();
        assert_eq!(config.engines["cuda"], sourced(PathBuf::from("env/sd-cli"), "environment RUPOKAR_ENGINE_CUDA"));
        assert_eq!(config.engines["vulkan"].source, "config file");
        assert_eq!(config.servers["vulkan"].value, PathBuf::from("env/sd-server"));
        assert_eq!(config.models.value, vec![PathBuf::from("x"), PathBuf::from("y")]);
        assert_eq!(config.recipes.source, "environment RUPOKAR_RECIPES");
        assert_eq!(config.output.source, "config file", "an empty variable is not an override");

        let cli = Overrides {
            engine: vec!["CUDA=cli/sd-cli".into()],
            models: vec!["cli-models".into()],
            recipes: Some("cli-recipes".into()),
            output_dir: Some("cli-out".into()),
            ..Overrides::default()
        };
        let config = resolve(file(TEXT), &env, &cli, None).unwrap();
        assert_eq!(config.engines["cuda"], sourced(PathBuf::from("cli/sd-cli"), "command line"));
        assert_eq!(config.models, sourced(vec![PathBuf::from("cli-models")], "command line"));
        assert_eq!(config.recipes.value, PathBuf::from("cli-recipes"));
        assert_eq!(config.output.value, PathBuf::from("cli-out"));
        assert_eq!(config.servers["cuda"].source, "config file");
    }

    #[test]
    fn one_or_several_lora_folders() {
        let one = resolve(file("loras = \"l\""), &BTreeMap::new(), &Overrides::default(), None).unwrap();
        assert_eq!(one.loras.value, vec![Path::new("base").join("l")]);
        let many = resolve(file("loras = [\"a\", \"b\"]"), &BTreeMap::new(), &Overrides::default(), None).unwrap();
        assert_eq!(many.loras.value, vec![Path::new("base").join("a"), Path::new("base").join("b")]);
        let cli = Overrides { loras: vec!["c".into()], ..Overrides::default() };
        let config = resolve(file("loras = \"l\""), &BTreeMap::new(), &cli, None).unwrap();
        assert_eq!(config.loras, sourced(vec![PathBuf::from("c")], "command line"));
        assert!(resolve(None, &BTreeMap::new(), &Overrides::default(), None).unwrap().loras.value.is_empty());
    }

    #[test]
    fn threads_come_from_the_file_or_the_environment_and_reach_the_engine() {
        let config = resolve(file("threads = 2"), &BTreeMap::new(), &Overrides::default(), None).unwrap();
        assert_eq!(config.engine_args(), vec!["-t".to_string(), "2".to_string()]);
        let env = BTreeMap::from([("RUPOKAR_THREADS".to_string(), "3".to_string())]);
        let config = resolve(file("threads = 2"), &env, &Overrides::default(), None).unwrap();
        assert_eq!(config.engine_args(), vec!["-t".to_string(), "3".to_string()]);
        assert!(resolve(None, &BTreeMap::new(), &Overrides::default(), None).unwrap().engine_args().is_empty());
        let bad = BTreeMap::from([("RUPOKAR_THREADS".to_string(), "many".to_string())]);
        assert!(resolve(None, &bad, &Overrides::default(), None).is_err());
    }

    #[test]
    fn a_malformed_engine_override_is_an_error() {
        let cli = Overrides { engine: vec!["path/only".into()], ..Overrides::default() };
        assert!(resolve(None, &BTreeMap::new(), &cli, None).is_err());
    }

    #[test]
    fn unknown_keys_in_the_file_are_rejected() {
        assert!(toml::from_str::<FileConfig>("engine = \"x\"").is_err());
    }

    #[test]
    fn the_report_names_every_source() {
        let report = resolve(file(TEXT), &BTreeMap::new(), &Overrides::default(), None).unwrap().report();
        assert!(report.contains("engine cuda") && report.contains("[config file]") && report.contains("NOT FOUND"));
    }
}
