//! A recipe is data: which files a model needs, what it is good for, how to
//! sample it, and what was measured.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::cell::OnceCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
pub struct Recipe {
    pub name: String,
    /// What the recipe is for, e.g. "draft" or "quality". Free-form; `run --role` picks by it.
    #[serde(default)]
    pub roles: Vec<String>,
    /// Engine option name (without the dashes) -> the file to pass to it.
    pub files: BTreeMap<String, FileSpec>,
    pub generate: Generate,
    #[serde(default)]
    pub measured: Vec<Measured>,
    /// What the model can do: `txt2img`, `img2img`, `inpaint`, `edit`, `t2v`, `i2v`, `flf2v`, `ref2v`, `music`.
    /// Left out: the picture tasks, with `edit` when the recipe has the `edit` role.
    #[serde(default)]
    pub tasks: Vec<String>,
    /// The model's largest sigma (1.0 for flow models), for jobs that send sigmas as fractions of it.
    pub sigma_max: Option<f64>,
    /// Present for a music model run by audio.cpp; its `[files]` then hold one `model` file.
    #[serde(default)]
    pub audio: Option<AudioSpec>,
}

/// How audio.cpp runs a music recipe.
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct AudioSpec {
    /// audio.cpp's model family, e.g. `ace_step`.
    pub family: String,
    /// The family's task route, e.g. `text2music`.
    pub route: String,
    /// Length when a job gives none, in seconds.
    pub seconds: f64,
    /// The lyrics that ask the model for no vocals.
    pub instrumental_lyrics: String,
    /// `key=value` options passed as `--load-option`, `--session-option` and `--request-option`.
    pub load_options: Vec<String>,
    pub session_options: Vec<String>,
    pub request_options: Vec<String>,
}

/// One exact path relative to a model folder, or patterns tried in order.
/// In a pattern `*` matches within a folder name, `**` across folders, `?` one character.
#[derive(Deserialize)]
#[serde(untagged)]
pub enum FileSpec {
    Path(String),
    Patterns(Vec<String>),
}

impl FileSpec {
    fn entries(&self) -> &[String] {
        match self {
            FileSpec::Path(path) => std::slice::from_ref(path),
            FileSpec::Patterns(patterns) => patterns,
        }
    }
}

#[derive(Deserialize)]
pub struct Generate {
    pub steps: u32,
    pub cfg_scale: f32,
    pub sampler: String,
    /// Picture size; a music recipe leaves them out.
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    #[serde(default)]
    pub flash_attention: bool,
    /// Video recipes: frame count and frame rate of a `run`/`bench` clip.
    #[serde(default)]
    pub frames: u32,
    #[serde(default)]
    pub fps: u32,
}

/// One measured run. `budget_gb` is the VRAM budget given to the engine,
/// `vram_gb` what the job really took, `ram_gb` the system RAM it needed free.
#[derive(Deserialize, Clone, Debug)]
pub struct Measured {
    pub date: String,
    pub card: String,
    /// Text a detected GPU name must contain for this entry to apply to it.
    pub gpu_match: String,
    pub backend: String,
    pub engine: String,
    pub budget_gb: u32,
    pub warm_s: f64,
    pub vram_gb: f64,
    #[serde(default)]
    pub ram_gb: f64,
    pub label: String,
    /// Engine options this setting was measured with, passed unchanged (e.g. `["--mmap"]`).
    #[serde(default)]
    pub engine_args: Vec<String>,
    /// Environment the engine was measured with (e.g. `{ SD_DISABLE_OS_VRAM_PROBE = "1" }`).
    /// A variable already set by the user wins.
    #[serde(default)]
    pub engine_env: BTreeMap<String, String>,
}

impl Measured {
    pub fn applies_to(&self, gpu_name: &str) -> bool {
        gpu_name.to_lowercase().contains(&self.gpu_match.to_lowercase())
    }

    /// The setting's RAM must come out of free RAM with the floor still free after it.
    pub fn fits(&self, usable_vram_gb: f64, free_ram_gb: f64) -> bool {
        self.vram_gb <= usable_vram_gb && self.ram_gb + crate::choose::RAM_FLOOR_GB <= free_ram_gb
    }
}

/// The picture tasks every image model can do.
pub const PICTURE_TASKS: [&str; 3] = ["txt2img", "img2img", "inpaint"];
pub const VIDEO_TASKS: [&str; 4] = ["t2v", "i2v", "flf2v", "ref2v"];

impl Generate {
    /// Defaults for a file set that has no recipe; a job's own values replace them.
    pub fn fallback() -> Self {
        Generate {
            steps: 20,
            cfg_scale: 5.0,
            sampler: "euler".into(),
            width: 1024,
            height: 1024,
            flash_attention: false,
            frames: 0,
            fps: 0,
        }
    }
}

impl Recipe {
    pub fn has_role(&self, role: &str) -> bool {
        self.roles.iter().any(|r| r.eq_ignore_ascii_case(role))
    }

    /// The tasks the recipe declares, or the ones derived from its roles.
    pub fn task_list(&self) -> Vec<String> {
        if !self.tasks.is_empty() {
            return self.tasks.iter().map(|task| task.to_lowercase()).collect();
        }
        let mut tasks: Vec<String> = PICTURE_TASKS.iter().map(|task| task.to_string()).collect();
        if self.has_role("edit") {
            tasks.push("edit".into());
        }
        tasks
    }

    pub fn can(&self, task: &str) -> bool {
        self.task_list().iter().any(|t| t.eq_ignore_ascii_case(task))
    }

    /// A recipe that makes clips: it declares a video task and no picture task.
    pub fn is_video(&self) -> bool {
        let tasks = self.task_list();
        tasks.iter().any(|t| VIDEO_TASKS.contains(&t.as_str())) && !tasks.iter().any(|t| PICTURE_TASKS.contains(&t.as_str()))
    }

    /// Fastest setting measured on this kind of card that fits the usable VRAM and free RAM.
    pub fn best_fit(&self, gpu_name: &str, usable_vram_gb: f64, free_ram_gb: f64) -> Option<&Measured> {
        self.measured
            .iter()
            .filter(|m| m.applies_to(gpu_name) && m.fits(usable_vram_gb, free_ram_gb))
            .min_by(|a, b| a.warm_s.total_cmp(&b.warm_s))
    }
}

/// Case-insensitive match of a relative path against a pattern, `/` as the separator.
pub fn glob_match(pattern: &str, path: &str) -> bool {
    fn matches(pattern: &[char], path: &[char]) -> bool {
        match pattern {
            [] => path.is_empty(),
            ['*', '*', '/', rest @ ..] => {
                // `**/` also matches no folder at all.
                matches(rest, path) || path.iter().enumerate().any(|(i, c)| *c == '/' && matches(rest, &path[i + 1..]))
            }
            ['*', '*', rest @ ..] => (0..=path.len()).any(|i| matches(rest, &path[i..])),
            ['*', rest @ ..] => {
                let limit = path.iter().position(|c| *c == '/').unwrap_or(path.len());
                (0..=limit).any(|i| matches(rest, &path[i..]))
            }
            ['?', rest @ ..] => matches!(path, [c, tail @ ..] if *c != '/' && matches(rest, tail)),
            [p, rest @ ..] => matches!(path, [c, tail @ ..] if c == p && matches(rest, tail)),
        }
    }
    let normal = |text: &str| -> Vec<char> { text.replace('\\', "/").to_lowercase().chars().collect() };
    matches(&normal(pattern), &normal(path))
}

/// The model folders, searched in the order they are configured.
pub struct ModelDirs {
    roots: Vec<PathBuf>,
    /// Relative paths of every file under each root, listed on first use.
    listing: OnceCell<Vec<Vec<String>>>,
}

impl ModelDirs {
    pub fn new(roots: &[PathBuf]) -> Self {
        ModelDirs { roots: roots.to_vec(), listing: OnceCell::new() }
    }

    fn listing(&self) -> &Vec<Vec<String>> {
        self.listing.get_or_init(|| {
            let list = |root: &PathBuf| {
                let mut files = Vec::new();
                walk(root, String::new(), 8, &mut files);
                files.sort();
                files
            };
            self.roots.iter().map(list).collect()
        })
    }

    /// The first entry that names an existing file: each entry is tried in every folder before the next.
    pub fn find(&self, spec: &FileSpec) -> Option<PathBuf> {
        for entry in spec.entries() {
            if !entry.contains(['*', '?']) {
                if let Some(path) = self.roots.iter().map(|root| root.join(entry)).find(|p| p.is_file()) {
                    return Some(path);
                }
                continue;
            }
            for (root, files) in self.roots.iter().zip(self.listing()) {
                if let Some(relative) = files.iter().find(|file| glob_match(entry, file)) {
                    return Some(root.join(relative));
                }
            }
        }
        None
    }

    /// Every file of a recipe as (engine option, path), or a note naming what is missing.
    pub fn resolve(&self, recipe: &Recipe) -> Result<Vec<(String, PathBuf)>, String> {
        if self.roots.is_empty() {
            return Err("no model folder is configured".into());
        }
        let mut found = Vec::new();
        let mut missing = Vec::new();
        for (option, spec) in &recipe.files {
            match self.find(spec) {
                Some(path) => found.push((option.clone(), path)),
                None => missing.push(format!("{option} ({})", spec.entries().first().map_or("", String::as_str))),
            }
        }
        if missing.is_empty() {
            Ok(found)
        } else {
            Err(format!("model files not found: {}", missing.join(", ")))
        }
    }
}

fn walk(dir: &Path, prefix: String, depth: u32, files: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_string) else { continue };
        let relative = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
        let path = entry.path();
        if path.is_dir() {
            if depth > 0 {
                walk(&path, relative, depth - 1, files);
            }
        } else {
            files.push(relative);
        }
    }
}

pub fn load(recipes_dir: &Path, id: &str) -> Result<Recipe> {
    let path = recipes_dir.join(format!("{id}.toml"));
    let text = std::fs::read_to_string(&path).with_context(|| format!("no recipe at {}", path.display()))?;
    toml::from_str(&text).with_context(|| format!("recipe {} is not valid", path.display()))
}

pub fn load_all(recipes_dir: &Path) -> Result<BTreeMap<String, Recipe>> {
    let mut recipes = BTreeMap::new();
    let Ok(entries) = std::fs::read_dir(recipes_dir) else { return Ok(recipes) };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("toml") {
            continue;
        }
        if let Some(id) = path.file_stem().and_then(|s| s.to_str()) {
            recipes.insert(id.to_string(), load(recipes_dir, id)?);
        }
    }
    Ok(recipes)
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A recipe with the given roles and (budget, warm_s, vram_gb, ram_gb) tiers measured on `gpu_match`.
    pub fn recipe_with(roles: &[&str], gpu_match: &str, backend: &str, tiers: &[(u32, f64, f64, f64)]) -> Recipe {
        let mut text = format!(
            "name = \"test\"\nroles = {roles:?}\n[files]\ndiffusion-model = \"unet/m.gguf\"\nvae = [\"vae/v.safetensors\", \"**/v*.safetensors\"]\n[generate]\nsteps = 8\ncfg_scale = 1.0\nsampler = \"euler\"\nwidth = 768\nheight = 768\n"
        );
        for (budget, warm, vram, ram) in tiers {
            text.push_str(&format!(
                "[[measured]]\ndate = \"d\"\ncard = \"c\"\ngpu_match = \"{gpu_match}\"\nbackend = \"{backend}\"\nengine = \"e\"\nbudget_gb = {budget}\nwarm_s = {warm}\nvram_gb = {vram}\nram_gb = {ram}\nlabel = \"Supported\"\n"
            ));
        }
        toml::from_str(&text).unwrap()
    }

    fn recipe() -> Recipe {
        recipe_with(&["draft"], "RTX", "cuda", &[(16, 5.0, 9.0, 2.0), (4, 14.0, 4.4, 4.0)])
    }

    fn model_dir(name: &str, files: &[&str]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rupokar_models_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for file in files {
            let path = dir.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "x").unwrap();
        }
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn picks_the_fastest_setting_that_fits() {
        assert_eq!(recipe().best_fit("NVIDIA GeForce RTX 4060 Ti", 12.0, 8.0).unwrap().budget_gb, 16);
    }

    #[test]
    fn falls_back_to_the_small_budget_on_a_small_card() {
        assert_eq!(recipe().best_fit("NVIDIA GeForce RTX 4060 Ti", 6.0, 8.0).unwrap().budget_gb, 4);
    }

    #[test]
    fn nothing_fits_without_enough_vram_or_ram() {
        assert!(recipe().best_fit("NVIDIA GeForce RTX 4060 Ti", 3.0, 8.0).is_none());
        assert!(recipe().best_fit("NVIDIA GeForce RTX 4060 Ti", 6.0, 3.0).is_none());
    }

    #[test]
    fn ignores_settings_measured_on_another_kind_of_card() {
        assert!(recipe().best_fit("Intel(R) Arc(TM) Pro B60 Graphics", 20.0, 16.0).is_none());
    }

    #[test]
    fn roles_match_without_regard_to_case() {
        assert!(recipe().has_role("Draft"));
        assert!(!recipe().has_role("quality"));
    }

    #[test]
    fn glob_patterns() {
        assert!(glob_match("unet/*.gguf", "unet/model-Q5.gguf"));
        assert!(glob_match("UNET/Model-*", "unet\\model-Q5.gguf"));
        assert!(!glob_match("*.gguf", "unet/model.gguf"), "* stays inside one folder");
        assert!(glob_match("**/model*.gguf", "a/b/model-Q5.gguf"));
        assert!(glob_match("**/model*.gguf", "model-Q5.gguf"), "**/ also matches the top folder");
        assert!(glob_match("vae/**", "vae/x/y.safetensors"));
        assert!(glob_match("m?.gguf", "m1.gguf") && !glob_match("m?.gguf", "m12.gguf"));
        assert!(!glob_match("**/model.gguf", "a/other-model.gguf"));
    }

    #[test]
    fn an_exact_path_is_found_in_a_later_model_folder() {
        let (first, second) = (model_dir("exact1", &[]), model_dir("exact2", &["unet/m.gguf"]));
        let dirs = ModelDirs::new(&[first.clone(), second.clone()]);
        assert_eq!(dirs.find(&FileSpec::Path("unet/m.gguf".into())), Some(second.join("unet/m.gguf")));
        assert_eq!(dirs.find(&FileSpec::Path("unet/other.gguf".into())), None);
        let _ = (std::fs::remove_dir_all(first), std::fs::remove_dir_all(second));
    }

    #[test]
    fn patterns_are_tried_in_order_and_find_a_moved_or_renamed_file() {
        let first = model_dir("pat1", &["other/moved/m-v2.gguf", "unet/a-fallback.gguf"]);
        let second = model_dir("pat2", &["unet/m.gguf"]);
        let dirs = ModelDirs::new(&[first.clone(), second.clone()]);
        let spec = |patterns: &[&str]| FileSpec::Patterns(patterns.iter().map(|p| p.to_string()).collect());
        // The exact entry comes first, so the second folder wins over a looser match in the first.
        assert_eq!(dirs.find(&spec(&["unet/m.gguf", "**/m*.gguf"])), Some(second.join("unet/m.gguf")));
        // Renamed and relocated: only the pattern finds it.
        assert_eq!(dirs.find(&spec(&["unet/gone.gguf", "**/m-v*.gguf"])), Some(first.join("other/moved/m-v2.gguf")));
        assert_eq!(dirs.find(&spec(&["nope/*.gguf"])), None);
        let _ = (std::fs::remove_dir_all(first), std::fs::remove_dir_all(second));
    }

    #[test]
    fn a_recipe_with_a_missing_file_says_which() {
        let dir = model_dir("missing", &["unet/m.gguf"]);
        let dirs = ModelDirs::new(std::slice::from_ref(&dir));
        let note = dirs.resolve(&recipe()).unwrap_err();
        assert!(note.contains("vae") && !note.contains("diffusion-model"), "{note}");
        std::fs::create_dir_all(dir.join("deep")).unwrap();
        std::fs::write(dir.join("deep/v-renamed.safetensors"), "x").unwrap();
        let files = ModelDirs::new(std::slice::from_ref(&dir)).resolve(&recipe()).unwrap();
        assert_eq!(files[0], ("diffusion-model".to_string(), dir.join("unet/m.gguf")));
        assert_eq!(files[1], ("vae".to_string(), dir.join("deep/v-renamed.safetensors")));
        assert!(ModelDirs::new(&[]).resolve(&recipe()).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_setting_keeps_the_engine_options_it_was_measured_with() {
        let mut text = String::from(
            "name = \"t\"
[files]
diffusion-model = \"m.gguf\"
[generate]
steps = 8
cfg_scale = 1.0
sampler = \"euler\"
width = 768
height = 768
",
        );
        text.push_str(
            "[[measured]]
date = \"d\"
card = \"c\"
gpu_match = \"RTX\"
backend = \"cuda\"
engine = \"e\"
budget_gb = 6
warm_s = 9.0
vram_gb = 5.5
ram_gb = 3.0
label = \"Supported\"
engine_args = [\"--mmap\"]
",
        );
        let recipe: Recipe = toml::from_str(&text).unwrap();
        assert_eq!(recipe.measured[0].engine_args, vec!["--mmap".to_string()]);
        assert!(recipe_with(&["draft"], "RTX", "cuda", &[(4, 1.0, 1.0, 1.0)]).measured[0].engine_args.is_empty());
    }

    #[test]
    fn tasks_are_declared_or_derived_from_roles() {
        let plain = recipe();
        assert!(plain.can("txt2img") && plain.can("inpaint") && !plain.can("edit") && !plain.can("t2v"));
        let editor = recipe_with(&["edit"], "RTX", "cuda", &[]);
        assert!(editor.can("edit") && editor.can("img2img"));
        let mut video = recipe_with(&["video"], "RTX", "cuda", &[]);
        video.tasks = vec!["T2V".into(), "i2v".into()];
        assert!(video.can("t2v") && video.can("i2v") && !video.can("txt2img"));
        assert_eq!(plain.sigma_max, None);
    }

    #[test]
    fn shipped_recipes_parse_and_have_roles() {
        let recipes = load_all(Path::new(env!("CARGO_MANIFEST_DIR")).join("recipes").as_path()).unwrap();
        assert!(!recipes.is_empty());
        for (id, recipe) in &recipes {
            assert!(!recipe.roles.is_empty(), "{id} has no roles");
            if recipe.audio.is_some() {
                assert_eq!(recipe.task_list(), ["music"], "{id} is a music recipe");
                assert!(recipe.files.contains_key("model"), "{id} has no model package");
                continue;
            }
            assert!(recipe.files.contains_key("diffusion-model"), "{id} has no diffusion-model");
            assert_eq!(recipe.sigma_max, Some(1.0), "{id} is a flow model");
        }
    }
}
