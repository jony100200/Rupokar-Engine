//! `rupokar pack`: a folder and a zip that work where they are unzipped.

use crate::config::{self, Config};
use anyhow::{bail, Context, Result};
use clap::Args;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Args)]
pub struct PackArgs {
    /// Folder to assemble; the zip is written next to it under the same name.
    /// Default: `rupokar-<version>-<os>-<arch>` in the output folder.
    #[arg(long)]
    pub out: Option<PathBuf>,
}

const LICENSE: &str = include_str!("../LICENSE");
const README: &str = include_str!("../README.md");
const FEATURES: &str = include_str!("../FEATURES.md");
const GUIDE: &str = include_str!("../docs/IMAGE_PROMPTING_GUIDE.md");
const START: &str = include_str!("../docs/GETTING_STARTED.md");
const MODEL_SOURCES: &str = include_str!("../docs/MODEL_DOWNLOADS.md");
const ROADMAP: &str = include_str!("../ROADMAP.md");
const RELEASE_NOTES: &str = include_str!("../RELEASE_NOTES.md");
const MODELS_MANIFEST: &str = include_str!("../integrations/models-manifest.toml");
const ENGINE_LICENSES: &str = include_str!("../engine/LICENSES.txt");

/// One file of the package: where it comes from and where it goes, relative to the package folder.
enum Source {
    File(PathBuf),
    Text(String),
}

struct Entry {
    to: String,
    from: Source,
    executable: bool,
}

fn is_library(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_lowercase();
    name.ends_with(".dll") || name.ends_with(".so") || name.contains(".so.") || name.ends_with(".dylib")
}

/// The sample config of the package: every path relative to the file, so the folder works wherever it lands.
fn sample_config(engines: &BTreeMap<String, String>, servers: &BTreeMap<String, String>) -> String {
    let table = |name: &str, entries: &BTreeMap<String, String>| {
        let mut text = format!("\n[{name}]\n");
        for (backend, path) in entries {
            text.push_str(&format!("{backend} = \"{path}\"\n"));
        }
        text
    };
    let mut text = String::from(
        "# Paths are relative to this file. Put your model files in `models`,\n# or list the folders that already hold them.\nmodels = [\"models\"]\nrecipes = \"recipes\"\noutput = \"output\"\n",
    );
    text.push_str(&table("engines", engines));
    if !servers.is_empty() {
        text.push_str(&table("servers", servers));
    }
    text
}

/// Everything that goes into the package.
fn entries(host: &Path, config: &Config) -> Result<Vec<Entry>> {
    if config.engines.is_empty() {
        bail!("no engine is configured, so there is nothing to pack; `rupokar config` shows what is set");
    }
    let file_name = |path: &Path| -> Result<String> {
        let name = path.file_name().and_then(|n| n.to_str());
        name.map(str::to_string).with_context(|| format!("{} has no usable file name", path.display()))
    };
    let mut entries = vec![Entry { to: file_name(host)?, from: Source::File(host.to_path_buf()), executable: true }];
    let (mut engines, mut servers) = (BTreeMap::new(), BTreeMap::new());
    let mut seen = std::collections::BTreeSet::new();
    for (table, configured, label) in
        [(&mut engines, &config.engines, "engine"), (&mut servers, &config.servers, "server")]
    {
        for (backend, entry) in configured {
            let binary = config::binary(&entry.value)
                .with_context(|| format!("{label} for {backend} not found at {}", entry.value.display()))?;
            let bin_name = file_name(&binary)?;
            let bin_stem = binary
                .file_stem()
                .and_then(|s| s.to_str())
                .with_context(|| format!("{} has no usable file stem", binary.display()))?;
            let folder = format!("engine/{backend}");
            entries.push(Entry {
                to: format!("{folder}/{bin_name}"),
                from: Source::File(binary.clone()),
                executable: true,
            });
            table.insert(backend.clone(), format!("{folder}/{bin_stem}"));
            // The libraries that sit beside the binary travel with it.
            let beside = binary.parent().map(Path::to_path_buf).unwrap_or_default();
            for library in std::fs::read_dir(&beside).into_iter().flatten().flatten().map(|e| e.path()) {
                if library.is_file() && is_library(&library) {
                    let to = format!("{folder}/{}", file_name(&library)?);
                    if seen.insert(to.clone()) {
                        entries.push(Entry { to, from: Source::File(library), executable: false });
                    }
                }
            }
        }
    }
    let recipes = &config.recipes.value;
    let mut found = 0;
    for recipe in std::fs::read_dir(recipes).into_iter().flatten().flatten().map(|e| e.path()) {
        if recipe.extension().and_then(|e| e.to_str()) == Some("toml") {
            entries.push(Entry {
                to: format!("recipes/{}", file_name(&recipe)?),
                from: Source::File(recipe),
                executable: false,
            });
            found += 1;
        }
    }
    if found == 0 {
        bail!("no recipes in {}", recipes.display());
    }
    let text = |to: &str, text: &str| Entry { to: to.into(), from: Source::Text(text.into()), executable: false };
    entries.push(text("LICENSE", LICENSE));
    entries.push(text("README.md", README));
    entries.push(text("FEATURES.md", FEATURES));
    entries.push(text("docs/IMAGE_PROMPTING_GUIDE.md", GUIDE));
    entries.push(text("docs/GETTING_STARTED.md", START));
    entries.push(text("docs/MODEL_DOWNLOADS.md", MODEL_SOURCES));
    entries.push(text("ROADMAP.md", ROADMAP));
    entries.push(text("RELEASE_NOTES.md", RELEASE_NOTES));
    entries.push(text("integrations/comfyui/README.md", include_str!("../integrations/comfyui/README.md")));
    entries.push(text("integrations/comfyui/__init__.py", include_str!("../integrations/comfyui/__init__.py")));
    entries.push(text("integrations/comfyui/nodes.py", include_str!("../integrations/comfyui/nodes.py")));
    entries.push(text("integrations/comfyui/workflows/t2v_talking_4gb.json", include_str!("../integrations/comfyui/workflows/t2v_talking_4gb.json")));
    entries.push(text("integrations/comfyui/workflows/ref2v_character_4gb.json", include_str!("../integrations/comfyui/workflows/ref2v_character_4gb.json")));
    entries.push(text("integrations/comfyui/workflows/flf2v_chainer_4gb.json", include_str!("../integrations/comfyui/workflows/flf2v_chainer_4gb.json")));
    entries.push(text("models-manifest.toml", MODELS_MANIFEST));
    entries.push(text("engine/LICENSES.txt", ENGINE_LICENSES));
    entries.push(text(config::FILE_NAME, &sample_config(&engines, &servers)));
    entries.push(text("models/README.txt", "Put model files here, in the folders the recipes name.\n"));
    entries.sort_by(|a, b| a.to.cmp(&b.to));
    Ok(entries)
}

/// Write the entries as a folder and as a zip holding that folder.
fn write(entries: &[Entry], folder: &Path, zip_path: &Path) -> Result<()> {
    if folder.exists() && std::fs::read_dir(folder).map(|mut d| d.next().is_some()).unwrap_or(true) {
        bail!("{} already exists and is not empty; remove it or pick another --out", folder.display());
    }
    let top = folder.file_name().and_then(|n| n.to_str()).context("the package folder needs a name")?;
    let archive =
        std::fs::OpenOptions::new().write(true).create_new(true).open(zip_path)
            .with_context(|| format!("could not create {} (choose a new output name if it already exists)", zip_path.display()))?;
    let mut zip = zip::ZipWriter::new(archive);
    for entry in entries {
        let target = folder.join(&entry.to);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        match &entry.from {
            Source::File(from) => {
                std::fs::copy(from, &target).with_context(|| format!("could not copy {}", from.display()))?;
            }
            Source::Text(text) => std::fs::write(&target, text)?,
        }
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated)
            .large_file(true)
            .unix_permissions(if entry.executable { 0o755 } else { 0o644 });
        zip.start_file(format!("{top}/{}", entry.to), options)?;
        std::io::copy(&mut std::fs::File::open(&target)?, &mut zip)?;
    }
    zip.finish()?;
    Ok(())
}

/// `<folder>.zip`, whatever dots the folder name has.
fn zip_beside(folder: &Path) -> PathBuf {
    let mut name = folder.as_os_str().to_owned();
    name.push(".zip");
    PathBuf::from(name)
}

pub fn pack(config: &Config, args: PackArgs) -> Result<()> {
    let host = std::env::current_exe().context("could not find the running executable")?;
    let folder = args.out.unwrap_or_else(|| {
        let name = format!("rupokar-{}-{}-{}", env!("CARGO_PKG_VERSION"), std::env::consts::OS, std::env::consts::ARCH);
        config.output.value.join(name)
    });
    let zip_path = zip_beside(&folder);
    let entries = entries(&host, config)?;
    write(&entries, &folder, &zip_path)?;
    for entry in &entries {
        println!("  {}", entry.to);
    }
    println!("packed  {} and {}", folder.display(), zip_path.display());
    println!("note    libraries beside each engine binary are included; a runtime installed elsewhere");
    println!("        on this machine (CUDA, the Vulkan loader) is not, and must be on the target machine.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{resolve, FileConfig, Overrides};

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rupokar_pack_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn put(path: PathBuf) -> PathBuf {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "x").unwrap();
        path
    }

    #[test]
    fn the_sample_config_is_valid_and_relative() {
        let engines = [("cuda".to_string(), "engine/cuda/sd-cli".to_string())].into_iter().collect();
        let text = sample_config(&engines, &BTreeMap::new());
        let parsed: FileConfig = toml::from_str(&text).unwrap();
        assert_eq!(parsed.engines["cuda"], PathBuf::from("engine/cuda/sd-cli"));
        assert!(parsed.servers.is_empty());
        assert!(parsed.models.iter().chain(parsed.recipes.iter()).chain(parsed.output.iter()).all(|p| p.is_relative()));
    }

    #[test]
    fn a_package_holds_the_host_engines_libraries_recipes_and_a_working_config() {
        let source = temp("source");
        let suffix = std::env::consts::EXE_SUFFIX;
        let host = put(source.join(format!("rupokar{suffix}")));
        let cli = put(source.join(format!("build/sd-cli{suffix}")));
        let server = put(source.join(format!("build/sd-server{suffix}")));
        put(source.join("build/runtime.dll"));
        put(source.join("build/notes.txt"));
        put(source.join("recipes/one.toml"));
        let overrides = Overrides {
            engine: vec![format!("cuda={}", cli.with_extension("").display())],
            server: vec![format!("cuda={}", server.display())],
            recipes: Some(source.join("recipes")),
            ..Overrides::default()
        };
        let config = resolve(None, &BTreeMap::new(), &overrides, None).unwrap();

        let entries = entries(&host, &config).unwrap();
        let names: Vec<&str> = entries.iter().map(|e| e.to.as_str()).collect();
        for expected in [
            "LICENSE",
            "README.md",
            "docs/IMAGE_PROMPTING_GUIDE.md",
        "ROADMAP.md",
        "RELEASE_NOTES.md",
            "docs/GETTING_STARTED.md",
            "docs/MODEL_DOWNLOADS.md",
            "integrations/comfyui/nodes.py",
            "integrations/comfyui/workflows/t2v_talking_4gb.json",
            "integrations/comfyui/workflows/ref2v_character_4gb.json",
            "integrations/comfyui/workflows/flf2v_chainer_4gb.json",
            "engine/LICENSES.txt",
            "engine/cuda/runtime.dll",
            &format!("engine/cuda/sd-cli{suffix}"),
            &format!("engine/cuda/sd-server{suffix}"),
            "recipes/one.toml",
            "rupokar.toml",
            &format!("rupokar{suffix}"),
        ] {
            assert!(names.contains(&expected), "{expected} missing from {names:?}");
        }
        assert!(!names.iter().any(|n| n.ends_with("notes.txt")));

        let out = temp("out").join("package");
        write(&entries, &out, &out.with_extension("zip")).unwrap();
        // The unpacked folder resolves its own config to files that exist.
        let file = out.join(config::FILE_NAME);
        let parsed: FileConfig = toml::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        let found = crate::config::Sourced { value: file, source: "next to the executable".into() };
        let packed = resolve(Some((found, parsed)), &BTreeMap::new(), &Overrides::default(), Some(&out)).unwrap();
        assert!(packed.engine("cuda").is_ok() && packed.server("cuda").is_ok());
        assert!(packed.recipes.value.join("one.toml").is_file());

        let mut zip = zip::ZipArchive::new(std::fs::File::open(out.with_extension("zip")).unwrap()).unwrap();
        assert_eq!(zip.len(), entries.len());
        assert!(zip.by_name("package/rupokar.toml").is_ok());

        assert!(write(&entries, &out, &out.with_extension("zip")).is_err(), "a filled folder is not overwritten");
        let _ = (std::fs::remove_dir_all(source), std::fs::remove_dir_all(out.parent().unwrap()));
    }

    #[test]
    fn the_zip_keeps_the_dots_of_a_versioned_name() {
        assert_eq!(
            zip_beside(Path::new("out/rupokar-0.1.0-linux-x86_64")),
            PathBuf::from("out/rupokar-0.1.0-linux-x86_64.zip")
        );
    }

    #[test]
    fn preserves_native_opencl_binary_stem_in_sample_config() {
        let source = temp("opencl_stem");
        let suffix = std::env::consts::EXE_SUFFIX;
        let host = put(source.join(format!("rupokar{suffix}")));
        let native = put(source.join(format!("build/rupokar-native{suffix}")));
        put(source.join("recipes/one.toml"));
        let overrides = Overrides {
            engine: vec![format!("opencl={}", native.display())],
            recipes: Some(source.join("recipes")),
            ..Overrides::default()
        };
        let config = resolve(None, &BTreeMap::new(), &overrides, None).unwrap();
        let packed_entries = entries(&host, &config).unwrap();
        let cfg_entry = packed_entries.iter().find(|e| e.to == config::FILE_NAME).unwrap();
        let Source::Text(cfg_text) = &cfg_entry.from else { panic!("expected text config") };
        let parsed: FileConfig = toml::from_str(cfg_text).unwrap();
        assert_eq!(parsed.engines["opencl"], PathBuf::from("engine/opencl/rupokar-native"));
        let _ = std::fs::remove_dir_all(source);
    }

    #[test]
    fn nothing_to_pack_without_an_engine() {
        let config = resolve(None, &BTreeMap::new(), &Overrides::default(), None).unwrap();
        assert!(entries(Path::new("rupokar"), &config).is_err());
    }
}
