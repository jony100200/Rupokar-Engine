//! `rupokar doctor`: this machine, and what each recipe was measured to do on its cards.

use crate::choose::{self, HEADLESS_VRAM_MARGIN_GB, VRAM_MARGIN_GB};
use crate::config::Config;
use crate::recipe::{self, Measured, ModelDirs};
use crate::{config, machine};
use anyhow::Result;

pub fn ffmpeg_available() -> bool {
    std::process::Command::new("ffmpeg")
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

pub fn doctor(config: &Config, all_cards: bool) -> Result<()> {
    let machine = machine::probe(all_cards);
    println!("RAM   {:>6.1} GB free of {:.1} GB", machine.ram_free_gb, machine.ram_total_gb);
    for gpu in &machine.gpus {
        let kind = match (gpu.integrated, gpu.display) {
            (true, _) => "  (integrated)".to_string(),
            (false, Some(false)) => format!("  (no monitor attached: {} GB margin)", gpu.margin_gb()),
            _ => String::new(),
        };
        let check = match gpu.smi_free_mb {
            Some(free) => format!("  (nvidia-smi: {:.1} GB free)", free as f64 / 1024.0),
            None => String::new(),
        };
        match gpu.free_gb() {
            Some(free) => println!("GPU   {}  {free:.1} GB free of {:.1} GB{kind}{check}", gpu.name, gpu.total_gb()),
            None => println!("GPU   {}  free memory unknown{kind}", gpu.name),
        }
    }
    if machine.gpus.is_empty() {
        println!("GPU   none found (integrated GPUs are listed with --all-cards)");
    }

    let recipes_dir = &config.recipes.value;
    let recipes = recipe::load_all(recipes_dir)?;
    if recipes.is_empty() {
        println!();
        println!("No recipes in {}", recipes_dir.display());
        return Ok(());
    }
    let width = recipes.keys().map(String::len).max().unwrap_or(0);
    for gpu in &machine.gpus {
        println!();
        println!("{}", gpu.name);
        for (id, recipe) in &recipes {
            let roles = format!("[{}]", recipe.roles.join(", "));
            let tiers: Vec<&Measured> = recipe.measured.iter().filter(|m| m.applies_to(&gpu.name)).collect();
            let usable = gpu.free_gb().map(|free| free - gpu.margin_gb());
            let fit = usable.and_then(|usable| recipe.best_fit(&gpu.name, usable, machine.ram_free_gb));
            let line = match fit {
                Some(tier) => format!(
                    "{:<15} {:>5.1} s per {}, {:>4.1} GB VRAM, budget {} GB, {}  {roles}",
                    tier.label,
                    tier.warm_s,
                    if recipe.audio.is_some() {
                        "minute of music"
                    } else if recipe.is_video() {
                        "clip"
                    } else {
                        "image"
                    },
                    tier.vram_gb,
                    tier.budget_gb,
                    tier.backend
                ),
                None if usable.is_none() => {
                    format!("{:<15} the card's free memory could not be read  {roles}", "Unknown")
                }
                None if !tiers.is_empty() => {
                    let why = choose::shortfall(&tiers, usable.unwrap_or(0.0), machine.ram_free_gb);
                    format!("{:<15} {why}  {roles}", "Not practical")
                }
                None => format!("{:<15} run `rupokar bench {id}` to measure it  {roles}", "Not measured"),
            };
            println!("  {id:<width$}  {line}");
        }
    }

    println!();
    if config.models.value.is_empty() {
        println!("Model files not checked: no model folder is set in {}.", config::FILE_NAME);
    } else {
        let models = ModelDirs::new(&config.models.value);
        let missing: Vec<(&String, String)> =
            recipes.iter().filter_map(|(id, recipe)| models.resolve(recipe).err().map(|note| (id, note))).collect();
        if missing.is_empty() {
            println!("Model files: all recipes have their files.");
        }
        if !missing.is_empty() {
            println!("Not usable until their files are in a model folder:");
        }
        for (id, note) in missing {
            println!("  {id:<width$}  {note}");
        }
    }
    let sources: std::collections::BTreeSet<String> = recipes
        .values()
        .flat_map(|r| r.measured.iter().map(|m| format!("{} ({}, {})", m.card, m.engine, m.date)))
        .collect();
    println!("Measured on: {}", sources.into_iter().collect::<Vec<_>>().join("; "));
    if recipes.values().any(|r| r.is_video()) {
        if ffmpeg_available() {
            println!("Tools   ffmpeg found on PATH (required for MP4 muxing).");
        } else {
            println!("Tools   WARNING: ffmpeg not found on PATH (video recipes need ffmpeg to mux MP4).");
        }
    }
    println!(
        "A setting fits when its VRAM leaves {VRAM_MARGIN_GB} GB of the card free ({HEADLESS_VRAM_MARGIN_GB} GB on a card with no monitor attached; RUPOKAR_VRAM_MARGIN_GB sets it) and its RAM is free."
    );
    Ok(())
}
