//! Pick the recipe, card and measured setting that fit this machine right now.

use crate::recipe::{Measured, Recipe};

/// VRAM kept free on top of what a job is given: the desktop and other programs move.
pub const VRAM_MARGIN_GB: f64 = 1.5;

/// The margin on a card with no monitor attached (a laptop's NVIDIA card behind the
/// integrated GPU): nothing else draws on it, only the driver's own context.
pub const HEADLESS_VRAM_MARGIN_GB: f64 = 0.3;

/// The margin for a card: `RUPOKAR_VRAM_MARGIN_GB` when set, else the headless margin
/// for a card known to drive no display, else [`VRAM_MARGIN_GB`].
pub fn vram_margin_gb(display: Option<bool>) -> f64 {
    let set = std::env::var("RUPOKAR_VRAM_MARGIN_GB").ok().and_then(|v| v.trim().parse::<f64>().ok());
    match (set.filter(|v| v.is_finite() && *v >= 0.0), display) {
        (Some(margin), _) => margin,
        (None, Some(false)) => HEADLESS_VRAM_MARGIN_GB,
        (None, _) => VRAM_MARGIN_GB,
    }
}

/// Never start a job with less free system RAM than this: the machine would thrash.
pub const RAM_FLOOR_GB: f64 = 2.0;

/// RAM left to other programs on top of what the engine is allowed to hold.
pub const RAM_MARGIN_GB: f64 = 3.0;

/// A card as the choice sees it. `free_vram_gb` is `None` when it could not be read.
pub struct Card<'a> {
    pub name: &'a str,
    pub free_vram_gb: Option<f64>,
    /// VRAM kept free on this card on top of a job.
    pub margin_gb: f64,
}

impl Card<'_> {
    pub fn usable_vram_gb(&self) -> Option<f64> {
        self.free_vram_gb.map(|free| free - self.margin_gb)
    }
}

/// A recipe that may be chosen. `missing` says why it cannot run here, if it cannot.
pub struct Candidate<'a> {
    pub id: &'a str,
    pub recipe: &'a Recipe,
    pub missing: Option<String>,
}

pub struct Choice<'a> {
    pub id: &'a str,
    pub recipe: &'a Recipe,
    pub tier: &'a Measured,
    /// Index into the cards given to `choose`.
    pub card: usize,
    pub why: String,
}

/// The fastest measured setting, over all candidates and cards, that fits the
/// usable VRAM of a card and the free RAM, and whose backend has an engine.
/// `max_budget_gb` leaves out settings measured with a larger VRAM budget.
/// The notes say what was passed over and why.
pub fn choose<'a>(
    candidates: &[Candidate<'a>],
    cards: &[Card],
    free_ram_gb: f64,
    max_budget_gb: Option<f64>,
    has_engine: &dyn Fn(&str) -> bool,
) -> (Option<Choice<'a>>, Vec<String>) {
    let mut notes = Vec::new();
    let mut best: Option<(&Candidate<'a>, &'a Measured, usize)> = None;
    for candidate in candidates {
        if let Some(missing) = &candidate.missing {
            notes.push(format!("{} skipped: {missing}", candidate.id));
            continue;
        }
        let mut measured_here = false;
        for (index, card) in cards.iter().enumerate() {
            let tiers: Vec<&Measured> = candidate.recipe.measured.iter().filter(|m| m.applies_to(card.name)).collect();
            if tiers.is_empty() {
                continue;
            }
            measured_here = true;
            let Some(usable) = card.usable_vram_gb() else {
                notes.push(format!("{} on {}: the card's free memory could not be read", candidate.id, card.name));
                continue;
            };
            let with_engine: Vec<&Measured> = tiers.iter().copied().filter(|m| has_engine(&m.backend)).collect();
            if with_engine.is_empty() {
                let backends: std::collections::BTreeSet<&str> = tiers.iter().map(|m| m.backend.as_str()).collect();
                let backends = backends.into_iter().collect::<Vec<_>>().join(", ");
                notes.push(format!("{} on {}: no engine is configured for {backends}", candidate.id, card.name));
                continue;
            }
            let with_engine: Vec<&Measured> = match max_budget_gb {
                Some(max) => with_engine.into_iter().filter(|m| f64::from(m.budget_gb) <= max).collect(),
                None => with_engine,
            };
            if with_engine.is_empty() {
                let max = max_budget_gb.unwrap_or_default();
                notes.push(format!(
                    "{} on {}: nothing was measured at a budget of {max} GB or less",
                    candidate.id, card.name
                ));
                continue;
            }
            let fit =
                with_engine.iter().filter(|m| m.fits(usable, free_ram_gb)).min_by(|a, b| a.warm_s.total_cmp(&b.warm_s));
            match fit {
                Some(tier) => {
                    if best.is_none_or(|(_, current, _)| tier.warm_s < current.warm_s) {
                        best = Some((candidate, tier, index));
                    }
                }
                None => notes.push(format!(
                    "{} on {}: nothing measured fits ({})",
                    candidate.id,
                    card.name,
                    shortfall(&with_engine, usable, free_ram_gb)
                )),
            }
        }
        if !measured_here {
            notes.push(format!(
                "{} has not been measured on any card here; `rupokar bench {}` measures it",
                candidate.id, candidate.id
            ));
        }
    }
    let choice = best.map(|(candidate, tier, card)| Choice {
        id: candidate.id,
        recipe: candidate.recipe,
        tier,
        card,
        why: format!(
            "fastest measured setting that fits: {:.1} s per {}, needs {:.1} GB of the {:.1} GB of VRAM usable on {} and {:.1} GB of the {:.1} GB of free RAM",
            tier.warm_s,
            if candidate.recipe.audio.is_some() {
                "minute of music"
            } else if candidate.recipe.is_video() {
                "clip"
            } else {
                "image"
            },
            tier.vram_gb,
            cards[card].usable_vram_gb().unwrap_or(0.0),
            cards[card].name,
            tier.ram_gb,
            free_ram_gb
        ),
    });
    (choice, notes)
}

/// Why none of these tiers fit: the smallest need against what is there.
pub fn shortfall(tiers: &[&Measured], usable_vram_gb: f64, free_ram_gb: f64) -> String {
    let least = |value: fn(&Measured) -> f64| tiers.iter().map(|m| value(m)).fold(f64::INFINITY, f64::min);
    let (vram, ram) = (least(|m| m.vram_gb), least(|m| m.ram_gb));
    let mut parts = Vec::new();
    if vram > usable_vram_gb {
        parts.push(format!(
            "needs {vram:.1} GB of VRAM, {:.1} GB usable after the card's margin",
            usable_vram_gb.max(0.0)
        ));
    }
    if ram + RAM_FLOOR_GB > free_ram_gb {
        parts.push(format!(
            "needs {ram:.1} GB of free RAM and the {RAM_FLOOR_GB} GB floor left after it, {free_ram_gb:.1} GB free"
        ));
    }
    if parts.is_empty() {
        parts.push(format!(
            "no setting fits both {:.1} GB of usable VRAM and {free_ram_gb:.1} GB of free RAM",
            usable_vram_gb.max(0.0)
        ));
    }
    parts.join("; ")
}

/// The VRAM budget to hand the engine, in GiB: the smaller of the wanted budget
/// and what is truly free less the margin. The engine's own free-memory
/// reading is not trusted, so this is always given.
pub fn max_vram_gb(budget_gb: Option<f64>, free_vram_gb: Option<f64>, margin_gb: f64) -> Result<f64, String> {
    let usable = free_vram_gb.map(|free| free - margin_gb);
    let value = match (budget_gb, usable) {
        (Some(budget), Some(usable)) => budget.min(usable),
        (Some(budget), None) => budget,
        (None, Some(usable)) => usable,
        (None, None) => return Err("the card's free memory could not be read; give a budget with --budget-gb".into()),
    };
    let value = (value * 10.0).floor() / 10.0;
    if value <= 0.0 {
        let free = free_vram_gb.unwrap_or_default();
        return Err(format!("only {free:.1} GB of VRAM is free; nothing is left after the {margin_gb} GB margin"));
    }
    Ok(value)
}

/// The RAM budget to hand the engine, in GiB: free RAM less the margin, never below what the
/// setting was measured to need. The engine keeps weights (and pages of weights it streams)
/// in RAM only within it, so the rest of the machine keeps the margin.
pub fn max_ram_gb(free_ram_gb: f64, needed_gb: f64) -> f64 {
    let value = (free_ram_gb - RAM_MARGIN_GB).max(needed_gb).max(0.5);
    (value * 10.0).floor() / 10.0
}

/// Refuse to start unless free RAM covers what the setting needs with the floor still free.
pub fn check_ram(free_gb: f64, needed_gb: f64) -> Result<(), String> {
    if needed_gb > 0.0 && free_gb < needed_gb + RAM_FLOOR_GB {
        return Err(format!(
            "only {free_gb:.1} GB of RAM is free and this setting needs {needed_gb:.1} GB with the {RAM_FLOOR_GB} GB floor left after it; not starting, the machine would swap"
        ));
    }
    if free_gb < RAM_FLOOR_GB {
        return Err(format!(
            "only {free_gb:.1} GB of RAM is free, under the {RAM_FLOOR_GB} GB floor; not starting, the machine would swap"
        ));
    }
    Ok(())
}

/// The GPU devices in the output of `<engine> --list-devices` as (name, description).
/// Each device is one `name<TAB>description` line; the CPU is left out.
pub fn gpu_devices(listing: &str) -> Vec<(&str, &str)> {
    listing
        .lines()
        .filter_map(|line| line.split_once('\t'))
        .map(|(name, description)| (name.trim(), description.trim()))
        .filter(|(name, _)| !name.is_empty() && !name.to_lowercase().starts_with("cpu"))
        .collect()
}

/// The engine's device name for a card: the `nth` device whose description is
/// the card's name (`nth` tells two cards of the same model apart).
pub fn device_for(listing: &str, card: &str, nth: usize) -> Option<String> {
    let normal = |text: &str| text.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ");
    let card = normal(card);
    let devices = gpu_devices(listing);
    let exact = devices.iter().filter(|(_, description)| normal(description) == card).nth(nth);
    let loose = || {
        let alike = |d: &str| d.contains(&card) || card.contains(d);
        devices.iter().filter(|(_, description)| alike(&normal(description))).nth(nth)
    };
    exact.or_else(loose).map(|(name, _)| name.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::tests::recipe_with;

    const RTX: &str = "NVIDIA GeForce RTX 4060 Ti";
    const ARC: &str = "Intel(R) Arc(TM) Pro B60 Graphics";

    fn candidate<'a>(id: &'a str, recipe: &'a Recipe) -> Candidate<'a> {
        Candidate { id, recipe, missing: None }
    }

    fn card(name: &str, free: f64) -> Card<'_> {
        Card { name, free_vram_gb: Some(free), margin_gb: VRAM_MARGIN_GB }
    }

    #[test]
    fn the_fastest_recipe_that_fits_wins() {
        let fast = recipe_with(&["draft"], "RTX", "cuda", &[(16, 5.6, 9.2, 2.5), (4, 14.1, 4.4, 4.5)]);
        let small = recipe_with(&["draft"], "RTX", "cuda", &[(16, 18.4, 4.7, 1.0)]);
        let candidates = [candidate("small", &small), candidate("fast", &fast)];
        let (choice, _) = choose(&candidates, &[card(RTX, 14.7)], 12.0, None, &|_| true);
        let choice = choice.unwrap();
        assert_eq!((choice.id, choice.tier.budget_gb, choice.card), ("fast", 16, 0));
        assert!(choice.why.contains("5.6 s"));
    }

    #[test]
    fn the_margin_counts_against_free_vram() {
        let fast = recipe_with(&["draft"], "RTX", "cuda", &[(16, 5.6, 9.2, 2.5), (4, 14.1, 4.4, 4.5)]);
        let candidates = [candidate("fast", &fast)];
        // 10.5 GB free leaves 9.0 GB usable: the 9.2 GB setting no longer fits.
        let (choice, _) = choose(&candidates, &[card(RTX, 10.5)], 12.0, None, &|_| true);
        assert_eq!(choice.unwrap().tier.budget_gb, 4);
    }

    #[test]
    fn a_busy_card_loses_to_a_free_one() {
        let recipe = recipe_with(&["quality"], "Arc", "vulkan", &[(12, 19.5, 12.2, 6.0)]);
        let mut both = recipe_with(&["quality"], "RTX", "cuda", &[(16, 30.0, 10.2, 4.5)]);
        both.measured.extend(recipe.measured.clone());
        let candidates = [candidate("both", &both)];
        let cards = [card(ARC, 5.0), card(RTX, 14.7)];
        let (choice, notes) = choose(&candidates, &cards, 12.0, None, &|_| true);
        let choice = choice.unwrap();
        assert_eq!((choice.card, choice.tier.backend.as_str()), (1, "cuda"));
        assert!(notes.iter().any(|n| n.contains("Arc") && n.contains("needs 12.2 GB of VRAM")), "{notes:?}");
    }

    #[test]
    fn a_recipe_with_missing_files_is_skipped_with_a_note() {
        let fast = recipe_with(&["draft"], "RTX", "cuda", &[(16, 5.6, 9.2, 2.5)]);
        let slow = recipe_with(&["draft"], "RTX", "cuda", &[(16, 18.4, 4.7, 1.0)]);
        let candidates = [
            Candidate { id: "fast", recipe: &fast, missing: Some("model files not found: vae".into()) },
            candidate("slow", &slow),
        ];
        let (choice, notes) = choose(&candidates, &[card(RTX, 14.7)], 12.0, None, &|_| true);
        assert_eq!(choice.unwrap().id, "slow");
        assert_eq!(notes, vec!["fast skipped: model files not found: vae".to_string()]);
    }

    #[test]
    fn too_little_ram_leaves_no_choice_and_says_so() {
        let recipe = recipe_with(&["quality"], "RTX", "cuda", &[(8, 20.5, 8.5, 11.0)]);
        let candidates = [candidate("big", &recipe)];
        let (choice, notes) = choose(&candidates, &[card(RTX, 14.7)], 5.0, None, &|_| true);
        assert!(choice.is_none());
        assert!(
            notes[0].contains("needs 11.0 GB of free RAM and the 2 GB floor left after it, 5.0 GB free"),
            "{notes:?}"
        );
    }

    #[test]
    fn a_backend_without_an_engine_is_not_chosen() {
        let recipe = recipe_with(&["draft"], "Arc", "vulkan", &[(4, 35.5, 3.7, 4.5)]);
        let candidates = [candidate("anima", &recipe)];
        let (choice, notes) = choose(&candidates, &[card(ARC, 20.0)], 12.0, None, &|backend| backend == "cuda");
        assert!(choice.is_none());
        assert!(notes[0].contains("no engine is configured for vulkan"), "{notes:?}");
    }

    #[test]
    fn unknown_free_memory_and_unmeasured_cards_are_noted() {
        let recipe = recipe_with(&["draft"], "RTX", "cuda", &[(16, 5.6, 9.2, 2.5)]);
        let candidates = [candidate("fast", &recipe)];
        let unknown = [Card { name: RTX, free_vram_gb: None, margin_gb: VRAM_MARGIN_GB }];
        let (choice, notes) = choose(&candidates, &unknown, 12.0, None, &|_| true);
        assert!(choice.is_none() && notes[0].contains("could not be read"));
        let (choice, notes) = choose(&candidates, &[card(ARC, 20.0)], 12.0, None, &|_| true);
        assert!(choice.is_none() && notes[0].contains("has not been measured"));
    }

    #[test]
    fn a_budget_cap_leaves_out_larger_settings() {
        let fast =
            recipe_with(&["draft"], "RTX", "cuda", &[(16, 5.6, 9.2, 2.5), (8, 5.5, 7.1, 4.0), (4, 14.1, 4.4, 4.5)]);
        let candidates = [candidate("fast", &fast)];
        let (choice, _) = choose(&candidates, &[card(RTX, 14.7)], 12.0, Some(4.0), &|_| true);
        assert_eq!(choice.unwrap().tier.budget_gb, 4);
        let (choice, notes) = choose(&candidates, &[card(RTX, 14.7)], 12.0, Some(2.0), &|_| true);
        assert!(choice.is_none() && notes[0].contains("budget of 2 GB or less"), "{notes:?}");
    }

    #[test]
    fn a_card_without_a_monitor_keeps_the_small_margin() {
        if std::env::var_os("RUPOKAR_VRAM_MARGIN_GB").is_some() {
            return; // the override decides; nothing to check here
        }
        assert_eq!(vram_margin_gb(Some(false)), HEADLESS_VRAM_MARGIN_GB);
        assert_eq!(vram_margin_gb(Some(true)), VRAM_MARGIN_GB);
        assert_eq!(vram_margin_gb(None), VRAM_MARGIN_GB);
        // The laptop RTX 3050 4 GB: 3.79 GB free, 4 GB budget -> 3.4 GB (was 2.2 GB).
        assert_eq!(max_vram_gb(Some(4.0), Some(3.79), HEADLESS_VRAM_MARGIN_GB), Ok(3.4));
        assert_eq!(max_vram_gb(Some(4.0), Some(3.79), VRAM_MARGIN_GB), Ok(2.2));
    }

    #[test]
    fn the_budget_is_the_smaller_of_the_tier_and_what_is_free_less_the_margin() {
        assert_eq!(max_vram_gb(Some(16.0), Some(14.13), VRAM_MARGIN_GB), Ok(12.6));
        assert_eq!(max_vram_gb(Some(4.0), Some(14.13), VRAM_MARGIN_GB), Ok(4.0));
        assert_eq!(max_vram_gb(Some(12.0), Some(5.0), VRAM_MARGIN_GB), Ok(3.5));
        assert_eq!(max_vram_gb(None, Some(5.0), VRAM_MARGIN_GB), Ok(3.5));
        assert_eq!(max_vram_gb(Some(8.0), None, VRAM_MARGIN_GB), Ok(8.0));
        assert_eq!(max_ram_gb(11.66, 1.0), 8.6);
        assert_eq!(max_ram_gb(4.0, 2.0), 2.0);
        assert_eq!(max_ram_gb(2.5, 0.0), 0.5);
        assert!(max_vram_gb(None, None, VRAM_MARGIN_GB).is_err());
        assert!(max_vram_gb(Some(8.0), Some(1.2), VRAM_MARGIN_GB).unwrap_err().contains("only 1.2 GB"));
    }

    #[test]
    fn low_ram_is_refused() {
        assert!(check_ram(13.0, 11.0).is_ok());
        assert!(check_ram(5.0, 11.0).unwrap_err().contains("needs 11.0 GB"));
        // Measured 2026-11-12: 4.35 GB free, a 4.0 GB setting started and free RAM fell to 1.36 GB.
        assert!(check_ram(4.35, 4.0).unwrap_err().contains("2 GB floor left after it"));
        assert!(check_ram(1.5, 1.0).unwrap_err().contains("2 GB floor"));
        assert!(check_ram(2.5, 0.0).is_ok());
    }

    const CUDA_LISTING: &str = "ggml_cuda_init: found 1 CUDA devices (Total VRAM: 16379 MiB):\n  Device 0: NVIDIA GeForce RTX 4060 Ti, compute capability 8.9, VMM: yes, VRAM: 16379 MiB\nCUDA0\tNVIDIA GeForce RTX 4060 Ti\nCPU\tAMD Ryzen 7 7700X 8-Core Processor             \n";
    const VULKAN_LISTING: &str = "ggml_vulkan: Found 3 Vulkan devices:\nggml_vulkan: 0 = NVIDIA GeForce RTX 4060 Ti (NVIDIA) | uma: 0 | fp16: 1\nVulkan0\tNVIDIA GeForce RTX 4060 Ti\r\nVulkan1\tAMD Radeon(TM) Graphics\r\nVulkan2\tIntel(R) Arc(TM) Pro B60 Graphics\r\nCPU\tAMD Ryzen 7 7700X 8-Core Processor\r\n";

    #[test]
    fn a_card_maps_to_the_engine_device_name() {
        assert_eq!(device_for(CUDA_LISTING, RTX, 0).as_deref(), Some("CUDA0"));
        assert_eq!(device_for(VULKAN_LISTING, ARC, 0).as_deref(), Some("Vulkan2"));
        assert_eq!(device_for(VULKAN_LISTING, RTX, 0).as_deref(), Some("Vulkan0"));
        assert_eq!(device_for(CUDA_LISTING, ARC, 0), None);
        assert_eq!(gpu_devices(CUDA_LISTING).len(), 1);
        assert_eq!(gpu_devices(VULKAN_LISTING).len(), 3);
    }

    #[test]
    fn two_cards_of_one_model_map_in_order_and_names_may_differ_slightly() {
        let listing = "CUDA0\tNVIDIA GeForce RTX 3090\nCUDA1\tNVIDIA GeForce RTX 3090\nCPU\tSome CPU\n";
        assert_eq!(device_for(listing, "NVIDIA GeForce RTX 3090", 1).as_deref(), Some("CUDA1"));
        assert_eq!(device_for(listing, "NVIDIA GeForce RTX 3090", 2), None);
        assert_eq!(
            device_for("Vulkan0\tIntel(R) Arc(TM) Pro B60 Graphics (DG2)\n", ARC, 0).as_deref(),
            Some("Vulkan0")
        );
    }
}
