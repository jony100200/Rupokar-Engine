//! `rupokar serve`: the job host. It takes `rupokar.job/1` jobs over HTTP, runs
//! them one at a time on the engine's `sd-server` (started on the card and
//! budget `run` would choose, replaced when a job needs another model), and
//! never leaves the engine behind.

use crate::config::Config;
use crate::jobs::engine::ProcessLauncher;
use crate::jobs::pick::{Limits, Models, Want};
use crate::jobs::stage::Staging;
use crate::jobs::{contract, Host, Setup};
use crate::{machine, run};
use anyhow::{anyhow, Context, Result};
use clap::Args;
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[derive(Args)]
pub struct ServeArgs {
    /// Recipe to load before the first job (file name in the recipes folder, without .toml). Optional:
    /// each job names its own model.
    pub recipe: Option<String>,
    /// Load the fastest recipe with this role that fits, before the first job.
    #[arg(long, conflicts_with = "recipe")]
    pub role: Option<String>,
    /// Only use a card whose name contains this text.
    #[arg(long)]
    pub card: Option<String>,
    /// Use at most this much VRAM, in GB.
    #[arg(long)]
    pub budget_gb: Option<f64>,
    /// Address the host listens on.
    #[arg(long, default_value = "127.0.0.1")]
    pub listen: String,
    #[arg(long, default_value_t = 1234)]
    pub port: u16,
    /// Stop the engine (and free its memory) after this many minutes without jobs or engine output.
    /// The host keeps listening and starts the engine again for the next job.
    #[arg(long, default_value = "2", value_parser = clap::value_parser!(u64).range(0..=1440))]
    pub idle_minutes: Option<u64>,
    /// Seconds to wait for a model to load and the engine to answer.
    #[arg(long, default_value_t = 600)]
    pub ready_timeout: u64,
    /// Jobs that may wait in the queue; one more is refused with 429.
    #[arg(long, default_value_t = 16)]
    pub max_queue: usize,
    /// Extra arguments passed to the engine unchanged.
    #[arg(last = true)]
    pub extra: Vec<String>,
}

pub fn serve(config: Config, all_cards: bool, args: ServeArgs) -> Result<()> {
    let listener = TcpListener::bind((args.listen.as_str(), args.port))
        .with_context(|| format!("could not listen on {}:{}; pick another port with --port", args.listen, args.port))?;
    // Clients reach the host on the loopback address when it listens on every address.
    let host = if args.listen == "0.0.0.0" { "127.0.0.1" } else { args.listen.as_str() };
    let staging_dir = std::env::temp_dir().join(format!("rupokar-serve-{}", args.port));
    let staging = Staging::prepare(staging_dir.clone()).map_err(|e| anyhow!(e))?;
    let preload = match (&args.recipe, &args.role) {
        (None, None) => None,
        (recipe, role) => Some(Want {
            models: Models::Recipes(run::recipes_for(&config, recipe.as_deref(), role.as_deref())?),
            control_net: None,
            loras: Vec::new(),
            upscaler: None,
        }),
    };
    let launcher = ProcessLauncher {
        config: config.clone(),
        staging: staging_dir,
        extra: args.extra.clone(),
        ready_timeout: Duration::from_secs(args.ready_timeout),
    };
    let setup = Setup {
        config,
        probe: Box::new(move || machine::probe(all_cards)),
        limits: Limits { card: args.card.clone(), budget_gb: args.budget_gb },
        max_queue: args.max_queue.max(1),
        idle: args.idle_minutes.map(|minutes| Duration::from_secs(minutes * 60)),
        staging,
        poll: Duration::from_millis(250),
    };
    let jobs = Host::start(setup, Box::new(launcher), preload);
    jobs.listen(listener);

    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop = stop.clone();
        ctrlc::set_handler(move || stop.store(true, Ordering::Relaxed)).context("could not watch for Ctrl-C")?;
    }
    let url = format!("http://{host}:{}", args.port);
    let is_loopback = matches!(args.listen.as_str(), "127.0.0.1" | "::1" | "localhost");
    if !is_loopback {
        println!(
            "warning listening on non-loopback address {}:{} without built-in authentication; restrict to a trusted LAN or firewall",
            args.listen, args.port
        );
    }
    let idle = args.idle_minutes.map_or(String::new(), |m| format!("; the engine stops after {m} idle minutes"));
    println!("ready   {url}  ({} at {url}{}; stops on Ctrl-C{idle})", contract::CONTRACT, contract::JOBS_PATH);
    while !stop.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(250));
    }
    jobs.shutdown();
    println!("stopped {url}");
    Ok(())
}
