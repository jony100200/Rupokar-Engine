//! Rupokar host: picks measured settings for this machine and drives the engine.

mod choose;
mod config;
mod doctor;
mod jobs;
mod machine;
mod native_video;
mod pack;
mod recipe;
mod run;
mod serve;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "rupokar", version, about = "Local image, video, audio, and 3D generation with measured hardware budgets")]
struct Cli {
    #[command(flatten)]
    overrides: config::Overrides,
    /// Also consider integrated GPUs. Software adapters are never used.
    #[arg(long, global = true)]
    all_cards: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show this machine and what each recipe has been measured to do on it.
    Doctor,
    /// Print the resolved configuration and where each value came from.
    Config,
    /// Generate images or audiovisual clips with a recipe.
    Run(run::RunArgs),
    /// Take image, video and upscale jobs over HTTP and run them one at a time on the engine.
    Serve(serve::ServeArgs),
    /// Assemble a distributable folder and zip: host, engines, recipes, sample config.
    Pack(pack::PackArgs),
    /// Run a recipe twice, time the warm image, sample memory, write a JSON receipt.
    Bench(run::BenchArgs),
    /// Check that a 3D generator is ready: its program, complete weights (every file), DINOv3 and BiRefNet.
    /// Prints JSON; exits 1 when it is not ready.
    MeshCheck {
        /// trellis2, pixal3d or pixal3d+trellis2.
        #[arg(long, default_value = "trellis2")]
        pipeline: String,
    },
}

fn mesh_check(config: &config::Config, pipeline: &str) -> Result<()> {
    use jobs::mesh::{self, Pipeline};
    let p = match pipeline {
        "trellis2" => Pipeline::Trellis2,
        "pixal3d" => Pipeline::Pixal3d,
        "pixal3d+trellis2" => Pipeline::Pixal3dTrellisTexture,
        other => anyhow::bail!("pipeline `{other}` is not trellis2, pixal3d or pixal3d+trellis2"),
    };
    let report = match mesh::resolve(config, p) {
        Ok(r) => serde_json::json!({
            "pipeline": p.name(), "ready": true, "program": r.program, "weights": r.model,
            "package": format!("{:?}", mesh::check_package(&r.model).ok()).to_lowercase(),
            "dino": r.dino, "birefnet": r.birefnet, "backend": config.mesh.backend, "device": mesh::device_number(&config.mesh), "card": config.mesh.card,
        }),
        Err(e) => serde_json::json!({"pipeline": p.name(), "ready": false, "error": e}),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    if report["ready"] != serde_json::Value::Bool(true) {
        std::process::exit(1);
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let config = config::load(&cli.overrides)?;
    match cli.command {
        Command::Doctor => doctor::doctor(&config, cli.all_cards),
        Command::Config => {
            println!("{}", config.report());
            Ok(())
        }
        Command::Run(args) => run::run(&config, cli.all_cards, args),
        Command::Serve(args) => serve::serve(config, cli.all_cards, args),
        Command::Pack(args) => pack::pack(&config, args),
        Command::Bench(args) => run::bench(&config, cli.all_cards, args),
        Command::MeshCheck { pipeline } => mesh_check(&config, &pipeline),
    }
}
