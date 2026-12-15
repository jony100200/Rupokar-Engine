//! The job host behind `rupokar serve`: jobs in the `rupokar.job/1` contract
//! are queued and run one at a time on one engine server, which is started,
//! kept or replaced as each job's model needs.
//!
//! Music (`audio_gen`) jobs run audio.cpp once per job instead of a resident server.
//!
//! Routes: `POST /rupokar/v1/jobs`, `GET /rupokar/v1/jobs/{id}`,
//! `POST /rupokar/v1/jobs/{id}/cancel`, `GET /rupokar/v1/status`. Anything else
//! is passed to the running engine server unchanged.

pub mod audio;
pub mod contract;
pub mod engine;
mod http;
pub mod mesh;
pub mod pick;
pub mod stage;
#[cfg(test)]
mod tests;

use crate::config::Config;
use crate::machine::Machine;
use contract::{Job, Mode, JOBS_PATH};
use engine::{Engine, Launcher};
use pick::{Limits, Loaded, Want};
use serde_json::{json, Value};
use stage::Staging;
use std::collections::{BTreeMap, VecDeque};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Finished jobs kept for reading; older ones are forgotten.
const KEPT_JOBS: usize = 64;
/// Engine calls that may fail in a row while a job is read before the job fails.
const READ_RETRIES: u32 = 20;

pub struct Setup {
    pub config: Config,
    /// Reads the machine's free memory when a job needs a new engine.
    pub probe: Box<dyn Fn() -> Machine + Send + Sync>,
    pub limits: Limits,
    /// Jobs that may wait; one more is refused with 429.
    pub max_queue: usize,
    /// Stop the engine after this long without jobs or engine output.
    pub idle: Option<Duration>,
    pub staging: Staging,
    /// How often a running engine job is read.
    pub poll: Duration,
}

struct Entry {
    seq: u64,
    mode: Mode,
    status: &'static str,
    created: u64,
    started: Option<u64>,
    completed: Option<u64>,
    progress: Value,
    preview: Value,
    result: Value,
    error: Value,
    cancel: bool,
    work: Option<Work>,
}

/// What a queued job will run.
enum Work {
    Engine(Job, Want),
    Mesh(mesh::MeshJob),
}

#[derive(Default)]
struct State {
    jobs: BTreeMap<String, Entry>,
    queue: VecDeque<String>,
    next: u64,
    stopping: bool,
    /// The running engine's address and what it runs.
    engine: Option<(String, String)>,
}

struct Shared {
    state: Mutex<State>,
    wake: Condvar,
    setup: Setup,
    prefix: String,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

pub struct Host {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

fn progress(stage: &str, detail: &str) -> Value {
    json!({"stage": stage, "detail": detail, "pass": 0, "completed": null, "total": null, "unit": null})
}

fn error_json(code: &str, message: &str) -> Value {
    json!({"code": code, "message": message})
}

fn is_terminal(status: &str) -> bool {
    matches!(status, "completed" | "failed" | "cancelled")
}

impl Host {
    /// Start the worker. `preload` starts an engine before any job arrives.
    pub fn start(setup: Setup, launcher: Box<dyn Launcher>, preload: Option<Want>) -> Host {
        let prefix = format!("rk{:x}", now_ms() / 1000);
        let shared = Arc::new(Shared { state: Mutex::new(State::default()), wake: Condvar::new(), setup, prefix });
        let worker = {
            let shared = shared.clone();
            std::thread::spawn(move || worker(shared, launcher, preload))
        };
        Host { shared, worker: Some(worker) }
    }

    /// Answer requests on `listener` until the process ends.
    pub fn listen(&self, listener: TcpListener) {
        let shared = self.shared.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { continue };
                let shared = shared.clone();
                std::thread::spawn(move || answer(&shared, stream));
            }
        });
    }

    /// Stop the worker and the engine.
    pub fn shutdown(mut self) {
        self.shared.lock().stopping = true;
        self.shared.wake.notify_all();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn answer(shared: &Shared, mut stream: TcpStream) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let reply = match http::read_request(&mut stream) {
        Ok(request) => route(shared, &request),
        Err(http::ReadError::TooLarge) => json_reply(413, json!({"error": "the request is too large"})),
        Err(http::ReadError::Closed) => return,
        Err(http::ReadError::Bad(why)) => json_reply(400, json!({"error": why})),
    };
    let _ = http::write_typed(&mut stream, reply.status, &reply.content_type, &reply.body);
}

fn json_reply(status: u16, value: Value) -> http::Reply {
    http::Reply { status, content_type: http::JSON.into(), body: value.to_string().into_bytes() }
}

fn is_unsafe_http_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    !path.starts_with('/')
        || path.contains('\\')
        || path.contains('\0')
        || path.split('/').any(|seg| seg == "..")
        || lower.contains("%2e%2e")
        || lower.contains("%5c")
        || lower.contains("%00")
}

fn route(shared: &Shared, request: &http::Request) -> http::Reply {
    let reply = |(status, value): (u16, Value)| json_reply(status, value);
    let (method, path, body) = (request.method.as_str(), request.path.as_str(), request.body.as_slice());
    if is_unsafe_http_path(path) {
        return reply((400, json!({"error": "request path is not allowed", "code": "invalid_path"})));
    }
    let rest = path.strip_prefix(JOBS_PATH);
    match (method, rest) {
        ("POST", Some("" | "/")) => reply(submit(shared, body)),
        ("GET", Some(rest)) if rest.len() > 1 && !rest[1..].contains('/') => reply(read(shared, &rest[1..])),
        ("POST", Some(rest)) if rest.ends_with("/cancel") && rest.len() > "/cancel".len() + 1 => {
            reply(cancel(shared, &rest[1..rest.len() - "/cancel".len()]))
        }
        (_, Some(_)) => reply((405, json!({"error": "not a job route"}))),
        ("GET", None) if path == "/rupokar/v1/status" => reply((200, status(shared))),
        ("GET", None) if path == "/rupokar/v1/catalog" => reply((200, catalog(shared))),
        _ => proxy(shared, request),
    }
}

fn submit(shared: &Shared, body: &[u8]) -> (u16, Value) {
    let refused = |r: contract::Refusal| (400, json!({"error": r.message, "code": r.code}));
    let (work, mode) = match serde_json::from_slice::<Value>(body) {
        Ok(value) if mesh::is_mesh(&value) => match mesh::parse(&value) {
            Ok(job) => (Work::Mesh(job), Mode::Mesh),
            Err((code, message)) => return (400, json!({"error": message, "code": code})),
        },
        _ => {
            let job = match contract::parse(body) {
                Ok(job) => job,
                Err(refusal) => return refused(refusal),
            };
            let want = match pick::want(&shared.setup.config, &job) {
                Ok(want) => want,
                Err(refusal) => return refused(refusal),
            };
            let mode = job.mode;
            (Work::Engine(job, want), mode)
        }
    };
    let mut state = shared.lock();
    if state.stopping {
        return (503, json!({"error": "the host is stopping", "code": "stopping"}));
    }
    if state.queue.len() >= shared.setup.max_queue {
        return (429, json!({"error": "the job queue is full", "code": "queue_full"}));
    }
    state.next += 1;
    let (seq, created) = (state.next, now_ms());
    let id = format!("{}-{seq}", shared.prefix);
    let entry = Entry {
        seq,
        mode,
        status: "queued",
        created,
        started: None,
        completed: None,
        progress: progress("queued", ""),
        preview: Value::Null,
        result: Value::Null,
        error: Value::Null,
        cancel: false,
        work: Some(work),
    };
    state.jobs.insert(id.clone(), entry);
    state.queue.push_back(id.clone());
    shared.wake.notify_all();
    let poll_url = format!("{JOBS_PATH}/{id}");
    (202, json!({"id": id, "kind": mode.name(), "status": "queued", "created": created, "poll_url": poll_url}))
}

fn view(state: &State, id: &str) -> Option<Value> {
    let entry = state.jobs.get(id)?;
    let position = state.queue.iter().position(|queued| queued == id).map_or(0, |p| p + 1);
    Some(json!({
        "id": id,
        "kind": entry.mode.name(),
        "status": entry.status,
        "created": entry.created,
        "started": entry.started,
        "completed": entry.completed,
        "queue_position": position,
        "progress": entry.progress,
        "preview": entry.preview,
        "result": entry.result,
        "error": entry.error,
    }))
}

fn not_found(id: &str) -> (u16, Value) {
    (404, json!({"error": format!("no job {id}"), "code": "not_found"}))
}

fn read(shared: &Shared, id: &str) -> (u16, Value) {
    match view(&shared.lock(), id) {
        Some(job) => (200, job),
        None => not_found(id),
    }
}

/// A queued job ends at once; a running one is asked to stop. Repeating it is safe.
fn cancel(shared: &Shared, id: &str) -> (u16, Value) {
    let mut state = shared.lock();
    let Some(entry) = state.jobs.get_mut(id) else { return not_found(id) };
    let mut asked = false;
    if entry.status == "queued" {
        entry.status = "cancelled";
        entry.completed = Some(now_ms());
        entry.error = error_json("cancelled", "job cancelled by client");
        entry.work = None;
        state.queue.retain(|queued| queued != id);
    } else if !is_terminal(entry.status) {
        entry.cancel = true;
        asked = true;
    }
    let mut job = view(&state, id).unwrap_or(Value::Null);
    if asked {
        job["cancel_requested"] = json!(true);
    }
    (200, job)
}

fn status(shared: &Shared) -> Value {
    let state = shared.lock();
    let running = state.jobs.iter().find(|(_, e)| e.status == "generating").map(|(id, _)| id.clone());
    json!({
        "contract": contract::CONTRACT,
        "engine": state.engine.as_ref().map(|(address, _)| address),
        "model": state.engine.as_ref().map(|(_, label)| label),
        "queued": state.queue.len(),
        "running": running,
    })
}

fn collect_loras(roots: &[std::path::PathBuf]) -> Vec<String> {
    let mut found = std::collections::BTreeSet::new();
    for root in roots {
        let mut stack = vec![root.clone()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else { continue };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "safetensors" | "gguf" | "pt"))
                {
                    if let Ok(rel) = path.strip_prefix(root) {
                        found.insert(rel.to_string_lossy().replace('\\', "/"));
                    }
                }
            }
        }
    }
    found.into_iter().collect()
}

/// Live machine + recipe + LoRA inventory for frontends (`Porosh`, `Probaho`, CLI).
fn catalog(shared: &Shared) -> Value {
    let cfg = &shared.setup.config;
    let machine = (shared.setup.probe)();
    let cards: Vec<Value> = machine
        .gpus
        .iter()
        .map(|g| {
            json!({
                "name": g.name,
                "free_gb": g.free_gb(),
                "total_gb": g.total_gb(),
                "integrated": g.integrated,
            })
        })
        .collect();
    let models = crate::recipe::ModelDirs::new(&cfg.models.value);
    let recipes_map = crate::recipe::load_all(&cfg.recipes.value).unwrap_or_default();
    let recipes: Vec<Value> = recipes_map
        .iter()
        .map(|(id, r)| {
            let files_ok = models.resolve(r);
            let best = machine.gpus.iter().find_map(|g| {
                let usable = g.free_gb()? - crate::choose::VRAM_MARGIN_GB;
                r.best_fit(&g.name, usable, machine.ram_free_gb).map(|m| (g.name.as_str(), m))
            });
            json!({
                "id": id,
                "name": r.name,
                "roles": r.roles,
                "tasks": r.task_list(),
                "generate": {
                    "steps": r.generate.steps,
                    "width": r.generate.width,
                    "height": r.generate.height,
                    "frames": r.generate.frames,
                    "fps": r.generate.fps,
                },
                "files_ready": files_ok.is_ok(),
                "missing_files": files_ok.err(),
                "fit": best.map(|(card, m)| json!({
                    "card": card,
                    "backend": m.backend,
                    "label": m.label,
                    "budget_gb": m.budget_gb,
                    "vram_gb": m.vram_gb,
                    "warm_s": m.warm_s,
                })),
            })
        })
        .collect();
    json!({
        "contract": "rupokar.catalog/1",
        "ram_free_gb": machine.ram_free_gb,
        "ram_total_gb": machine.ram_total_gb,
        "cards": cards,
        "ffmpeg_available": crate::doctor::ffmpeg_available(),
        "recipes": recipes,
        "loras": collect_loras(&cfg.loras.value),
    })
}

/// Pass a request to the engine server as it is, for clients of its own API and its web page.
fn proxy(shared: &Shared, request: &http::Request) -> http::Reply {
    let Some((address, _)) = shared.lock().engine.clone() else {
        return json_reply(
            503,
            json!({"error": "no engine is running; send a job first", "code": "engine_not_running"}),
        );
    };
    let content_type = request.content_type.as_deref().unwrap_or(http::JSON);
    let body = (!request.body.is_empty() || request.method != "GET").then_some((content_type, request.body.as_slice()));
    match http::send(&address, &request.method, &request.target, body, Duration::from_secs(3600)) {
        Ok(reply) => reply,
        Err(why) => json_reply(502, json!({"error": why})),
    }
}

/// How a job ended.
enum Outcome {
    Done(Value),
    Failed(String, String),
    Cancelled,
}

fn failed(code: &str, message: impl Into<String>) -> Outcome {
    Outcome::Failed(code.into(), message.into())
}

struct Running {
    engine: Box<dyn Engine>,
    loaded: Loaded,
}

fn worker(shared: Arc<Shared>, mut launcher: Box<dyn Launcher>, preload: Option<Want>) {
    let mut slot: Option<Running> = None;
    let mut last_job = Instant::now();
    if let Some(want) = preload {
        let stop = || shared.lock().stopping;
        if let Err(why) = ensure(&shared, &mut slot, launcher.as_mut(), want, &stop, None) {
            println!("note    no engine started ahead of jobs: {why}");
        }
    }
    while let Some((id, work)) = next_job(&shared, &mut slot, last_job) {
        let outcome = match work {
            Work::Engine(job, want) => run_job(&shared, &mut slot, launcher.as_mut(), &id, job, want),
            Work::Mesh(job) => run_mesh(&shared, &mut slot, &id, &job),
        };
        finish(&shared, &id, outcome);
        last_job = Instant::now();
    }
    stop_engine(&shared, &mut slot);
}

fn stop_engine(shared: &Shared, slot: &mut Option<Running>) {
    if slot.take().is_some() {
        shared.lock().engine = None;
    }
}

/// Wait for the next queued job, stopping an idle engine meanwhile. `None` when the host stops.
fn next_job(shared: &Shared, slot: &mut Option<Running>, last_job: Instant) -> Option<(String, Work)> {
    loop {
        let mut state = shared.lock();
        if state.stopping {
            return None;
        }
        while let Some(id) = state.queue.pop_front() {
            let Some(entry) = state.jobs.get_mut(&id) else { continue };
            let Some(work) = entry.work.take() else { continue };
            entry.status = "generating";
            entry.started = Some(now_ms());
            entry.progress = progress("preparing", "");
            return Some((id, work));
        }
        let (state, _) = shared
            .wake
            .wait_timeout(state, Duration::from_millis(250))
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        drop(state);
        if let (Some(idle), Some(running)) = (shared.setup.idle, slot.as_ref()) {
            let quiet = running.engine.quiet_secs().min(last_job.elapsed().as_secs());
            if quiet >= idle.as_secs() {
                println!("idle    nothing ran for {} minutes; stopping the engine", quiet / 60);
                stop_engine(shared, slot);
            }
        }
    }
}

fn set_progress(shared: &Shared, id: &str, value: Value) {
    if let Some(entry) = shared.lock().jobs.get_mut(id) {
        entry.progress = value;
    }
}

fn start_planned_engine(
    shared: &Shared,
    slot: &mut Option<Running>,
    launcher: &mut dyn Launcher,
    plan: &crate::run::Plan,
    is_recipe: bool,
    control_net: Option<std::path::PathBuf>,
    stop: &dyn Fn() -> bool,
) -> Result<(), String> {
    let loaded = Loaded {
        recipe: is_recipe.then(|| plan.id.clone()),
        files: plan.files.clone(),
        control_net: control_net.clone(),
        sigma_max: plan.recipe.sigma_max,
    };
    let engine = launcher.start(plan, control_net.as_deref(), stop)?;
    shared.lock().engine = Some((engine.address(), loaded.label()));
    *slot = Some(Running { engine, loaded });
    Ok(())
}

/// Keep the running engine when it fits the job; otherwise stop it and start one that does.
fn ensure(
    shared: &Shared,
    slot: &mut Option<Running>,
    launcher: &mut dyn Launcher,
    want: Want,
    stop: &dyn Fn() -> bool,
    job: Option<&str>,
) -> Result<Want, String> {
    if let Some(running) = slot.as_mut() {
        if running.engine.alive() && want.fits(&running.loaded) {
            return Ok(want);
        }
    }
    // Only one model is resident: the old engine goes before the machine is read for the new one.
    stop_engine(shared, slot);
    if let Some(id) = job {
        set_progress(shared, id, progress("loading", ""));
    }
    let Want { models, control_net, loras, upscaler } = want;
    let is_recipe = matches!(models, pick::Models::Recipes(_));
    let setup = &shared.setup;
    let plan = pick::plan(&setup.config, models, &setup.limits, (setup.probe)())?;
    start_planned_engine(shared, slot, launcher, &plan, is_recipe, control_net.clone(), stop)?;
    Ok(Want { models: pick::Models::Any, control_net, loras, upscaler })
}

/// Rewrite what the engine resolves differently from the client: LoRA paths, the upscaler, relative sigmas.
fn prepare_params(shared: &Shared, job: &Job, want: &Want, loaded: &Loaded) -> Result<Value, Outcome> {
    let mut params = job.params.clone();
    if job.sigmas_relative {
        let Some(sigma_max) = loaded.sigma_max else {
            return Err(failed("unsupported_sigmas", "the model's largest sigma is not known"));
        };
        contract::scale_sigmas(&mut params, sigma_max);
    }
    let staging = &shared.setup.staging;
    for lora in &want.loras {
        staging.place_lora(&lora.source, &lora.staged).map_err(|why| failed("lora_failed", why))?;
        if let Some(entry) = params.get_mut("lora").and_then(|list| list.get_mut(lora.index)) {
            entry["path"] = json!(lora.staged);
        }
    }
    if let Some(upscaler) = &want.upscaler {
        let name = staging.place_upscaler(upscaler).map_err(|why| failed("upscaler_failed", why))?;
        params["upscaler"] = json!(name);
    }
    Ok(params)
}

fn engine_error(reply: &Value, status: u16) -> (String, String) {
    let code = reply.get("code").and_then(Value::as_str).unwrap_or("engine_refused").to_string();
    let message = match reply.get("error") {
        Some(Value::String(text)) => text.clone(),
        Some(error) => error.get("message").and_then(Value::as_str).unwrap_or("").to_string(),
        None => reply.as_str().unwrap_or("").to_string(),
    };
    (code, format!("the engine answered {status}: {message}"))
}

fn run_job(
    shared: &Shared,
    slot: &mut Option<Running>,
    launcher: &mut dyn Launcher,
    id: &str,
    job: Job,
    want: Want,
) -> Outcome {
    if job.mode == Mode::AudioGen {
        return run_audio(shared, slot, launcher, id, &job, want);
    }
    let cancelled = || shared.lock().jobs.get(id).is_none_or(|entry| entry.cancel);
    let stop = || cancelled() || shared.lock().stopping;
    let want = if job.mode == Mode::VidGen
        && !slot.as_mut().is_some_and(|running| running.engine.alive() && want.fits(&running.loaded))
    {
        stop_engine(shared, slot);
        set_progress(shared, id, progress("loading", ""));
        let Want { models, control_net, loras, upscaler } = want;
        let is_recipe = matches!(models, pick::Models::Recipes(_));
        let setup = &shared.setup;
        let plan = match pick::plan(&setup.config, models, &setup.limits, (setup.probe)()) {
            Ok(plan) => plan,
            Err(why) => return failed("model_unavailable", why),
        };
        if crate::native_video::is_native_backend(&plan.backend) {
            if control_net.is_some() {
                return failed(
                    "unsupported_params",
                    "native OpenCL video does not support ControlNet",
                );
            }
            let mut request = match crate::native_video::parse_job_request(job.task, &job.params, &plan.recipe) {
                Ok(request) => request,
                Err(refusal) => return failed(refusal.code, refusal.message),
            };
            let lora_list = job.params.get("lora").and_then(Value::as_array);
            for lf in &loras {
                let strength = lora_list
                    .and_then(|arr| arr.get(lf.index))
                    .and_then(|item| item.get("multiplier").or_else(|| item.get("strength")))
                    .and_then(Value::as_f64)
                    .map(|v| v as f32)
                    .unwrap_or(1.0);
                request.loras.push((lf.source.clone(), strength));
            }
            set_progress(
                shared,
                id,
                progress("generating", &format!("{}x{} {}f native video", request.width, request.height, request.frames)),
            );
            let started = Instant::now();
            return match launcher.native_video(&plan, &request, &stop) {
                Err(_) if cancelled() => Outcome::Cancelled,
                Err(_) if shared.lock().stopping => failed("host_stopped", "the host stopped during the job"),
                Err(why) => failed("generation_failed", why),
                Ok(bytes) => Outcome::Done(crate::native_video::job_result(&bytes, &request, &plan.id, started.elapsed())),
            };
        }
        match start_planned_engine(shared, slot, launcher, &plan, is_recipe, control_net.clone(), &stop) {
            Ok(()) => Want { models: pick::Models::Any, control_net, loras, upscaler },
            Err(_) if cancelled() => return Outcome::Cancelled,
            Err(why) => return failed("model_unavailable", why),
        }
    } else {
        match ensure(shared, slot, launcher, want, &stop, Some(id)) {
            Ok(want) => want,
            Err(_) if cancelled() => return Outcome::Cancelled,
            Err(why) => return failed("model_unavailable", why),
        }
    };
    let Some(running) = slot.as_mut() else { return failed("model_unavailable", "no engine is running") };
    let params = match prepare_params(shared, &job, &want, &running.loaded) {
        Ok(params) => params,
        Err(outcome) => return outcome,
    };
    let label = running.loaded.label();
    let address = running.engine.address();
    if job.mode == Mode::Upscale {
        set_progress(shared, id, progress("upscaling", ""));
        let answer = http::call_json(&address, "POST", "/sdcpp/v1/upscale", Some(&params), Duration::from_secs(3600));
        return match answer {
            Ok((200, reply)) => contract::result_from_native(Mode::Upscale, &reply, &label)
                .map_or_else(|why| failed("upscale_failed", why), Outcome::Done),
            Ok((status, reply)) => {
                let (code, message) = engine_error(&reply, status);
                failed(&code, message)
            }
            Err(why) => failed("engine_unreachable", why),
        };
    }
    let route = format!("/sdcpp/v1/{}", job.mode.name());
    let native_id = match http::call_json(&address, "POST", &route, Some(&params), Duration::from_secs(120)) {
        Ok((200..=299, reply)) => match reply.get("id").and_then(Value::as_str) {
            Some(native) => native.to_string(),
            None => return failed("engine_refused", "the engine gave no job id"),
        },
        Ok((status, reply)) => {
            let (code, message) = engine_error(&reply, status);
            return failed(&code, message);
        }
        Err(why) => return failed("engine_unreachable", why),
    };
    follow(shared, running, id, &native_id, job.mode, &label)
}

/// A mesh job: the image engine is stopped first so the generator has the card to itself, then
/// the generator runs as a child process whose last line of output is the job's progress.
fn run_mesh(shared: &Shared, slot: &mut Option<Running>, id: &str, asked: &mesh::MeshJob) -> Outcome {
    let config = &shared.setup.config;
    stop_engine(shared, slot);
    // Pixal3D needs a roomy card; with too little free VRAM the job runs on TRELLIS.2 and says so.
    let free = if asked.pipeline.uses_pixal3d() { mesh::card_free_gb(&config.mesh) } else { None };
    let (pipeline, fallback) = mesh::fit_to_card(asked.pipeline, &config.mesh, free);
    let job = &mesh::MeshJob { pipeline, profile: if pipeline == asked.pipeline { asked.profile.clone() } else { None }, ..asked.clone() };
    // Stages: the generator's shape, then (asked for) the Hi3D refine of it, then TRELLIS.2's texture on the
    // result when the shape has none of its own (the Pixal3D hybrid, or any refined shape).
    let refine = job.refine.is_some();
    let two_stage = (job.pipeline == mesh::Pipeline::Pixal3dTrellisTexture || refine) && !job.shape_only;
    let resolved = match mesh::resolve_for(config, job.pipeline, two_stage) {
        Ok(resolved) => resolved,
        Err(why) => return failed("engine_unavailable", why),
    };
    if refine {
        // Before minutes of generating: is the refiner there at all?
        if let Err(why) = mesh::refine_command(&config.mesh, job, std::path::Path::new("in.glb"), std::path::Path::new("out.glb")) {
            return failed("engine_unavailable", why);
        }
    }
    set_progress(shared, id, progress("generating", job.pipeline.name()));
    let output = mesh::output_path(config, id);
    let shape = if two_stage || refine { output.with_extension("shape.glb") } else { output.clone() };
    let command = mesh::command(&resolved, job, &config.mesh, &shape);
    let cancelled = || {
        let state = shared.lock();
        state.stopping || state.jobs.get(id).is_none_or(|entry| entry.cancel)
    };
    let started = Instant::now();
    let mut on_line = |line: &str| set_progress(shared, id, progress("generating", &line.chars().take(200).collect::<String>()));
    let mut peak = 0.0f64;
    let tie = |child: &std::process::Child| {
        #[cfg(windows)]
        engine::tie_to_host(child);
        #[cfg(not(windows))]
        let _ = child;
    };
    let limit = mesh::timeout(&config.mesh);
    let mut ended = mesh::execute(command, &shape, limit, &cancelled, &mut on_line, &tie, &mut peak);
    let mut shape_seconds = None;
    let mut refine_seconds = None;
    let mut current = shape.clone();
    if refine && ended == mesh::Ended::Done {
        shape_seconds = Some(started.elapsed().as_secs_f64());
        set_progress(shared, id, progress("refining", "hi3d"));
        let refined = if two_stage { output.with_extension("refined.glb") } else { output.clone() };
        let begun = Instant::now();
        ended = match mesh::refine_command(&config.mesh, job, &current, &refined) {
            Ok(command) => mesh::execute(command, &refined, limit.saturating_sub(started.elapsed()), &cancelled, &mut on_line, &tie, &mut peak),
            Err(why) => mesh::Ended::Failed("engine_unavailable".into(), why),
        };
        refine_seconds = Some(begun.elapsed().as_secs_f64());
        let _ = std::fs::remove_file(&current);
        current = refined;
    }
    if two_stage && ended == mesh::Ended::Done {
        shape_seconds.get_or_insert(started.elapsed().as_secs_f64());
        set_progress(shared, id, progress("texturing", "trellis2-texture-mesh"));
        ended = match mesh::texture_command(&resolved, job, &config.mesh, &current, &output) {
            Some(texture) => mesh::execute(texture, &output, limit.saturating_sub(started.elapsed()), &cancelled, &mut on_line, &tie, &mut peak),
            None => mesh::Ended::Failed("engine_unavailable".into(), "trellis2-texture-mesh was not resolved".into()),
        };
        let _ = std::fs::remove_file(&current);
    }
    match ended {
        mesh::Ended::Done => {
            let mut result = mesh::result(job, &output, started.elapsed().as_secs_f64(), peak);
            if let Some(seconds) = shape_seconds {
                result["shape_seconds"] = json!((seconds * 10.0).round() / 10.0);
            }
            if let (Some(resolution), Some(seconds)) = (job.refine, refine_seconds) {
                result["refine"] = json!({"kind": "hi3d", "resolution": resolution, "seconds": (seconds * 10.0).round() / 10.0});
            }
            if let Some(why) = fallback {
                result["asked_pipeline"] = json!(asked.pipeline.name());
                result["fallback"] = json!(why);
            }
            Outcome::Done(result)
        }
        mesh::Ended::Cancelled if shared.lock().stopping => failed("host_stopped", "the host stopped during the job"),
        mesh::Ended::Cancelled => Outcome::Cancelled,
        mesh::Ended::Failed(code, message) => failed(&code, message),
    }
}

/// A music job: plan its card like a picture job, then run audio.cpp to the end.
fn run_audio(
    shared: &Shared,
    slot: &mut Option<Running>,
    launcher: &mut dyn Launcher,
    id: &str,
    job: &Job,
    want: Want,
) -> Outcome {
    let cancelled = || shared.lock().jobs.get(id).is_none_or(|entry| entry.cancel);
    let stop = || cancelled() || shared.lock().stopping;
    // Only one model is resident: a picture engine goes before the music model loads.
    stop_engine(shared, slot);
    set_progress(shared, id, progress("loading", ""));
    let setup = &shared.setup;
    let plan = match pick::plan(&setup.config, want.models, &setup.limits, (setup.probe)()) {
        Ok(plan) => plan,
        Err(why) => return failed("model_unavailable", why),
    };
    if !audio::is_audio_backend(&plan.backend) {
        return failed("model_unavailable", format!("{} is not run by an audio engine", plan.id));
    }
    let request = match audio::request(&job.params, &plan.recipe) {
        Ok(request) => request,
        Err(refusal) => return failed(refusal.code, refusal.message),
    };
    set_progress(shared, id, progress("generating", &format!("{} s of music", request.seconds)));
    let started = Instant::now();
    match launcher.audio(&plan, &request, &stop) {
        Err(_) if cancelled() => Outcome::Cancelled,
        Err(_) if shared.lock().stopping => failed("host_stopped", "the host stopped during the job"),
        Err(why) => failed("generation_failed", why),
        Ok(bytes) => {
            let bytes = audio::trim_wav(&bytes, request.seconds);
            match audio::read_wav(&bytes).and_then(|info| audio::check(&info).map(|()| info)) {
                Ok(info) => Outcome::Done(audio::result(&bytes, &info, &plan.id, started.elapsed())),
                Err(why) => failed("generation_failed", why),
            }
        }
    }
}

/// Read the engine's job until it ends, copying its progress and preview, and pass on a cancel.
fn follow(shared: &Shared, running: &mut Running, id: &str, native: &str, mode: Mode, label: &str) -> Outcome {
    let address = running.engine.address();
    let path = format!("/sdcpp/v1/jobs/{native}");
    let (mut asked_to_stop, mut errors) = (false, 0);
    loop {
        let (cancel, stopping) = {
            let state = shared.lock();
            (state.jobs.get(id).is_none_or(|entry| entry.cancel), state.stopping)
        };
        if (cancel || stopping) && !asked_to_stop {
            asked_to_stop = true;
            let _ =
                http::call_json(&address, "POST", &format!("{path}/cancel"), Some(&json!({})), Duration::from_secs(30));
        }
        match http::call_json(&address, "GET", &path, None, Duration::from_secs(60)) {
            Ok((200, reading)) => {
                errors = 0;
                let status = reading.get("status").and_then(Value::as_str).unwrap_or("");
                match status {
                    "completed" => {
                        let native_result = reading.get("result").cloned().unwrap_or(Value::Null);
                        return contract::result_from_native(mode, &native_result, label)
                            .map_or_else(|why| failed("generation_failed", why), Outcome::Done);
                    }
                    "failed" => {
                        let error = reading.get("error").cloned().unwrap_or(Value::Null);
                        let text = |key: &str| error.get(key).and_then(Value::as_str).map(str::to_string);
                        let message = text("message").unwrap_or_else(|| "the engine's job failed".into());
                        return failed(&text("code").unwrap_or_else(|| "generation_failed".into()), message);
                    }
                    "cancelled" if stopping && !cancel => {
                        return failed("host_stopped", "the host stopped during the job")
                    }
                    "cancelled" => return Outcome::Cancelled,
                    _ => {
                        if let Some(entry) = shared.lock().jobs.get_mut(id) {
                            entry.progress = reading.get("progress").cloned().unwrap_or(Value::Null);
                            entry.preview = reading.get("preview").cloned().unwrap_or(Value::Null);
                        }
                    }
                }
            }
            Ok((status, reply)) => {
                let (code, message) = engine_error(&reply, status);
                return failed(&code, message);
            }
            Err(why) => {
                errors += 1;
                if !running.engine.alive() {
                    return failed("engine_exited", "the engine exited during the job; its log is above");
                }
                if errors > READ_RETRIES {
                    return failed("engine_unreachable", why);
                }
            }
        }
        std::thread::sleep(shared.setup.poll);
    }
}

fn finish(shared: &Shared, id: &str, outcome: Outcome) {
    let mut state = shared.lock();
    if let Some(entry) = state.jobs.get_mut(id) {
        entry.completed = Some(now_ms());
        entry.work = None;
        match outcome {
            Outcome::Done(result) => {
                entry.status = "completed";
                entry.result = result;
                entry.preview = Value::Null;
            }
            Outcome::Failed(code, message) => {
                println!("job     {id} failed: {code}: {message}");
                entry.status = "failed";
                entry.error = error_json(&code, &message);
            }
            Outcome::Cancelled => {
                entry.status = "cancelled";
                entry.error = error_json("cancelled", "job cancelled by client");
            }
        }
    }
    let mut finished: Vec<(u64, String)> =
        state.jobs.iter().filter(|(_, e)| is_terminal(e.status)).map(|(id, e)| (e.seq, id.clone())).collect();
    if finished.len() > KEPT_JOBS {
        finished.sort();
        for (_, old) in finished.iter().take(finished.len() - KEPT_JOBS) {
            state.jobs.remove(old);
        }
    }
}
