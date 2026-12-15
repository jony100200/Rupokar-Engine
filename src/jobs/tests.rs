//! The job host driven over HTTP with a stand-in engine: no GPU, no model files
//! with weights, no engine binary. The stand-in speaks the engine server's native
//! API (`/sdcpp/v1/...`) and records what it was started with and sent.

use super::engine::{Engine, Launcher};
use super::http::{self, call_json, read_request, write_response, write_typed};
use super::pick::Limits;
use super::*;
use crate::config::{self, Overrides};
use crate::machine::Gpu;
use crate::run::Plan;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy, Default)]
struct Script {
    /// Native jobs stay `generating` until cancelled.
    hold: bool,
    /// Native jobs fail.
    fail: bool,
    /// Readings of a native job that say `generating` before it completes (at least one).
    generating: u32,
}

/// (plan id, files, ControlNet, VRAM budget) of one engine start.
type Start = (String, Vec<(String, PathBuf)>, Option<PathBuf>, Option<f64>);

#[derive(Default)]
struct Log {
    starts: Vec<Start>,
    stops: usize,
    /// (route, body) of every job and upscale the engine was sent.
    sent: Vec<(String, Value)>,
    cancels: usize,
    active: usize,
    max_active: usize,
}

#[derive(Default)]
struct NativeJob {
    body: Value,
    video: bool,
    readings: u32,
    cancelled: bool,
    ended: bool,
}

struct Fake {
    log: Arc<Mutex<Log>>,
    jobs: Mutex<Vec<NativeJob>>,
    script: Script,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

impl Fake {
    fn end(&self, job: &mut NativeJob) {
        if !job.ended {
            job.ended = true;
            lock(&self.log).active -= 1;
        }
    }

    fn reading(&self, index: usize) -> (u16, Value) {
        let mut jobs = lock(&self.jobs);
        let Some(job) = jobs.get_mut(index) else { return (404, json!({"error": "no such job"})) };
        job.readings += 1;
        if job.cancelled {
            self.end(job);
            return (200, json!({"status": "cancelled", "error": {"code": "cancelled", "message": "x"}}));
        }
        if self.script.fail {
            self.end(job);
            return (200, json!({"status": "failed", "error": {"code": "generation_failed", "message": "boom"}}));
        }
        if self.script.hold || job.readings <= self.script.generating.max(1) {
            let progress = json!({"stage": "sampling", "completed": 1, "total": 2, "unit": "steps"});
            let preview = json!({"pass": 1, "step": 1, "total_steps": 2, "b64_json": "UFJFVklFVw=="});
            return (200, json!({"status": "generating", "progress": progress, "preview": preview}));
        }
        self.end(job);
        let result = if job.video {
            json!({"b64_json": "V0VCTQ==", "mime_type": "video/webm", "fps": 16, "frame_count": 33})
        } else {
            let count = job.body["batch_count"].as_u64().unwrap_or(1);
            let images: Vec<Value> = (0..count).map(|i| json!({"index": i, "b64_json": "SU1H"})).collect();
            json!({"output_format": "png", "images": images})
        };
        (200, json!({"status": "completed", "result": result, "error": null}))
    }

    fn cancel(&self, path: &str) -> (u16, Value) {
        let rest = path.strip_prefix("/sdcpp/v1/jobs/n").and_then(|r| r.strip_suffix("/cancel"));
        let Some(index) = rest.and_then(|r| r.parse::<usize>().ok()) else {
            return (404, json!({"error": "not found"}));
        };
        lock(&self.log).cancels += 1;
        if let Some(job) = lock(&self.jobs).get_mut(index) {
            job.cancelled = true;
        }
        (200, json!({"cancel_requested": true}))
    }

    fn answer(&self, method: &str, path: &str, body: &[u8]) -> (u16, Value) {
        let body: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
        match (method, path) {
            ("GET", "/v1/models") => (200, json!({"data": []})),
            ("POST", "/sdcpp/v1/img_gen" | "/sdcpp/v1/vid_gen") => {
                let mut log = lock(&self.log);
                log.sent.push((path.to_string(), body.clone()));
                log.active += 1;
                log.max_active = log.max_active.max(log.active);
                let mut jobs = lock(&self.jobs);
                jobs.push(NativeJob { body, video: path.ends_with("vid_gen"), ..NativeJob::default() });
                (202, json!({"id": format!("n{}", jobs.len() - 1), "status": "queued"}))
            }
            ("POST", "/sdcpp/v1/upscale") => {
                lock(&self.log).sent.push((path.to_string(), body.clone()));
                (200, json!({"images": [{"index": 0, "b64_json": "VVA="}], "upscaler": body["upscaler"]}))
            }
            ("POST", _) => self.cancel(path),
            ("GET", _) => match path.strip_prefix("/sdcpp/v1/jobs/n").and_then(|r| r.parse::<usize>().ok()) {
                Some(index) => self.reading(index),
                None => (404, json!({"error": "not found"})),
            },
            _ => (404, json!({"error": "not found"})),
        }
    }
}

struct FakeEngine {
    address: String,
    stop: Arc<AtomicBool>,
    log: Arc<Mutex<Log>>,
}

impl Engine for FakeEngine {
    fn address(&self) -> String {
        self.address.clone()
    }
    fn alive(&mut self) -> bool {
        !self.stop.load(Ordering::Relaxed)
    }
    fn quiet_secs(&self) -> u64 {
        0
    }
}

impl Drop for FakeEngine {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = std::net::TcpStream::connect(&self.address);
        lock(&self.log).stops += 1;
    }
}

struct FakeLauncher {
    log: Arc<Mutex<Log>>,
    script: Script,
}

impl Launcher for FakeLauncher {
    fn start(
        &mut self,
        plan: &Plan,
        control_net: Option<&Path>,
        _stop: &dyn Fn() -> bool,
    ) -> Result<Box<dyn Engine>, String> {
        let start = (plan.id.clone(), plan.files.clone(), control_net.map(Path::to_path_buf), plan.budget_gb);
        lock(&self.log).starts.push(start);
        let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
        let address = listener.local_addr().map_err(|e| e.to_string())?.to_string();
        let stop = Arc::new(AtomicBool::new(false));
        let fake = Arc::new(Fake { log: self.log.clone(), jobs: Mutex::new(Vec::new()), script: self.script });
        let stopped = stop.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stopped.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(mut stream) = stream else { continue };
                let Ok(request) = read_request(&mut stream) else { continue };
                if request.target == "/page?x=1" {
                    let _ = write_typed(&mut stream, 200, "text/html", b"<p>x=1</p>");
                    continue;
                }
                let (status, body) = fake.answer(&request.method, &request.path, &request.body);
                let _ = write_response(&mut stream, status, body.to_string().as_bytes());
            }
        });
        Ok(Box::new(FakeEngine { address, stop, log: self.log.clone() }))
    }

    fn audio(&mut self, plan: &Plan, request: &audio::Request, _stop: &dyn Fn() -> bool) -> Result<Vec<u8>, String> {
        let body = json!({"recipe": plan.id, "backend": plan.backend, "seconds": request.seconds,
                          "lyrics": request.lyrics, "seed": request.seed, "steps": request.steps});
        lock(&self.log).sent.push(("audio".to_string(), body));
        if self.script.fail {
            return Err("boom".into());
        }
        // Half a second of a square wave at half scale, stereo PCM16.
        let samples: Vec<u8> =
            (0..4800).flat_map(|i: i32| (if i % 4 < 2 { 16384i16 } else { -16384 }).to_le_bytes()).collect();
        let mut wav = b"RIFF".to_vec();
        wav.extend((36 + samples.len() as u32).to_le_bytes());
        wav.extend(b"WAVEfmt ");
        wav.extend(16u32.to_le_bytes());
        wav.extend(1u16.to_le_bytes());
        wav.extend(2u16.to_le_bytes());
        wav.extend(4800u32.to_le_bytes());
        wav.extend((4800u32 * 4).to_le_bytes());
        wav.extend(4u16.to_le_bytes());
        wav.extend(16u16.to_le_bytes());
        wav.extend(b"data");
        wav.extend((samples.len() as u32).to_le_bytes());
        wav.extend(samples);
        Ok(wav)
    }

    fn native_video(
        &mut self,
        plan: &Plan,
        request: &crate::native_video::VideoRequest,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<u8>, String> {
        let body = json!({
            "recipe": plan.id,
            "backend": plan.backend,
            "prompt": request.prompt,
            "width": request.width,
            "height": request.height,
            "frames": request.frames,
            "fps": request.fps,
            "steps": request.steps,
            "seed": request.seed,
            "has_ref_image": request.ref_image.is_some(),
        });
        {
            let mut log = lock(&self.log);
            log.sent.push(("native_video".to_string(), body));
            log.active += 1;
            log.max_active = log.max_active.max(log.active);
        }
        let result = (|| {
            if self.script.hold {
                let started = Instant::now();
                while started.elapsed() < Duration::from_secs(5) {
                    if stop() {
                        return Err("stopped during the job".into());
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
            if self.script.fail {
                return Err("boom".into());
            }
            Ok(b"FTYPMP4!".to_vec())
        })();
        lock(&self.log).active -= 1;
        result
    }
}

const MEASURED: &str =
    "date = \"d\"\ncard = \"c\"\ngpu_match = \"Test GPU\"\nbackend = \"cuda\"\nengine = \"e\"\nlabel = \"Supported\"\n";

fn recipe_text(head: &str, files: &[(&str, &str)], tiers: &[(u32, f64, f64)]) -> String {
    let mut text = format!("name = \"t\"\n{head}\n[files]\n");
    for (option, path) in files {
        text.push_str(&format!("{option} = \"{path}\"\n"));
    }
    text.push_str("[generate]\nsteps = 8\ncfg_scale = 1.0\nsampler = \"euler\"\nwidth = 768\nheight = 768\n");
    for (budget, warm, vram) in tiers {
        text.push_str(&format!(
            "[[measured]]\n{MEASURED}budget_gb = {budget}\nwarm_s = {warm}\nvram_gb = {vram}\nram_gb = 1.0\n"
        ));
    }
    text
}

const FILES: [&str; 13] = [
    "models/diffusion_models/Z/zimage-q5.gguf",
    "models/text_encoders/qwen3-4b.gguf",
    "models/vae/ae.safetensors",
    "models/unet/klein-4b.gguf",
    "models/vae/flux2-vae.safetensors",
    "models/unet/other-dit.gguf",
    "models/text_encoders/qwen_2.5_vl.safetensors",
    "models/unet/wan-t2v.gguf",
    "models/text_encoders/umt5-xxl.safetensors",
    "models/controlnet/union/promax.safetensors",
    "models/upscale_models/4x-ultra.pth",
    "loras/style/ink.safetensors",
    "models/audiocpp/ace/ace-q6.gguf",
];

fn write_recipes(dir: &Path) {
    let qwen = ("llm", "text_encoders/qwen3-4b.gguf");
    let recipes = [
        (
            "zimage",
            recipe_text(
                "roles = [\"draft\"]\nsigma_max = 1.0",
                &[("diffusion-model", "diffusion_models/Z/zimage-q5.gguf"), qwen, ("vae", "vae/ae.safetensors")],
                &[(8, 5.0, 6.0), (4, 9.0, 3.5)],
            ),
        ),
        (
            "klein",
            recipe_text(
                "roles = [\"edit\", \"draft\"]\nsigma_max = 14.6",
                &[("diffusion-model", "unet/klein-4b.gguf"), qwen, ("vae", "vae/flux2-vae.safetensors")],
                &[(6, 7.0, 5.0)],
            ),
        ),
        (
            "wan",
            recipe_text(
                "roles = [\"video\"]\ntasks = [\"t2v\", \"i2v\"]",
                &[
                    ("diffusion-model", "unet/wan-t2v.gguf"),
                    ("t5xxl", "text_encoders/umt5-xxl.safetensors"),
                    ("vae", "vae/ae.safetensors"),
                ],
                &[(8, 20.0, 7.0)],
            ),
        ),
        ("huge", recipe_text("roles = [\"huge\"]", &[("diffusion-model", "unet/klein-4b.gguf")], &[(64, 1.0, 100.0)])),
    ];
    let music = "name = \"m\"
roles = [\"music\"]
tasks = [\"music\"]
[files]
model = \"audiocpp/ace/ace-q6.gguf\"
                 [generate]
steps = 8
cfg_scale = 1.0
sampler = \"euler\"
[audio]
family = \"ace_step\"
route = \"text2music\"
                 [[measured]]
date = \"d\"
card = \"c\"
gpu_match = \"Test GPU\"
backend = \"audiocpp-vulkan\"
engine = \"e\"
                 label = \"Supported\"
budget_gb = 16
warm_s = 20.0
vram_gb = 6.0
ram_gb = 1.0
";
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("music.toml"), music).unwrap();
    for (id, text) in &recipes {
        std::fs::write(dir.join(format!("{id}.toml")), text).unwrap();
    }
}

struct World {
    dir: PathBuf,
    host: Option<Host>,
    address: String,
    log: Arc<Mutex<Log>>,
}

impl Drop for World {
    fn drop(&mut self) {
        if let Some(host) = self.host.take() {
            host.shutdown();
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn world(name: &str, script: Script, max_queue: usize) -> World {
    world_with(name, script, max_queue, |_| {})
}

fn world_with(name: &str, script: Script, max_queue: usize, tweak: impl FnOnce(&mut crate::config::Config)) -> World {
    let dir = std::env::temp_dir().join(format!("rupokar_jobs_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for file in FILES {
        let path = dir.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, file).unwrap();
    }
    write_recipes(&dir.join("recipes"));
    let overrides = Overrides {
        models: vec![dir.join("models")],
        recipes: Some(dir.join("recipes")),
        server: vec!["cuda=fake-server".into(), "audiocpp-vulkan=fake-audio".into()],
        loras: vec![dir.join("loras")],
        ..Overrides::default()
    };
    let mut config = config::resolve(None, &Default::default(), &overrides, None).unwrap();
    tweak(&mut config);
    let log = Arc::new(Mutex::new(Log::default()));
    let gpu = Gpu::fake("NVIDIA Test GPU", 16384, 1024);
    let setup = Setup {
        config,
        probe: Box::new(move || Machine { ram_total_gb: 64.0, ram_free_gb: 32.0, gpus: vec![gpu.clone()] }),
        limits: Limits::default(),
        max_queue,
        idle: None,
        staging: Staging::prepare(dir.join("staging")).unwrap(),
        poll: Duration::from_millis(2),
    };
    let host = Host::start(setup, Box::new(FakeLauncher { log: log.clone(), script }), None);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap().to_string();
    host.listen(listener);
    World { dir, host: Some(host), address, log }
}

fn job(task: &str, model: Value, params: Value) -> Value {
    let mode = match task {
        "upscale" => "upscale",
        "music" => "audio_gen",
        "t2v" | "i2v" | "flf2v" | "ref2v" => "vid_gen",
        _ => "img_gen",
    };
    json!({"contract": "rupokar.job/1", "mode": mode, "task": task, "model": model, "params": params})
}

fn picture() -> Value {
    json!({"prompt": "a red apple", "width": 64, "height": 48, "seed": 7,
           "sample_params": {"sample_method": "euler", "sample_steps": 4, "guidance": {"txt_cfg": 1.0}}})
}

impl World {
    fn call(&self, method: &str, path: &str, body: Option<&Value>) -> (u16, Value) {
        call_json(&self.address, method, path, body, Duration::from_secs(10)).unwrap()
    }

    fn post(&self, job: &Value) -> (u16, Value) {
        self.call("POST", JOBS_PATH, Some(job))
    }

    fn submit(&self, job: &Value) -> String {
        let (status, reply) = self.post(job);
        assert_eq!((status, reply["status"].as_str()), (202, Some("queued")), "{reply}");
        reply["id"].as_str().unwrap().to_string()
    }

    fn read(&self, id: &str) -> Value {
        self.call("GET", &format!("{JOBS_PATH}/{id}"), None).1
    }

    fn cancel(&self, id: &str) -> (u16, Value) {
        self.call("POST", &format!("{JOBS_PATH}/{id}/cancel"), Some(&json!({})))
    }

    /// Read the job until it ends; the readings on the way are returned with it.
    fn wait(&self, id: &str) -> (Value, Vec<Value>) {
        let mut seen = Vec::new();
        for _ in 0..2000 {
            let reading = self.read(id);
            if is_terminal(reading["status"].as_str().unwrap_or("")) {
                return (reading, seen);
            }
            seen.push(reading);
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("job {id} did not end");
    }

    fn wait_for(&self, id: &str, status: &str) {
        for _ in 0..2000 {
            if self.read(id)["status"] == status && self.log().active > 0 {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("job {id} never became {status}");
    }

    fn run(&self, job: &Value) -> Value {
        let id = self.submit(job);
        self.wait(&id).0
    }

    fn log(&self) -> MutexGuard<'_, Log> {
        lock(&self.log)
    }
}

#[test]
fn a_picture_job_runs_on_the_recipe_for_its_role() {
    let w = world("role", Script { generating: 40, ..Script::default() }, 4);
    let mut params = picture();
    params["batch_count"] = json!(2);
    let id = w.submit(&job("txt2img", json!({"role": "draft", "files": []}), params.clone()));
    let (done, seen) = w.wait(&id);
    assert_eq!(done["status"], "completed", "{done}");
    let outputs = done["result"]["outputs"].as_array().unwrap();
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0], json!({"kind": "image", "b64_json": "SU1H", "mime_type": "image/png"}));
    assert_eq!(done["result"]["recipe"], "zimage");
    assert!(seen.iter().any(|r| r["progress"]["unit"] == "steps" && r["preview"]["b64_json"] == "UFJFVklFVw=="));
    let log = w.log();
    assert_eq!(log.starts.len(), 1);
    assert_eq!((log.starts[0].0.as_str(), log.starts[0].3), ("zimage", Some(8.0)));
    assert_eq!(log.sent, vec![("/sdcpp/v1/img_gen".to_string(), params)], "params are forwarded unchanged");
}

#[test]
fn bad_jobs_are_refused_with_400_and_reach_no_engine() {
    let w = world("refuse", Script::default(), 4);
    let draft = json!({"role": "draft"});
    let (status, reply) = w.call("POST", JOBS_PATH, Some(&json!("not a job")));
    assert_eq!((status, reply["code"].as_str()), (400, Some("unsupported_contract")));
    let mut other = job("txt2img", draft.clone(), picture());
    other["contract"] = json!("rupokar.job/2");
    let lora = |path: &str| json!({"lora": [{"path": path, "multiplier": 1.0}]});
    let missing = json!({"files": [{"kind": "diffusion_model", "name": "unet/missing"}]});
    let cases = [
        (other, "unsupported_contract"),
        (job("txt2img", json!({"role": "draft", "recipe": "zimage"}), picture()), "invalid_model"),
        (job("txt2img", json!({"recipe": "nope"}), picture()), "unknown_model"),
        (job("txt2img", json!({"role": "nope"}), picture()), "unknown_model"),
        (job("txt2img", json!({"files": []}), picture()), "invalid_model"),
        (job("edit", json!({"recipe": "zimage"}), picture()), "unsupported_task"),
        (job("t2v", json!({"role": "draft"}), picture()), "unsupported_task"),
        (job("txt2img", missing, picture()), "model_not_found"),
        (job("txt2img", draft.clone(), lora("style/missing")), "lora_not_found"),
        (job("txt2img", draft.clone(), lora("../x")), "invalid_model"),
        (job("upscale", json!({}), json!({"image": "x", "upscaler": "8x-missing"})), "model_not_found"),
    ];
    for (body, code) in cases {
        let (status, reply) = w.post(&body);
        assert_eq!((status, reply["code"].as_str()), (400, Some(code)), "{body} -> {reply}");
    }
    let mut no_sigma = job("t2v", json!({"role": "video"}), json!({"sample_params": {"custom_sigmas": [1.0, 0.0]}}));
    no_sigma["sigmas_relative"] = json!(true);
    assert_eq!(w.post(&no_sigma).1["code"], "unsupported_sigmas");
    let mut net = job("txt2img", draft, picture());
    net["control_net"] = json!("union/missing");
    assert_eq!(w.post(&net).1["code"], "model_not_found");
    assert!(w.log().starts.is_empty() && w.log().sent.is_empty());
}

#[test]
fn jobs_by_file_names_pick_the_matching_recipe_and_keep_it_loaded() {
    let w = world("files", Script::default(), 4);
    let files = json!({"files": [
        {"kind": "diffusion_model", "name": "klein-4b"},
        {"kind": "text_encoder", "name": "qwen3-4b", "type": "flux2"},
        {"kind": "vae", "name": "flux2-vae"}]});
    assert_eq!(w.run(&job("txt2img", files.clone(), picture()))["result"]["recipe"], "klein");
    assert_eq!(w.run(&job("edit", files, picture()))["result"]["recipe"], "klein");
    assert_eq!(w.log().starts.len(), 1, "the loaded recipe is kept");
    // The draft role includes the loaded recipe, so it stays rather than reloading the faster one.
    assert_eq!(w.run(&job("txt2img", json!({"role": "draft"}), picture()))["result"]["recipe"], "klein");
    assert_eq!(w.run(&job("txt2img", json!({"recipe": "zimage"}), picture()))["result"]["recipe"], "zimage");
    let log = w.log();
    let started: Vec<&str> = log.starts.iter().map(|s| s.0.as_str()).collect();
    assert_eq!((started, log.stops), (vec!["klein", "zimage"], 1), "one model resident at a time");
}

#[test]
fn a_role_prefers_its_recipe_with_the_named_files_over_the_loaded_one() {
    let w = world("role-files", Script::default(), 4);
    assert_eq!(w.run(&job("edit", json!({"role": "edit"}), picture()))["result"]["recipe"], "klein");
    let named = json!({"role": "draft", "files": [{"kind": "diffusion_model", "name": "Z/zimage-q5"}]});
    assert_eq!(w.run(&job("txt2img", named, picture()))["result"]["recipe"], "zimage");
    // A named file no recipe of the role has leaves the choice to the role.
    let other = json!({"role": "draft", "files": [{"kind": "diffusion_model", "name": "unknown"}]});
    assert_eq!(w.run(&job("txt2img", other, picture()))["result"]["recipe"], "zimage");
}

#[test]
fn files_no_recipe_covers_make_an_ad_hoc_set() {
    let w = world("adhoc", Script::default(), 4);
    let files = json!({"files": [
        {"kind": "diffusion_model", "name": "other-dit"},
        {"kind": "text_encoder", "name": "qwen_2.5_vl", "type": "qwen_image"},
        {"kind": "vae", "name": "ae"}]});
    let done = w.run(&job("txt2img", files, picture()));
    assert_eq!((done["status"].as_str(), done["result"]["recipe"].as_str()), (Some("completed"), Some("ad-hoc")));
    let log = w.log();
    let (id, files, _, budget) = &log.starts[0];
    let options: Vec<&str> = files.iter().map(|(option, _)| option.as_str()).collect();
    assert_eq!((id.as_str(), options, *budget), ("ad-hoc", vec!["diffusion-model", "llm", "vae"], Some(4.0)));
    assert!(files[0].1.ends_with("unet/other-dit.gguf") && files[2].1.ends_with("vae/ae.safetensors"));
}

#[test]
fn loras_controlnets_and_relative_sigmas_are_resolved_for_the_engine() {
    let w = world("extras", Script::default(), 4);
    let mut params = picture();
    params["lora"] = json!([{"path": "style/ink", "multiplier": 0.8}]);
    params["sample_params"]["custom_sigmas"] = json!([1.0, 0.5, 0.0]);
    let mut body = job("txt2img", json!({"recipe": "klein"}), params);
    body["control_net"] = json!("union/promax");
    body["sigmas_relative"] = json!(true);
    assert_eq!(w.run(&body)["status"], "completed");
    {
        let log = w.log();
        let sent = &log.sent[0].1;
        assert_eq!(sent["lora"][0], json!({"path": "style/ink.safetensors", "multiplier": 0.8}));
        assert_eq!(sent["sample_params"]["custom_sigmas"], json!([14.6, 7.3, 0.0]), "klein's sigma_max is 14.6");
        assert!(log.starts[0].2.as_ref().unwrap().ends_with("controlnet/union/promax.safetensors"));
    }
    assert!(w.dir.join("staging/loras/style/ink.safetensors").is_file());
    // A job without a ControlNet keeps the engine; the same ControlNet again keeps it too.
    assert_eq!(w.run(&job("txt2img", json!({"recipe": "klein"}), picture()))["status"], "completed");
    assert_eq!(w.run(&body)["status"], "completed");
    assert_eq!(w.log().starts.len(), 1);
    let mut flow = job("txt2img", json!({"recipe": "zimage"}), picture());
    flow["params"]["sample_params"]["custom_sigmas"] = json!([1.0, 0.25]);
    flow["sigmas_relative"] = json!(true);
    assert_eq!(w.run(&flow)["status"], "completed");
    assert_eq!(w.log().sent.last().unwrap().1["sample_params"]["custom_sigmas"], json!([1.0, 0.25]));
}

#[test]
fn an_upscale_job_needs_no_model() {
    let w = world("upscale", Script::default(), 4);
    let body = job(
        "upscale",
        json!({"files": [{"kind": "upscale_model", "name": "4x-ultra"}]}),
        json!({"image": "data:image/png;base64,AAAA", "upscaler": "4x-ultra", "repeats": 1}),
    );
    let done = w.run(&body);
    assert_eq!(done["result"]["outputs"][0], json!({"kind": "image", "b64_json": "VVA=", "mime_type": "image/png"}));
    assert!(w.dir.join("staging/upscalers/4x-ultra.pth").is_file());
    {
        let log = w.log();
        assert_eq!(log.sent[0].0, "/sdcpp/v1/upscale");
        assert_eq!(log.sent[0].1["upscaler"], "4x-ultra");
        assert!(log.starts[0].1.is_empty(), "the engine was started without a model");
    }
    // With a model loaded, an upscale runs on it without a reload.
    assert_eq!(w.run(&job("txt2img", json!({"recipe": "zimage"}), picture()))["status"], "completed");
    assert_eq!(w.run(&body)["status"], "completed");
    assert_eq!(w.log().starts.len(), 2);
}

#[test]
fn a_video_job_returns_the_video() {
    let w = world("video", Script::default(), 4);
    let done = w.run(&job("t2v", json!({"role": "video"}), json!({"prompt": "waves", "video_frames": 33, "fps": 16})));
    let video =
        json!({"kind": "video", "b64_json": "V0VCTQ==", "mime_type": "video/webm", "frame_count": 33, "fps": 16});
    assert_eq!(done["result"]["outputs"][0], video);
    assert_eq!(w.log().sent[0].0, "/sdcpp/v1/vid_gen");
}

#[test]
fn cancel_stops_a_running_job_and_a_queued_one_never_runs() {
    let w = world("cancel", Script { hold: true, ..Script::default() }, 4);
    let body = job("txt2img", json!({"role": "draft"}), picture());
    let (first, second) = (w.submit(&body), w.submit(&body));
    w.wait_for(&first, "generating");
    let (status, queued) = w.cancel(&second);
    assert_eq!((status, queued["status"].as_str()), (200, Some("cancelled")));
    assert_eq!(w.cancel(&first).1["cancel_requested"], true);
    assert_eq!(w.cancel(&first).0, 200, "repeating a cancel is safe");
    let (done, _) = w.wait(&first);
    assert_eq!((done["status"].as_str(), done["error"]["code"].as_str()), (Some("cancelled"), Some("cancelled")));
    assert_eq!(w.cancel(&first).1["status"], "cancelled");
    let log = w.log();
    assert_eq!((log.sent.len(), log.cancels), (1, 1), "the queued job never reached the engine");
}

#[test]
fn a_full_queue_answers_429() {
    let w = world("full", Script { hold: true, ..Script::default() }, 1);
    let body = job("txt2img", json!({"role": "draft"}), picture());
    let running = w.submit(&body);
    w.wait_for(&running, "generating");
    let waiting = w.submit(&body);
    let (status, reply) = w.post(&body);
    assert_eq!((status, reply["code"].as_str()), (429, Some("queue_full")));
    assert_eq!(w.read(&waiting)["queue_position"], 1);
    for id in [&waiting, &running] {
        w.cancel(id);
    }
    assert_eq!(w.wait(&running).0["status"], "cancelled");
}

#[test]
fn failures_keep_the_words_of_whoever_refused() {
    let w = world("fail", Script { fail: true, ..Script::default() }, 4);
    let done = w.run(&job("txt2img", json!({"role": "draft"}), picture()));
    assert_eq!(done["error"], json!({"code": "generation_failed", "message": "boom"}));
    // Nothing measured fits: the planner's own words, as `run` would print them.
    let done = w.run(&job("txt2img", json!({"role": "huge"}), picture()));
    let message = done["error"]["message"].as_str().unwrap();
    assert_eq!(done["error"]["code"], "model_unavailable");
    assert!(
        message.contains("can run on this machine right now") && message.contains("nothing measured fits"),
        "{message}"
    );
}

#[test]
fn jobs_run_one_at_a_time_and_unknown_ids_are_404() {
    let w = world("serial", Script::default(), 8);
    assert_eq!(w.call("GET", &format!("{JOBS_PATH}/nope"), None).0, 404);
    assert_eq!(w.cancel("nope").0, 404);
    let ids: Vec<String> = (0..4).map(|_| w.submit(&job("txt2img", json!({"role": "draft"}), picture()))).collect();
    for id in &ids {
        assert_eq!(w.wait(id).0["status"], "completed");
    }
    assert_eq!(w.log().max_active, 1);
}

#[test]
fn other_paths_reach_the_running_engine() {
    let w = world("proxy", Script::default(), 4);
    assert_eq!(w.call("GET", "/v1/models", None).0, 503);
    assert_eq!(w.run(&job("txt2img", json!({"role": "draft"}), picture()))["status"], "completed");
    assert_eq!(w.call("GET", "/v1/models", None), (200, json!({"data": []})));
    let page = http::send(&w.address, "GET", "/page?x=1", None, Duration::from_secs(5)).unwrap();
    assert_eq!((page.status, page.content_type.as_str(), page.body.as_slice()), (200, "text/html", &b"<p>x=1</p>"[..]));
    let (status, reply) = w.call("GET", "/rupokar/v1/status", None);
    assert_eq!((status, reply["model"].as_str(), reply["queued"].as_u64()), (200, Some("zimage"), Some(0)));
}

// ---- mesh jobs, run against a stand-in generator program ----

#[cfg(windows)]
const FAKE_OK: &str = "@echo off\r\n:loop\r\nif \"%~1\"==\"\" goto done\r\nif \"%~1\"==\"--output\" set OUT=%~2\r\nshift\r\ngoto loop\r\n:done\r\necho stage 1 of 3\r\necho %* > \"%OUT%.args\"\r\necho glb> \"%OUT%\"\r\nexit /b 0\r\n";
#[cfg(windows)]
const FAKE_FAIL: &str = "@echo off\r\necho out of memory on the card 1>&2\r\nexit /b 3\r\n";
#[cfg(windows)]
const FAKE_HANG: &str = "@echo off\r\necho started\r\nping -n 60 127.0.0.1 >nul\r\n";
#[cfg(not(windows))]
const FAKE_OK: &str = "#!/bin/sh\nwhile [ $# -gt 0 ]; do [ \"$1\" = --output ] && OUT=$2; shift; done\necho stage 1 of 3\necho \"$@\" > \"$OUT.args\"\necho glb > \"$OUT\"\n";
#[cfg(not(windows))]
const FAKE_FAIL: &str = "#!/bin/sh\necho out of memory on the card >&2\nexit 3\n";
#[cfg(not(windows))]
const FAKE_HANG: &str = "#!/bin/sh\necho started\nsleep 60\n";

/// A world whose `[mesh]` points at a stand-in generator and a small weights tree.
fn mesh_world(name: &str, program: Option<&str>) -> (World, PathBuf) {
    let root = std::env::temp_dir().join(format!("rupokar_mesh_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let weights = root.join("weights");
    for (dir, file) in [
        ("TRELLIS.2/TRELLIS.2-4B", "model.json"),
        ("TRELLIS.2/dinov3-vitl16-pretrain-lvd1689m", "model.safetensors"),
        ("TRELLIS.2/BiRefNet", "model.gguf"),
    ] {
        std::fs::create_dir_all(weights.join(dir)).unwrap();
        std::fs::write(weights.join(dir).join(file), "x").unwrap();
    }
    // A whole (tiny) package: model.json naming one safetensors file that is really there.
    std::fs::create_dir_all(weights.join("TRELLIS.2/TRELLIS.2-4B/ckpts")).unwrap();
    std::fs::write(weights.join("TRELLIS.2/TRELLIS.2-4B/model.json"), r#"{"components": [{"role": "flow", "weights": "ckpts/flow.safetensors"}]}"#).unwrap();
    let mut st = 8u64.to_le_bytes().to_vec();
    st.extend_from_slice(b"{}      ");
    st.extend_from_slice(&[0u8; 8]);
    std::fs::write(weights.join("TRELLIS.2/TRELLIS.2-4B/ckpts/flow.safetensors"), st).unwrap();
    let exe = root.join(if cfg!(windows) { "trellis2-image-to-gltf.cmd" } else { "trellis2-image-to-gltf" });
    if let Some(text) = program {
        std::fs::write(&exe, text).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
    }
    let (out, exe2, weights2) = (root.join("out"), exe.clone(), weights.clone());
    let w = world_with(&format!("mesh_{name}"), Script::default(), 4, move |config| {
        config.output = config::Sourced { value: out, source: "test".into() };
        config.mesh.trellis2 = Some(config::Sourced { value: exe2, source: "test".into() });
        config.mesh.weights = config::Sourced { value: vec![weights2], source: "test".into() };
    });
    (w, root)
}

fn mesh_body(root: &Path, extra: Value) -> Value {
    let image = root.join("in.png");
    std::fs::write(&image, "png").unwrap();
    let mut body = json!({"contract": "rupokar.job/1", "kind": "mesh", "image": image.to_string_lossy(), "pipeline": "trellis2"});
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

#[test]
fn a_mesh_job_runs_the_generator_and_frees_the_image_engine_first() {
    let (w, root) = mesh_world("ok", Some(FAKE_OK));
    // An image job first, so an engine is resident that the mesh job has to send away.
    let id = w.submit(&job("txt2img", json!({"role": "draft", "files": []}), picture()));
    assert_eq!(w.wait(&id).0["status"], "completed");
    let (starts, stops) = {
        let log = w.log();
        (log.starts.len(), log.stops)
    };
    assert_eq!((starts, stops), (1, 0));
    let id = w.submit(&mesh_body(&root, json!({"profile": "1024", "shape_only": true, "seed": 5})));
    let (done, _) = w.wait(&id);
    assert_eq!((done["status"].as_str(), done["kind"].as_str()), (Some("completed"), Some("mesh")), "{done}");
    let output = &done["result"]["outputs"][0];
    assert_eq!((output["kind"].as_str(), output["mime_type"].as_str()), (Some("mesh"), Some("model/gltf-binary")));
    let path = PathBuf::from(output["path"].as_str().unwrap());
    assert!(path.is_file() && path.starts_with(root.join("out")), "{path:?}");
    assert_eq!((done["result"]["pipeline"].as_str(), done["result"]["seed"].as_u64()), (Some("trellis2"), Some(5)));
    assert_eq!(w.log().stops, 1, "the image engine made room for the generator");
    assert!(done["result"]["peak_ram_mb"].as_f64().is_some(), "the generator's peak memory is reported: {done}");
    let args = std::fs::read_to_string(format!("{}.args", path.display())).unwrap();
    for wanted in ["--model", "TRELLIS.2-4B", "--dino", "dinov3-vitl16", "--birefnet", "--pipeline 1024", "--shape-only", "--seed 5", "--image", "--no-model-cache"] {
        assert!(args.contains(wanted), "{wanted} missing from {args}");
    }
    drop(w);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn a_mesh_job_without_the_generator_fails_in_plain_words() {
    let (w, root) = mesh_world("missing", None);
    let done = w.run(&mesh_body(&root, json!({})));
    assert_eq!(done["status"], "failed", "{done}");
    assert_eq!(done["error"]["code"], "engine_unavailable");
    assert!(done["error"]["message"].as_str().unwrap().contains("trellis2-image-to-gltf"), "{done}");
    drop(w);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn a_failing_generator_reports_what_it_said() {
    let (w, root) = mesh_world("fail", Some(FAKE_FAIL));
    let done = w.run(&mesh_body(&root, json!({})));
    assert_eq!((done["status"].as_str(), done["error"]["code"].as_str()), (Some("failed"), Some("generation_failed")));
    assert!(done["error"]["message"].as_str().unwrap().contains("out of memory on the card"), "{done}");
    drop(w);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn a_running_mesh_job_is_cancelled_and_bad_ones_are_refused() {
    let (w, root) = mesh_world("cancel", Some(FAKE_HANG));
    let id = w.submit(&mesh_body(&root, json!({})));
    for _ in 0..2000 {
        let reading = w.read(&id);
        if reading["status"] == "generating" && reading["progress"]["detail"] == "started" {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(w.read(&id)["progress"]["detail"], "started", "the generator's last line is the progress");
    let (status, reply) = w.cancel(&id);
    assert_eq!((status, reply["cancel_requested"].as_bool()), (200, Some(true)));
    let (done, _) = w.wait(&id);
    assert_eq!(done["status"], "cancelled", "{done}");
    let (status, reply) = w.post(&mesh_body(&root, json!({"pipeline": "pixal3d", "profile": "512"})));
    assert_eq!((status, reply["code"].as_str()), (400, Some("invalid_params")));
    let (status, reply) = w.post(&mesh_body(&root, json!({"image": "nowhere.png"})));
    assert_eq!((status, reply["code"].as_str()), (400, Some("image_not_found")));
    drop(w);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn a_music_job_stops_the_picture_engine_and_returns_a_wav() {
    let w = world("music", Script::default(), 4);
    let picture_done = w.run(&job("txt2img", json!({"role": "draft"}), picture()));
    assert_eq!(picture_done["status"], "completed", "{picture_done}");
    let params = json!({"prompt": "calm lo-fi, 85 BPM", "duration": 60, "seed": 42, "instrumental": true, "bpm": 85});
    let done = w.run(&job("music", json!({"role": "music"}), params));
    assert_eq!(done["status"], "completed", "{done}");
    let output = &done["result"]["outputs"][0];
    assert_eq!((output["kind"].as_str(), output["mime_type"].as_str()), (Some("audio"), Some("audio/wav")));
    assert_eq!((output["sample_rate"].as_u64(), output["channels"].as_u64()), (Some(4800), Some(2)));
    assert_eq!(output["duration"], json!(0.5));
    assert!(output["b64_json"].as_str().unwrap().starts_with("UklGR"), "a RIFF header");
    assert_eq!(done["result"]["recipe"], "music");
    let log = w.log();
    assert_eq!(log.stops, 1, "the picture engine went before the music model loaded");
    let (route, body) = log.sent.last().unwrap();
    assert_eq!(route, "audio");
    assert_eq!(body["backend"], "audiocpp-vulkan");
    assert_eq!(
        (body["seconds"].as_f64(), body["lyrics"].is_null(), body["steps"].as_u64()),
        (Some(60.0), true, Some(8))
    );
}

#[test]
fn music_jobs_are_checked_at_submission_and_failures_reported() {
    let w = world("music_bad", Script { fail: true, ..Script::default() }, 4);
    for params in [json!({}), json!({"prompt": "x", "duration": 5000})] {
        let (status, reply) = w.post(&job("music", json!({"role": "music"}), params));
        assert_eq!((status, reply["code"].as_str()), (400, Some("invalid_params")), "{reply}");
    }
    let (status, reply) = w.post(&job("music", json!({"role": "draft"}), json!({"prompt": "x"})));
    assert_eq!((status, reply["code"].as_str()), (400, Some("unsupported_task")), "{reply}");
    let failed = w.run(&job("music", json!({"recipe": "music"}), json!({"prompt": "x", "duration": 4})));
    assert_eq!(
        (failed["status"].as_str(), failed["error"]["code"].as_str()),
        (Some("failed"), Some("generation_failed"))
    );
}

fn native_video_world(name: &str, script: Script) -> World {
    world_with(name, script, 4, |config| {
        let models = config.models.value[0].clone();
        for rel in [
            "diffusion_models/choloman.safetensors",
            "text_encoders/te.safetensors",
            "text_encoders/tokenizer.json",
            "vae/sol24.safetensors",
            "vae/audio.safetensors",
        ] {
            let p = models.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, "x").unwrap();
        }
        let recipe = r#"name = "Choloman Native"
roles = ["native-video"]
tasks = ["t2v", "i2v", "ref2v"]
sigma_max = 1.0
[files]
diffusion-model = "diffusion_models/choloman.safetensors"
llm = "text_encoders/te.safetensors"
tokenizer = "text_encoders/tokenizer.json"
vae = "vae/sol24.safetensors"
audio-vae = "vae/audio.safetensors"
[generate]
steps = 8
cfg_scale = 1.0
sampler = "euler"
width = 512
height = 288
frames = 39
fps = 24
[[measured]]
date = "2026-12-13"
card = "Test GPU"
gpu_match = "Test GPU"
backend = "opencl"
engine = "rupokar-native"
label = "Supported"
budget_gb = 4
warm_s = 148.2
vram_gb = 1.9
ram_gb = 1.0
engine_args = ["--prime-host-cache", "--phase-host-cache"]
"#;
        std::fs::write(config.recipes.value.join("choloman.toml"), recipe).unwrap();
        config.engines.insert(
            "opencl".into(),
            config::Sourced { value: PathBuf::from("rupokar-native"), source: "test".into() },
        );
    })
}

#[test]
fn native_video_job_stops_picture_engine_and_returns_mp4() {
    let w = native_video_world("native_vid_ok", Script::default());
    let picture_done = w.run(&job("txt2img", json!({"role": "draft"}), picture()));
    assert_eq!(picture_done["status"], "completed", "{picture_done}");
    let params = json!({"prompt": "samurai ridge", "frames": 22, "seed": 99});
    let done = w.run(&job("t2v", json!({"recipe": "choloman"}), params));
    assert_eq!(done["status"], "completed", "{done}");
    let output = &done["result"]["outputs"][0];
    assert_eq!(
        (
            output["kind"].as_str(),
            output["mime_type"].as_str(),
            output["frame_count"].as_u64(),
            output["fps"].as_u64(),
            output["width"].as_u64(),
            output["height"].as_u64(),
        ),
        (Some("video"), Some("video/mp4"), Some(22), Some(24), Some(512), Some(288))
    );
    assert_eq!(output["b64_json"], "RlRZUE1QNCE=");
    assert_eq!(done["result"]["recipe"], "choloman");
    let log = w.log();
    assert_eq!(log.stops, 1, "the picture engine stopped before native video started");
    let (route, body) = log.sent.last().unwrap();
    assert_eq!(route, "native_video");
    assert_eq!((body["backend"].as_str(), body["frames"].as_u64(), body["seed"].as_i64()), (Some("opencl"), Some(22), Some(99)));
}

#[test]
fn native_video_job_cancels_cleanly_while_running() {
    let w = native_video_world("native_vid_cancel", Script { hold: true, ..Script::default() });
    let id = w.submit(&job("t2v", json!({"recipe": "choloman"}), json!({"prompt": "storm", "frames": 22})));
    w.wait_for(&id, "generating");
    let (status, reply) = w.cancel(&id);
    assert_eq!((status, reply["cancel_requested"].as_bool()), (200, Some(true)));
    let (done, _) = w.wait(&id);
    assert_eq!((done["status"].as_str(), done["error"]["code"].as_str()), (Some("cancelled"), Some("cancelled")));
}

#[test]
fn native_video_job_rejects_bad_geometry_and_missing_prompt() {
    let w = native_video_world("native_vid_bad", Script { fail: true, ..Script::default() });
    for params in [json!({}), json!({"prompt": "x", "frames": 40}), json!({"prompt": "x", "width": 500})] {
        let (status, reply) = w.post(&job("t2v", json!({"recipe": "choloman"}), params));
        assert_eq!((status, reply["code"].as_str()), (400, Some("invalid_params")), "{reply}");
    }
    let failed = w.run(&job("t2v", json!({"recipe": "choloman"}), json!({"prompt": "x", "frames": 22})));
    assert_eq!(
        (failed["status"].as_str(), failed["error"]["code"].as_str()),
        (Some("failed"), Some("generation_failed"))
    );
    // ref2v/i2v require a valid base64 PNG/PPM reference image.
    let (st, reply) = w.post(&job("ref2v", json!({"recipe": "choloman"}), json!({"prompt": "x", "frames": 22})));
    assert_eq!((st, reply["code"].as_str()), (400, Some("invalid_params")), "{reply}");
    let (st, reply) = w.post(&job(
        "ref2v",
        json!({"recipe": "choloman"}),
        json!({"prompt": "x", "frames": 22, "init_image": "not-valid-base64!!!"}),
    ));
    assert_eq!((st, reply["code"].as_str()), (400, Some("invalid_params")), "{reply}");
}

#[test]
fn native_video_ref2v_job_accepts_base64_png_and_forwards_ref() {
    let w = native_video_world("native_vid_ref2v", Script::default());
    let mut buf = Vec::new();
    let mut enc = png::Encoder::new(&mut buf, 32, 32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(&vec![128u8; 32 * 32 * 3]).unwrap();
    drop(writer);
    let uri = format!("data:image/png;base64,{}", audio::base64(&buf));
    let done = w.run(&job(
        "ref2v",
        json!({"recipe": "choloman"}),
        json!({"prompt": "animate hero", "frames": 22, "init_image": uri, "seed": 108}),
    ));
    assert_eq!(done["status"], "completed", "{done}");
    let (route, body) = w.log().sent.last().unwrap().clone();
    assert_eq!(route, "native_video");
    assert_eq!((body["has_ref_image"].as_bool(), body["seed"].as_i64()), (Some(true), Some(108)));
}

#[test]
fn catalog_endpoint_reports_cards_recipes_and_readiness() {
    let w = native_video_world("catalog_ok", Script::default());
    let reply = http::send(&w.address, "GET", "/rupokar/v1/catalog", None, Duration::from_secs(5)).unwrap();
    let body: Value = serde_json::from_slice(&reply.body).unwrap();
    assert_eq!(reply.status, 200, "{body}");
    assert_eq!(body["contract"], "rupokar.catalog/1");
    assert!(body["cards"].as_array().is_some_and(|c| !c.is_empty()), "{body}");
    let recipes = body["recipes"].as_array().expect("recipes array");
    let choloman = recipes.iter().find(|r| r["id"] == "choloman").expect("choloman recipe in catalog");
    assert_eq!(choloman["files_ready"], true);
    assert_eq!(choloman["fit"]["backend"], "opencl");
    assert_eq!(choloman["fit"]["budget_gb"], 4);
}

#[test]
fn http_security_rejects_traversal_invalid_seed_strength_and_recovers_cleanly() {
    let w = native_video_world("sec_recover", Script::default());
    // Path traversal blocked before proxying.
    for bad_path in ["/../secret", "/rupokar/v1/../../etc/passwd", "/a/%2e%2e/b", "/a\\b"] {
        let reply = http::send(&w.address, "GET", bad_path, None, Duration::from_secs(5)).unwrap();
        assert_eq!(reply.status, 400, "path {bad_path} should be 400");
    }
    // Invalid recipe/seed/LoRA strength rejected with 400.
    let (st, r) = w.post(&job("txt2img", json!({"recipe": "../escape"}), picture()));
    assert_eq!((st, r["code"].as_str()), (400, Some("invalid_model")), "{r}");
    let (st, r) = w.post(&job("txt2img", json!({"role": "draft"}), json!({"prompt": "a", "seed": "bad"})));
    assert_eq!((st, r["code"].as_str()), (400, Some("invalid_params")), "{r}");
    let (st, r) = w.post(&job(
        "txt2img",
        json!({"role": "draft"}),
        json!({"prompt": "a", "lora": [{"name": "style/ink", "strength": "oops"}]}),
    ));
    assert_eq!((st, r["code"].as_str()), (400, Some("invalid_params")), "{r}");
    let (st, r) = w.post(&job(
        "txt2img",
        json!({"role": "draft"}),
        json!({"prompt": "a", "lora": [{"path": "style/ink", "strength": 99.0}]}),
    ));
    assert_eq!((st, r["code"].as_str()), (400, Some("invalid_params")), "{r}");
    // Valid LoRA with `name` (ComfyUI compat) AND subsequent healthy job succeed without restarting server.
    let mut good_pic = picture();
    good_pic["lora"] = json!([{"name": "style/ink", "strength": 0.7}]);
    let done1 = w.run(&job("txt2img", json!({"role": "draft"}), good_pic));
    assert_eq!(done1["status"], "completed", "{done1}");
    let done2 = w.run(&job("t2v", json!({"recipe": "choloman"}), json!({"prompt": "ok", "frames": 22, "seed": 7})));
    assert_eq!(done2["status"], "completed", "{done2}");
}
