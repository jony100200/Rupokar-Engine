//! The engine's server process: started on a private loopback port for a plan,
//! never left behind, and replaced when a job needs another model.

use super::audio;
use super::http;
use super::stage::Staging;
use crate::config::Config;
use crate::run::{self, Plan};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A running engine server.
pub trait Engine: Send {
    /// `host:port` it answers on.
    fn address(&self) -> String;
    /// False once the process has exited.
    fn alive(&mut self) -> bool;
    /// Seconds since the engine last logged anything.
    fn quiet_secs(&self) -> u64;
}

/// Starts engines. The real one runs `sd-server`; tests put a stand-in behind it.
pub trait Launcher: Send {
    /// Start an engine for the plan, with the ControlNet when given. `stop` is polled while it loads.
    fn start(
        &mut self,
        plan: &Plan,
        control_net: Option<&Path>,
        stop: &dyn Fn() -> bool,
    ) -> Result<Box<dyn Engine>, String>;

    /// Run one audio job to its end and return the WAV it made. `stop` is polled while it runs.
    fn audio(&mut self, plan: &Plan, request: &audio::Request, stop: &dyn Fn() -> bool) -> Result<Vec<u8>, String> {
        let _ = (plan, request, stop);
        Err("this host runs no audio engine".into())
    }

    /// Run one native H3 video job (`rupokar-native`) to its end and return the MP4 it made.
    fn native_video(
        &mut self,
        plan: &Plan,
        request: &crate::native_video::VideoRequest,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<u8>, String> {
        let _ = (plan, request, stop);
        Err("this host runs no native video engine".into())
    }
}

pub struct ProcessLauncher {
    pub config: Config,
    pub staging: PathBuf,
    /// Extra engine arguments given to `serve` after `--`.
    pub extra: Vec<String>,
    pub ready_timeout: Duration,
}

/// Kills the server when the engine is dropped, for whatever reason.
struct Server {
    child: Child,
    address: String,
    clock: Instant,
    last: Arc<AtomicU64>,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        println!("engine  stopped {}", self.address);
    }
}

impl Engine for Server {
    fn address(&self) -> String {
        self.address.clone()
    }

    fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn quiet_secs(&self) -> u64 {
        self.clock.elapsed().as_secs().saturating_sub(self.last.load(Ordering::Relaxed))
    }
}

/// Copy the server's output to ours and note when it last said something.
fn forward(
    mut from: impl Read + Send + 'static,
    mut to: impl Write + Send + 'static,
    clock: Instant,
    last: Arc<AtomicU64>,
) {
    std::thread::spawn(move || {
        let mut buffer = [0u8; 4096];
        while let Ok(read) = from.read(&mut buffer) {
            if read == 0 {
                break;
            }
            last.store(clock.elapsed().as_secs(), Ordering::Relaxed);
            let _ = to.write_all(&buffer[..read]);
            let _ = to.flush();
        }
    });
}

/// A loopback port free right now.
fn free_port() -> Result<u16, String> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| format!("no free port: {e}"))?;
    listener.local_addr().map(|a| a.port()).map_err(|e| e.to_string())
}

/// Wait until the server answers, it exits, the time runs out or `stop` says so.
pub fn wait_ready(engine: &mut dyn Engine, timeout: Duration, stop: &dyn Fn() -> bool) -> Result<(), String> {
    let started = Instant::now();
    loop {
        if !engine.alive() {
            return Err("the engine exited while loading; its log is above".into());
        }
        if stop() {
            return Err("stopped while the engine was loading".into());
        }
        // `/v1/models` answers once the server listens and the model is loaded.
        let answer = http::call(&engine.address(), "GET", "/v1/models", None, Duration::from_secs(5));
        if matches!(answer, Ok((200, _))) {
            return Ok(());
        }
        if started.elapsed() > timeout {
            return Err(format!("the engine did not answer within {} s", timeout.as_secs()));
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

impl Launcher for ProcessLauncher {
    fn start(
        &mut self,
        plan: &Plan,
        control_net: Option<&Path>,
        stop: &dyn Fn() -> bool,
    ) -> Result<Box<dyn Engine>, String> {
        let binary = self.config.server(&plan.backend).map_err(|e| format!("{e:#}"))?;
        let launch = run::launch(&binary, plan).map_err(|e| format!("{e:#}"))?;
        run::ensure_ram(plan).map_err(|e| format!("{e:#}"))?;
        let port = free_port()?;
        let staging = Staging { root: self.staging.clone() };
        let mut command = run::base_command(&binary, plan, &launch);
        command.args(self.config.engine_args());
        // The staging folders hold only what jobs asked for, so the server never scans a large folder.
        command
            .args(["--listen-ip", "127.0.0.1", "--listen-port", &port.to_string()])
            .arg("--model-dir")
            .arg(&staging.root)
            .arg("--lora-model-dir")
            .arg(staging.loras())
            .arg("--hires-upscalers-dir")
            .arg(staging.upscalers());
        if let Some(net) = control_net {
            command.arg("--control-net").arg(net);
        }
        command.args(&self.extra).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let child = command.spawn().map_err(|e| format!("could not start {}: {e}", binary.display()))?;
        #[cfg(windows)]
        tie_to_host(&child);
        let clock = Instant::now();
        let last = Arc::new(AtomicU64::new(0));
        let mut server = Server { child, address: format!("127.0.0.1:{port}"), clock, last: last.clone() };
        if let Some(out) = server.child.stdout.take() {
            forward(out, std::io::stdout(), clock, last.clone());
        }
        if let Some(err) = server.child.stderr.take() {
            forward(err, std::io::stderr(), clock, last.clone());
        }
        wait_ready(&mut server, self.ready_timeout, stop)?;
        last.store(clock.elapsed().as_secs(), Ordering::Relaxed);
        println!("engine  ready {} ({} on {})", server.address, plan.id, plan.card.name);
        Ok(Box::new(server))
    }

    fn audio(&mut self, plan: &Plan, request: &audio::Request, stop: &dyn Fn() -> bool) -> Result<Vec<u8>, String> {
        self.run_audio(plan, request, stop)
    }

    fn native_video(
        &mut self,
        plan: &Plan,
        request: &crate::native_video::VideoRequest,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<u8>, String> {
        self.run_native_video(plan, request, stop)
    }
}

impl ProcessLauncher {
    fn run_audio(&mut self, plan: &Plan, request: &audio::Request, stop: &dyn Fn() -> bool) -> Result<Vec<u8>, String> {
        let binary = self.config.server(&plan.backend).map_err(|e| format!("{e:#}"))?;
        let backend = audio::engine_backend(&plan.backend);
        let listing = std::process::Command::new(&binary)
            .args(["--list-devices", "--backend", &backend])
            .stderr(Stdio::null())
            .output()
            .map_err(|e| format!("could not run {} --list-devices: {e}", binary.display()))?;
        let listing = String::from_utf8_lossy(&listing.stdout);
        let device = audio::device_for(&listing, &plan.card.name, plan.card_nth)
            .ok_or_else(|| format!("the {backend} audio engine does not list {}", plan.card.name))?;
        run::ensure_ram(plan).map_err(|e| format!("{e:#}"))?;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let output =
            self.staging.join(format!("audio-{}-{}.wav", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_file(&output);
        println!(
            "engine  {} on {} ({backend} device {device}), {} s of music",
            plan.id, plan.card.name, request.seconds
        );
        let mut command = audio::command(&binary, plan, &device, request, &output);
        command.args(&self.extra).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = command.spawn().map_err(|e| format!("could not start {}: {e}", binary.display()))?;
        #[cfg(windows)]
        tie::tie_to_host(&child);
        let (clock, last) = (Instant::now(), Arc::new(AtomicU64::new(0)));
        if let Some(out) = child.stdout.take() {
            forward(out, std::io::stdout(), clock, last.clone());
        }
        if let Some(err) = child.stderr.take() {
            forward(err, std::io::stderr(), clock, last);
        }
        let status = loop {
            if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
                break status;
            }
            if stop() {
                let _ = child.kill();
                let _ = child.wait();
                let _ = std::fs::remove_file(&output);
                return Err("stopped during the job".into());
            }
            std::thread::sleep(Duration::from_millis(200));
        };
        let bytes = std::fs::read(&output);
        let _ = std::fs::remove_file(&output);
        if !status.success() {
            return Err(format!("the audio engine exited with {status}; its log is above"));
        }
        bytes.map_err(|e| format!("the audio engine wrote no WAV: {e}"))
    }

    fn run_native_video(
        &mut self,
        plan: &Plan,
        request: &crate::native_video::VideoRequest,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<u8>, String> {
        let binary = self
            .config
            .engine(&plan.backend)
            .or_else(|_| self.config.server(&plan.backend))
            .map_err(|e| format!("{e:#}"))?;
        run::ensure_ram(plan).map_err(|e| format!("{e:#}"))?;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let work_dir =
            self.staging.join(format!("native-vid-{}-{}.work", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&work_dir);
        std::fs::create_dir_all(&work_dir).map_err(|e| format!("could not create {}: {e}", work_dir.display()))?;
        let output = work_dir.join("clip.mp4");
        let free_ram_mib = crate::machine::ram_free_mb();
        let (mut command, _work, cap) = crate::native_video::build_command_for_request(
            &binary,
            plan,
            request,
            &output,
            &work_dir,
            free_ram_mib,
            &self.extra,
        )
        .map_err(|e| {
            let _ = std::fs::remove_dir_all(&work_dir);
            format!("{e:#}")
        })?;
        println!(
            "engine  {} on {} (opencl native, cap {} MiB), {}x{} {}f",
            plan.id, plan.card.name, cap, request.width, request.height, request.frames
        );
        command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = command.spawn().map_err(|e| {
            let _ = std::fs::remove_dir_all(&work_dir);
            format!("could not start {}: {e}", binary.display())
        })?;
        #[cfg(windows)]
        tie::tie_to_host(&child);
        let (clock, last) = (Instant::now(), Arc::new(AtomicU64::new(0)));
        if let Some(out) = child.stdout.take() {
            forward(out, std::io::stdout(), clock, last.clone());
        }
        if let Some(err) = child.stderr.take() {
            forward(err, std::io::stderr(), clock, last);
        }
        let status = loop {
            if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
                break status;
            }
            if stop() {
                let _ = child.kill();
                let _ = child.wait();
                let _ = std::fs::remove_dir_all(&work_dir);
                return Err("stopped during the job".into());
            }
            std::thread::sleep(Duration::from_millis(200));
        };
        if !status.success() {
            let _ = std::fs::remove_dir_all(&work_dir);
            return Err(format!("the native video engine exited with {status}; its log is above"));
        }
        if run::is_blank_video(&output) {
            let _ = std::fs::remove_dir_all(&work_dir);
            return Err("the native video engine wrote a missing or blank clip".into());
        }
        let bytes = std::fs::read(&output);
        let _ = std::fs::remove_dir_all(&work_dir);
        bytes.map_err(|e| format!("the native video engine wrote no MP4: {e}"))
    }
}

/// End `child` when the host process ends, however it ends (Windows job object).
#[cfg(windows)]
pub fn tie_to_host(child: &std::process::Child) {
    tie::tie_to_host(child);
}

/// A job object that ends the server when the host process ends, however it ends.
#[cfg(windows)]
mod tie {
    use std::os::windows::io::AsRawHandle;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    pub fn tie_to_host(child: &std::process::Child) {
        // SAFETY: the handles are valid for the calls; the job handle is kept
        // open on purpose until the host exits, which is what closes the job.
        unsafe {
            let Ok(job) = CreateJobObjectW(None, None) else { return };
            let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let size = std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32;
            let pointer = &info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION as *const core::ffi::c_void;
            if SetInformationJobObject(job, JobObjectExtendedLimitInformation, pointer, size).is_ok() {
                let _ = AssignProcessToJobObject(job, HANDLE(child.as_raw_handle() as isize));
            }
        }
    }
}
