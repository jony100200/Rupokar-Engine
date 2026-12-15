//! The job a client sends, version `rupokar.job/1`, and the result it gets back.
//!
//! The envelope says what to run and with which model; `params` is the body of
//! the engine server's native route for the mode, kept as JSON and forwarded
//! with only the fields the host has to resolve (LoRA paths, the upscaler and
//! relative sigmas) rewritten.

use serde::Deserialize;
use serde_json::{json, Value};

/// The contract this host takes. Any `rupokar.job/1.x` is accepted.
pub const CONTRACT: &str = "rupokar.job/1";
pub const MAJOR: u32 = 1;

/// Where jobs are posted, read (`<path>/<id>`) and cancelled (`<path>/<id>/cancel`).
pub const JOBS_PATH: &str = "/rupokar/v1/jobs";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    ImgGen,
    VidGen,
    Upscale,
    /// A picture to a dense 3D model; its body is not an engine route (see `mesh`).
    Mesh,
    AudioGen,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::ImgGen => "img_gen",
            Mode::VidGen => "vid_gen",
            Mode::Upscale => "upscale",
            Mode::Mesh => "mesh",
            Mode::AudioGen => "audio_gen",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    Txt2img,
    Img2img,
    Inpaint,
    Edit,
    Upscale,
    T2v,
    I2v,
    Flf2v,
    Ref2v,
    Music,
}

impl Task {
    pub fn name(self) -> &'static str {
        match self {
            Task::Txt2img => "txt2img",
            Task::Img2img => "img2img",
            Task::Inpaint => "inpaint",
            Task::Edit => "edit",
            Task::Upscale => "upscale",
            Task::T2v => "t2v",
            Task::I2v => "i2v",
            Task::Flf2v => "flf2v",
            Task::Ref2v => "ref2v",
            Task::Music => "music",
        }
    }

    fn mode(self) -> Mode {
        match self {
            Task::Txt2img | Task::Img2img | Task::Inpaint | Task::Edit => Mode::ImgGen,
            Task::T2v | Task::I2v | Task::Flf2v | Task::Ref2v => Mode::VidGen,
            Task::Upscale => Mode::Upscale,
            Task::Music => Mode::AudioGen,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileKind {
    Checkpoint,
    DiffusionModel,
    TextEncoder,
    Vae,
    ControlNet,
    UpscaleModel,
}

/// One file a workflow loader named: its path without extension, `/` separated.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ModelFile {
    pub kind: FileKind,
    pub name: String,
    #[serde(rename = "type", default)]
    pub model_type: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct ModelPick {
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub recipe: Option<String>,
    #[serde(default)]
    pub files: Vec<ModelFile>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Job {
    pub contract: String,
    pub mode: Mode,
    pub task: Task,
    #[serde(default)]
    pub model: ModelPick,
    #[serde(default)]
    pub control_net: Option<String>,
    #[serde(default)]
    pub sigmas_relative: bool,
    pub params: Value,
}

/// A refusal at submission: answered with 400 and these words.
#[derive(Debug, PartialEq)]
pub struct Refusal {
    pub code: &'static str,
    pub message: String,
}

pub fn refuse(code: &'static str, message: impl Into<String>) -> Refusal {
    Refusal { code, message: message.into() }
}

/// `rupokar.job/1` and `rupokar.job/1.4` are major version 1.
fn major(contract: &str) -> Option<u32> {
    contract.strip_prefix("rupokar.job/")?.split('.').next()?.parse().ok()
}

/// A name a client sends for a file: relative, no `..`, no control characters, no pattern characters.
pub fn check_name(what: &str, name: &str) -> Result<(), Refusal> {
    let clean = name.replace('\\', "/");
    let bad = clean.is_empty()
        || clean.starts_with('/')
        || clean.contains(':')
        || clean.contains(['*', '?', '[', '\0'])
        || clean.chars().any(|c| c.is_control())
        || clean.split('/').any(|part| part == ".." || part == "." || part.is_empty());
    if bad {
        return Err(refuse("invalid_model", format!("{what} `{name}` is not a plain relative name")));
    }
    Ok(())
}

/// Read and check a job body. Unknown fields are allowed, so later minor versions still parse.
pub fn parse(body: &[u8]) -> Result<Job, Refusal> {
    let value: Value =
        serde_json::from_slice(body).map_err(|e| refuse("invalid_json", format!("the job is not JSON: {e}")))?;
    let contract = value.get("contract").and_then(Value::as_str).unwrap_or("");
    if major(contract) != Some(MAJOR) {
        return Err(refuse(
            "unsupported_contract",
            format!("contract `{contract}` is not taken here; send {CONTRACT}"),
        ));
    }
    let job: Job = serde_json::from_value(value)
        .map_err(|e| refuse("invalid_job", format!("the job does not fit {CONTRACT}: {e}")))?;
    if job.task.mode() != job.mode {
        return Err(refuse("invalid_job", format!("task `{}` is not a `{}` task", job.task.name(), job.mode.name())));
    }
    if job.model.role.is_some() && job.model.recipe.is_some() {
        return Err(refuse("invalid_model", "name a role or a recipe, not both"));
    }
    if let Some(recipe) = &job.model.recipe {
        if recipe.is_empty() || recipe.contains(['/', '\\', ':', '\0']) || recipe.contains("..") {
            return Err(refuse("invalid_model", format!("recipe `{recipe}` is not a valid recipe name")));
        }
    }
    if let Some(role) = &job.model.role {
        if role.is_empty() || role.contains(['/', '\\', ':', '\0']) || role.contains("..") {
            return Err(refuse("invalid_model", format!("role `{role}` is not a valid role name")));
        }
    }
    if !job.params.is_object() {
        return Err(refuse("invalid_params", "`params` must be an object"));
    }
    if let Some(seed) = job.params.get("seed").filter(|v| !v.is_null()) {
        if seed.as_i64().is_none() {
            return Err(refuse("invalid_params", "`params.seed` must be an integer"));
        }
    }
    for file in &job.model.files {
        check_name("model file", &file.name)?;
    }
    if let Some(net) = &job.control_net {
        check_name("ControlNet", net)?;
    }
    if job.sigmas_relative {
        let sigmas = job.params.pointer("/sample_params/custom_sigmas").and_then(Value::as_array);
        if !sigmas.is_some_and(|list| !list.is_empty() && list.iter().all(Value::is_number)) {
            return Err(refuse(
                "invalid_params",
                "`sigmas_relative` needs numbers in `params.sample_params.custom_sigmas`",
            ));
        }
    }
    Ok(job)
}

/// Multiply relative sigmas by the model's largest sigma.
pub fn scale_sigmas(params: &mut Value, sigma_max: f64) {
    if let Some(list) = params.pointer_mut("/sample_params/custom_sigmas").and_then(Value::as_array_mut) {
        for sigma in list.iter_mut() {
            if let Some(number) = sigma.as_f64() {
                *sigma = json!(number * sigma_max);
            }
        }
    }
}

fn image_mime(format: Option<&str>) -> &'static str {
    match format.unwrap_or("png") {
        "jpeg" | "jpg" => "image/jpeg",
        "webp" => "image/webp",
        _ => "image/png",
    }
}

/// The `result` of a finished job from the engine's native result (or the upscale answer).
pub fn result_from_native(mode: Mode, native: &Value, recipe: &str) -> Result<Value, String> {
    let outputs: Vec<Value> = match mode {
        Mode::AudioGen => return Err("audio results are made by the host, not read from an engine".into()),
        Mode::VidGen => {
            let bytes = native.get("b64_json").and_then(Value::as_str).ok_or("the engine returned no video")?;
            vec![json!({
                "kind": "video",
                "b64_json": bytes,
                "mime_type": native.get("mime_type").and_then(Value::as_str).unwrap_or("video/webm"),
                "frame_count": native.get("frame_count"),
                "fps": native.get("fps"),
            })]
        }
        Mode::Mesh => return Err("a mesh job has its own result".into()),
        Mode::ImgGen | Mode::Upscale => {
            let mime = image_mime(native.get("output_format").and_then(Value::as_str));
            let images = native.get("images").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
            images
                .iter()
                .filter_map(|image| image.get("b64_json").and_then(Value::as_str))
                .map(|bytes| json!({"kind": "image", "b64_json": bytes, "mime_type": mime}))
                .collect()
        }
    };
    if outputs.is_empty() {
        return Err("the engine finished without any output".into());
    }
    Ok(json!({ "outputs": outputs, "recipe": recipe }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(text: Value) -> Result<Job, Refusal> {
        parse(text.to_string().as_bytes())
    }

    fn base() -> Value {
        json!({"contract": "rupokar.job/1", "mode": "img_gen", "task": "txt2img",
               "model": {"role": "draft", "files": [{"kind": "diffusion_model", "name": "z/zimage", "type": null}]},
               "params": {"prompt": "x", "width": 64, "height": 64}})
    }

    #[test]
    fn a_plain_job_parses() {
        let parsed = job(base()).unwrap();
        assert_eq!((parsed.mode, parsed.task), (Mode::ImgGen, Task::Txt2img));
        assert_eq!(parsed.model.files[0].kind, FileKind::DiffusionModel);
        assert_eq!(parsed.params["width"], 64);
    }

    #[test]
    fn minor_versions_are_taken_and_other_majors_refused() {
        let mut minor = base();
        minor["contract"] = json!("rupokar.job/1.3");
        minor["new_field"] = json!(true);
        assert!(job(minor).is_ok());
        for contract in [json!("rupokar.job/2"), json!("other/1"), json!(null)] {
            let mut other = base();
            other["contract"] = contract;
            assert_eq!(job(other).unwrap_err().code, "unsupported_contract");
        }
    }

    #[test]
    fn bad_jobs_are_refused_with_a_reason() {
        assert_eq!(parse(b"{not json").unwrap_err().code, "invalid_json");
        let mut wrong_task = base();
        wrong_task["task"] = json!("t2v");
        assert!(job(wrong_task).unwrap_err().message.contains("not a `img_gen` task"));
        let mut both = base();
        both["model"]["recipe"] = json!("r");
        assert_eq!(job(both).unwrap_err().code, "invalid_model");
        let mut unknown = base();
        unknown["task"] = json!("paint");
        assert_eq!(job(unknown).unwrap_err().code, "invalid_job");
        let mut escape = base();
        escape["model"]["files"][0]["name"] = json!("../secret");
        assert_eq!(job(escape).unwrap_err().code, "invalid_model");
        let mut params = base();
        params["params"] = json!([1]);
        assert_eq!(job(params).unwrap_err().code, "invalid_params");
        let mut sigmas = base();
        sigmas["sigmas_relative"] = json!(true);
        assert_eq!(job(sigmas).unwrap_err().code, "invalid_params");
    }

    #[test]
    fn music_is_an_audio_task() {
        let mut music = base();
        music["mode"] = json!("audio_gen");
        music["task"] = json!("music");
        let parsed = job(music.clone()).unwrap();
        assert_eq!((parsed.mode.name(), parsed.task.name()), ("audio_gen", "music"));
        music["task"] = json!("txt2img");
        assert_eq!(job(music).unwrap_err().code, "invalid_job");
    }

    #[test]
    fn names_must_be_plain_and_relative() {
        assert!(check_name("x", "sub/folder/file-stem").is_ok());
        for bad in ["", "/abs", "C:/x", "a/../b", "a//b", "a*", "a/"] {
            assert!(check_name("x", bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn relative_sigmas_are_scaled() {
        let mut params = json!({"sample_params": {"custom_sigmas": [1.0, 0.5, 0.0]}});
        scale_sigmas(&mut params, 14.6);
        assert_eq!(params["sample_params"]["custom_sigmas"], json!([14.6, 7.3, 0.0]));
    }

    #[test]
    fn native_results_become_outputs() {
        let images = json!({"output_format": "png", "images": [{"index": 0, "b64_json": "AA"}, {"b64_json": "BB"}]});
        let result = result_from_native(Mode::ImgGen, &images, "r").unwrap();
        assert_eq!(result["outputs"][1], json!({"kind": "image", "b64_json": "BB", "mime_type": "image/png"}));
        assert_eq!(result["recipe"], "r");
        let video = json!({"b64_json": "VV", "mime_type": "video/webm", "fps": 16, "frame_count": 33});
        let result = result_from_native(Mode::VidGen, &video, "r").unwrap();
        assert_eq!(result["outputs"][0]["kind"], "video");
        assert_eq!(result["outputs"][0]["frame_count"], 33);
        assert!(result_from_native(Mode::ImgGen, &json!({"images": []}), "r").is_err());
        assert!(result_from_native(Mode::VidGen, &json!({}), "r").is_err());
    }
}
