use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Instant;

use axum::http::StatusCode;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::{mpsc, watch, Mutex, Notify};
use uuid::Uuid;

use crate::catalog::{
    is_flux3_checkpoint, is_safe_checkpoint_name, is_safe_safetensors_name,
    resolve_default_image_checkpoint, safetensors_stem,
};
use crate::hardware::{detect_hardware, recommended_flags};
use crate::prompt_opt::{merge_negative, DEFAULT_IMAGE_NEGATIVE};
use crate::styles::apply_style;

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub sd_cli: PathBuf,
    pub audio_cli: Option<PathBuf>,
    pub models_dir: PathBuf,
    pub output_dir: PathBuf,
    pub ffmpeg_bin: String,
    pub gpu_broker: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobMode {
    Image,
    Video,
    Audio,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LoraSelection {
    pub name: String,
    pub weight: f32,
}

pub const VIDEO_ENGINE_WAN21: &str = "wan21";
pub const VIDEO_ENGINE_WAN22_5B: &str = "wan22_5b";
pub const VIDEO_ENGINE_TALKINGHEAD: &str = "talkinghead";
pub const VIDEO_ENGINE_DITTO: &str = "ditto";
pub const AUDIO_ENGINE_SA3_MUSIC: &str = "sa3_music";
pub const AUDIO_ENGINE_SA3_SFX: &str = "sa3_sfx";
pub const AUDIO_ENGINE_ACESTEP: &str = "acestep";
pub const AUDIO_ENGINE_QWEN3_TTS: &str = "qwen3_tts";
pub const AUDIO_ENGINE_KOKORO_TTS: &str = "kokoro_tts";

pub fn is_talkinghead_video_engine(engine: &str) -> bool {
    matches!(engine, VIDEO_ENGINE_TALKINGHEAD | VIDEO_ENGINE_DITTO)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialogueTurn {
    pub speaker: String,
    pub instruct: Option<String>,
    pub text: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct JobRequest {
    pub mode: JobMode,
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: String,
    #[serde(default = "default_style_id")]
    pub style_id: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub steps: Option<u32>,
    pub cfg_scale: Option<f32>,
    pub seed: Option<i64>,
    pub video_frames: Option<u32>,
    pub fps: Option<u32>,
    pub duration_secs: Option<u32>,
    pub init_job_id: Option<Uuid>,
    #[serde(default)]
    pub checkpoint: Option<String>,
    #[serde(default)]
    pub loras: Vec<LoraSelection>,
    #[serde(default)]
    pub init_upload_id: Option<Uuid>,
    #[serde(default)]
    pub strength: Option<f32>,
    #[serde(default)]
    pub video_engine: Option<String>,
    #[serde(default)]
    pub audio_engine: Option<String>,
    #[serde(default)]
    pub lyrics: Option<String>,
    #[serde(default)]
    pub tts_voice: Option<String>,
    #[serde(default)]
    pub tts_language: Option<String>,
    #[serde(default)]
    pub tts_pause_ms: Option<u32>,
    #[serde(default)]
    pub audio_job_id: Option<Uuid>,
    #[serde(default)]
    pub audio_upload_id: Option<Uuid>,
}

fn default_style_id() -> String {
    "none".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecord {
    pub id: Uuid,
    pub mode: JobMode,
    pub status: JobStatus,
    pub prompt: String,
    pub negative_prompt: String,
    pub styled_prompt: String,
    pub styled_negative: String,
    pub style_id: String,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg_scale: f32,
    pub seed: i64,
    pub video_frames: Option<u32>,
    pub fps: Option<u32>,
    #[serde(default)]
    pub duration_secs: Option<u32>,
    #[serde(default)]
    pub num_segments: Option<u32>,
    #[serde(default)]
    pub init_job_id: Option<Uuid>,
    #[serde(default)]
    pub checkpoint: Option<String>,
    #[serde(default)]
    pub loras: Vec<LoraSelection>,
    #[serde(default)]
    pub init_upload_id: Option<Uuid>,
    #[serde(default)]
    pub strength: Option<f32>,
    #[serde(default)]
    pub video_engine: Option<String>,
    #[serde(default)]
    pub audio_engine: Option<String>,
    #[serde(default)]
    pub lyrics: Option<String>,
    #[serde(default)]
    pub tts_voice: Option<String>,
    #[serde(default)]
    pub tts_language: Option<String>,
    #[serde(default)]
    pub tts_pause_ms: Option<u32>,
    #[serde(default)]
    pub audio_job_id: Option<Uuid>,
    #[serde(default)]
    pub audio_upload_id: Option<Uuid>,
    pub model_used: String,
    pub applied_flags: Vec<String>,
    pub progress_pct: u8,
    pub phase: String,
    pub last_log: String,
    pub error: Option<String>,
    pub output_file: Option<String>,
    pub thumb_file: Option<String>,
    pub created_at: DateTime<Utc>,
    pub started_at: Option<DateTime<Utc>>,
    pub finished_at: Option<DateTime<Utc>>,
    pub elapsed_secs: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ProgressStage {
    Loading,
    Conditioning,
    Sampling,
    VaeDecode,
}

pub struct ValidatedParams {
    pub mode: JobMode,
    pub prompt: String,
    pub negative_prompt: String,
    pub styled_prompt: String,
    pub styled_negative: String,
    pub style_id: String,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg_scale: f32,
    pub seed: i64,
    pub video_frames: Option<u32>,
    pub fps: Option<u32>,
    pub duration_secs: Option<u32>,
    pub num_segments: Option<u32>,
    pub init_job_id: Option<Uuid>,
    pub checkpoint: Option<String>,
    pub loras: Vec<LoraSelection>,
    pub init_upload_id: Option<Uuid>,
    pub strength: Option<f32>,
    pub video_engine: Option<String>,
    pub audio_engine: Option<String>,
    pub lyrics: Option<String>,
    pub tts_voice: Option<String>,
    pub tts_language: Option<String>,
    pub tts_pause_ms: Option<u32>,
    pub audio_job_id: Option<Uuid>,
    pub audio_upload_id: Option<Uuid>,
}

/// Computes `(num_segments, frames_per_segment, total_frames)` for video jobs.
pub fn compute_video_plan(
    duration_secs: Option<u32>,
    requested_frames: Option<u32>,
) -> Result<(u32, u32, u32), String> {
    let validate_frames = |f: u32| -> Result<u32, String> {
        if !(5..=33).contains(&f) || !(f - 1).is_multiple_of(4) {
            return Err(
                "I frame video Wan 2.1 devono seguire 4n+1 tra 5 e 33 (es. 17, 25, 33).".into(),
            );
        }
        Ok(f)
    };

    match duration_secs {
        Some(d) => {
            if !(2..=20).contains(&d) {
                return Err("La durata video deve essere tra 2 e 20 secondi.".into());
            }
            if d <= 2 {
                let f = validate_frames(requested_frames.unwrap_or(33))?;
                Ok((1, f, f))
            } else {
                let segments = ((d as f32) / 2.0).ceil().clamp(1.0, 10.0) as u32;
                let seg_frames = 33;
                let total_frames = seg_frames + (segments - 1) * (seg_frames - 1);
                Ok((segments, seg_frames, total_frames))
            }
        }
        None => {
            if let Some(f) = requested_frames {
                let f = validate_frames(f)?;
                Ok((1, f, f))
            } else {
                let segments = 3;
                let seg_frames = 33;
                let total_frames = seg_frames + (segments - 1) * (seg_frames - 1);
                Ok((segments, seg_frames, total_frames))
            }
        }
    }
}

/// Validates and normalizes incoming job creation parameters.
pub fn validate_request(req: JobRequest) -> Result<ValidatedParams, String> {
    let raw_video_engine = req.video_engine.as_deref().map(str::trim);
    let is_talkinghead =
        req.mode == JobMode::Video && raw_video_engine.is_some_and(is_talkinghead_video_engine);

    let mut prompt = req.prompt.trim().to_string();
    if prompt.is_empty() {
        if is_talkinghead {
            prompt = if raw_video_engine == Some(VIDEO_ENGINE_DITTO) {
                "Talking Head (DITTO)".to_string()
            } else {
                "Talking Head (Ampixa)".to_string()
            };
        } else {
            return Err("Il prompt non può essere vuoto.".to_string());
        }
    }
    if prompt.chars().count() > 2000 {
        return Err("Il prompt supera il limite di 2000 caratteri.".to_string());
    }

    let negative_prompt = req.negative_prompt.trim().to_string();
    if negative_prompt.chars().count() > 2000 {
        return Err("Il negative prompt supera il limite di 2000 caratteri.".to_string());
    }

    let style_id = if req.style_id.trim().is_empty() {
        "none".to_string()
    } else {
        req.style_id.trim().to_string()
    };
    let (styled_prompt, mut styled_negative) = apply_style(&style_id, &prompt, &negative_prompt)?;

    if req.init_job_id.is_some() && req.init_upload_id.is_some() {
        return Err("Scegli una sola immagine iniziale (generata oppure caricata).".into());
    }
    if req.audio_job_id.is_some() && req.audio_upload_id.is_some() {
        return Err("Scegli una sola sorgente audio (generata oppure caricata).".into());
    }

    let checkpoint = match req.checkpoint {
        Some(raw) => {
            let trimmed = raw.trim().to_string();
            if trimmed.is_empty() {
                None
            } else if !is_safe_checkpoint_name(&trimmed) {
                return Err(
                    "Nome file checkpoint non valido (atteso .safetensors o .gguf sicuro).".into(),
                );
            } else {
                Some(trimmed)
            }
        }
        None => None,
    };

    if req.loras.len() > 4 {
        return Err("Puoi selezionare al massimo 4 LoRA per generazione.".into());
    }
    let mut loras = Vec::with_capacity(req.loras.len());
    for l in req.loras {
        let trimmed = l.name.trim();
        let fname = if trimmed.ends_with(".safetensors") {
            trimmed.to_string()
        } else {
            format!("{trimmed}.safetensors")
        };
        if !is_safe_safetensors_name(&fname) {
            return Err(format!("Nome LoRA non valido: {}", l.name));
        }
        if !l.weight.is_finite() || !(-2.0..=2.0).contains(&l.weight) {
            return Err("Il peso di ogni LoRA deve essere tra -2.0 e 2.0.".into());
        }
        loras.push(LoraSelection {
            name: fname,
            weight: l.weight,
        });
    }

    let strength = match req.strength {
        Some(s) => {
            if !s.is_finite() || !(0.15..=0.95).contains(&s) {
                return Err("La forza Img2Img (strength) deve essere tra 0.15 e 0.95.".into());
            }
            Some(s)
        }
        None => None,
    };

    let seed = match req.seed {
        Some(s) if s >= 0 => s,
        _ => (Uuid::new_v4().as_u128() % (i32::MAX as u128 - 1) + 1) as i64,
    };

    match req.mode {
        JobMode::Image => {
            let is_flux3 = checkpoint.as_deref().is_some_and(is_flux3_checkpoint);
            let width = req.width.unwrap_or(832);
            let height = req.height.unwrap_or(1216);
            let steps = req.steps.unwrap_or(if is_flux3 { 16 } else { 6 });
            let cfg_scale = req.cfg_scale.unwrap_or(if is_flux3 { 1.0 } else { 2.0 });

            if !(512..=1280).contains(&width) || !width.is_multiple_of(64) {
                return Err("Larghezza immagine deve essere multipla di 64 tra 512 e 1280.".into());
            }
            if !(512..=1280).contains(&height) || !height.is_multiple_of(64) {
                return Err("Altezza immagine deve essere multipla di 64 tra 512 e 1280.".into());
            }
            if !(1..=30).contains(&steps) {
                return Err("Steps immagine deve essere tra 1 e 30.".into());
            }
            if !(1.0..=15.0).contains(&cfg_scale) {
                return Err("CFG scale deve essere tra 1.0 e 15.0.".into());
            }
            if !is_flux3 && cfg_scale > 1.1 {
                styled_negative = merge_negative(&styled_negative, DEFAULT_IMAGE_NEGATIVE);
            }

            Ok(ValidatedParams {
                mode: JobMode::Image,
                prompt,
                negative_prompt,
                styled_prompt,
                styled_negative,
                style_id,
                width,
                height,
                steps,
                cfg_scale,
                seed,
                video_frames: None,
                fps: None,
                duration_secs: None,
                num_segments: None,
                init_job_id: req.init_job_id,
                checkpoint,
                loras,
                init_upload_id: req.init_upload_id,
                strength,
                video_engine: None,
                audio_engine: None,
                lyrics: None,
                tts_voice: None,
                tts_language: None,
                tts_pause_ms: None,
                audio_job_id: None,
                audio_upload_id: None,
            })
        }
        JobMode::Video => {
            let video_engine = match req.video_engine.as_deref().map(str::trim) {
                None | Some("") | Some(VIDEO_ENGINE_WAN21) => VIDEO_ENGINE_WAN21.to_string(),
                Some(VIDEO_ENGINE_WAN22_5B) => VIDEO_ENGINE_WAN22_5B.to_string(),
                Some(VIDEO_ENGINE_TALKINGHEAD) => VIDEO_ENGINE_TALKINGHEAD.to_string(),
                Some(VIDEO_ENGINE_DITTO) => VIDEO_ENGINE_DITTO.to_string(),
                Some(other) => {
                    return Err(format!(
                        "Motore video non supportato: '{other}'. Valori ammessi: {VIDEO_ENGINE_WAN21}, {VIDEO_ENGINE_WAN22_5B}, {VIDEO_ENGINE_TALKINGHEAD}, {VIDEO_ENGINE_DITTO}."
                    ));
                }
            };

            if is_talkinghead_video_engine(&video_engine) {
                if req.init_job_id.is_none() && req.init_upload_id.is_none() {
                    return Err(
                        "Seleziona una foto dalla galleria o carica un ritratto per Talking Head / DITTO."
                            .into(),
                    );
                }
                if req.audio_job_id.is_none() && req.audio_upload_id.is_none() {
                    return Err(
                        "Seleziona un audio generato o carica un file audio (.wav/.mp3) per Talking Head / DITTO."
                            .into(),
                    );
                }

                return Ok(ValidatedParams {
                    mode: JobMode::Video,
                    prompt,
                    negative_prompt: String::new(),
                    styled_prompt,
                    styled_negative: String::new(),
                    style_id: "none".to_string(),
                    width: 0,
                    height: 0,
                    steps: 0,
                    cfg_scale: 0.0,
                    seed,
                    video_frames: None,
                    fps: Some(25),
                    duration_secs: None,
                    num_segments: None,
                    init_job_id: req.init_job_id,
                    checkpoint: None,
                    loras: Vec::new(),
                    init_upload_id: req.init_upload_id,
                    strength: None,
                    video_engine: Some(video_engine),
                    audio_engine: None,
                    lyrics: None,
                    tts_voice: None,
                    tts_language: None,
                    tts_pause_ms: None,
                    audio_job_id: req.audio_job_id,
                    audio_upload_id: req.audio_upload_id,
                });
            }

            let is_wan22 = video_engine == VIDEO_ENGINE_WAN22_5B;

            let width = req.width.unwrap_or(if is_wan22 { 832 } else { 512 });
            let height = req.height.unwrap_or(if is_wan22 { 480 } else { 320 });
            let steps = req.steps.unwrap_or(if is_wan22 { 20 } else { 15 });
            let cfg_scale = req.cfg_scale.unwrap_or(6.0);
            let fps = req.fps.unwrap_or(16);

            if !(320..=832).contains(&width) || !width.is_multiple_of(32) {
                return Err("Larghezza video deve essere multipla di 32 tra 320 e 832.".into());
            }
            if !(320..=832).contains(&height) || !height.is_multiple_of(32) {
                return Err("Altezza video deve essere multipla di 32 tra 320 e 832.".into());
            }
            if is_wan22 && width.min(height) < 480 {
                return Err(
                    "Wan 2.2 TI2V 5B (VAE 16x16) richiede almeno 480px sul lato corto (es. 480x832 o 832x480)."
                        .into(),
                );
            }
            if !(5..=30).contains(&steps) {
                return Err("Steps video deve essere tra 5 e 30.".into());
            }
            if !(8..=24).contains(&fps) {
                return Err("FPS video deve essere tra 8 e 24.".into());
            }
            if !(1.0..=15.0).contains(&cfg_scale) {
                return Err("CFG scale deve essere tra 1.0 e 15.0.".into());
            }

            let (num_segments, seg_frames, total_frames) =
                compute_video_plan(req.duration_secs, req.video_frames)?;
            let effective_duration = req
                .duration_secs
                .unwrap_or_else(|| ((total_frames as f32) / (fps as f32)).round().max(1.0) as u32);

            Ok(ValidatedParams {
                mode: JobMode::Video,
                prompt,
                negative_prompt,
                styled_prompt,
                styled_negative,
                style_id,
                width,
                height,
                steps,
                cfg_scale,
                seed,
                video_frames: Some(seg_frames),
                fps: Some(fps),
                duration_secs: Some(effective_duration),
                num_segments: Some(num_segments),
                init_job_id: req.init_job_id,
                checkpoint: None,
                loras: Vec::new(),
                init_upload_id: req.init_upload_id,
                strength: None,
                video_engine: Some(video_engine),
                audio_engine: None,
                lyrics: None,
                tts_voice: None,
                tts_language: None,
                tts_pause_ms: None,
                audio_job_id: None,
                audio_upload_id: None,
            })
        }
        JobMode::Audio => {
            let audio_engine = match req.audio_engine.as_deref().map(str::trim) {
                None | Some("") | Some(AUDIO_ENGINE_SA3_MUSIC) => AUDIO_ENGINE_SA3_MUSIC.to_string(),
                Some(AUDIO_ENGINE_SA3_SFX) => AUDIO_ENGINE_SA3_SFX.to_string(),
                Some(AUDIO_ENGINE_ACESTEP) => AUDIO_ENGINE_ACESTEP.to_string(),
                Some(AUDIO_ENGINE_QWEN3_TTS) => AUDIO_ENGINE_QWEN3_TTS.to_string(),
                Some(AUDIO_ENGINE_KOKORO_TTS) => AUDIO_ENGINE_KOKORO_TTS.to_string(),
                Some(other) => {
                    return Err(format!(
                        "Motore audio non supportato: '{other}'. Valori ammessi: {AUDIO_ENGINE_SA3_MUSIC}, {AUDIO_ENGINE_SA3_SFX}, {AUDIO_ENGINE_ACESTEP}, {AUDIO_ENGINE_QWEN3_TTS}, {AUDIO_ENGINE_KOKORO_TTS}."
                    ));
                }
            };
            let is_tts = matches!(
                audio_engine.as_str(),
                AUDIO_ENGINE_QWEN3_TTS | AUDIO_ENGINE_KOKORO_TTS
            );
            let (duration_secs, lyrics, tts_voice, tts_language, tts_pause_ms) = if is_tts {
                let lang = normalize_tts_language(req.tts_language.as_deref());
                let voice = req
                    .tts_voice
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|v| normalize_voice_for_engine(&audio_engine, v))
                    .unwrap_or_else(|| default_voice_for_engine(&audio_engine, &lang).to_string());
                let pause_ms = req.tts_pause_ms.unwrap_or(300).min(2000);
                parse_dialogue_turns(&prompt, &audio_engine, &lang, Some(&voice))?;
                (None, None, Some(voice), Some(lang), Some(pause_ms))
            } else {
                let default_dur = if audio_engine == AUDIO_ENGINE_ACESTEP {
                    20
                } else {
                    15
                };
                let duration_secs = req.duration_secs.unwrap_or(default_dur);
                if !(3..=120).contains(&duration_secs) {
                    return Err("La durata audio deve essere tra 3 e 120 secondi.".into());
                }
                let lyrics = req
                    .lyrics
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                if let Some(ref l) = lyrics {
                    if l.chars().count() > 4000 {
                        return Err("Il testo (lyrics) supera il limite di 4000 caratteri.".into());
                    }
                }
                (Some(duration_secs), lyrics, None, None, None)
            };

            Ok(ValidatedParams {
                mode: JobMode::Audio,
                prompt: prompt.clone(),
                negative_prompt: String::new(),
                styled_prompt: prompt,
                styled_negative: String::new(),
                style_id: "none".to_string(),
                width: 0,
                height: 0,
                steps: 0,
                cfg_scale: 0.0,
                seed,
                video_frames: None,
                fps: None,
                duration_secs,
                num_segments: None,
                init_job_id: None,
                checkpoint: None,
                loras: Vec::new(),
                init_upload_id: None,
                strength: None,
                video_engine: None,
                audio_engine: Some(audio_engine),
                lyrics,
                tts_voice,
                tts_language,
                tts_pause_ms,
                audio_job_id: None,
                audio_upload_id: None,
            })
        }
    }
}

/// Wraps `sd-cli` with `gpu run` when `gpu_broker` exists on disk; otherwise invokes `sd-cli` directly.
pub fn build_broker_command(
    gpu_broker: Option<&Path>,
    sd_cli: &Path,
    sd_args: &[String],
    need_mib: u64,
) -> (PathBuf, Vec<String>) {
    if let Some(broker) = gpu_broker.filter(|p| p.is_file()) {
        let mut args = vec![
            "run".to_string(),
            "--name".to_string(),
            "fooocus-studio".to_string(),
            "--need".to_string(),
            need_mib.to_string(),
            "--ttl".to_string(),
            "1800".to_string(),
            "--".to_string(),
            sd_cli.to_string_lossy().into_owned(),
        ];
        args.extend(sd_args.iter().cloned());
        (broker.to_path_buf(), args)
    } else {
        (sd_cli.to_path_buf(), sd_args.to_vec())
    }
}

struct QueueState {
    jobs: HashMap<Uuid, JobRecord>,
    order: Vec<Uuid>,
    pending: VecDeque<Uuid>,
    cancels: HashMap<Uuid, watch::Sender<bool>>,
}

pub struct JobQueue {
    cfg: AppConfig,
    state: Mutex<QueueState>,
    notify: Notify,
}

impl JobQueue {
    /// Creates a new queue, loads persisted history from `<output_dir>/history.json`,
    /// and starts the sequential background worker.
    pub async fn new(cfg: AppConfig) -> Result<Arc<Self>, String> {
        tokio::fs::create_dir_all(&cfg.output_dir)
            .await
            .map_err(|e| format!("Impossibile creare output_dir {:?}: {e}", cfg.output_dir))?;

        let history_path = cfg.output_dir.join("history.json");
        let mut loaded: Vec<JobRecord> = match tokio::fs::read_to_string(&history_path).await {
            Ok(raw) => serde_json::from_str(&raw).unwrap_or_default(),
            Err(_) => Vec::new(),
        };

        let mut jobs = HashMap::new();
        let mut order = Vec::new();
        for mut job in loaded.drain(..) {
            if matches!(job.status, JobStatus::Queued | JobStatus::Running) {
                job.status = JobStatus::Failed;
                job.phase = "Interrotto".to_string();
                job.error = Some("Interrotto dal riavvio del server.".to_string());
                job.finished_at = Some(Utc::now());
            }
            order.push(job.id);
            jobs.insert(job.id, job);
        }

        let queue = Arc::new(Self {
            cfg,
            state: Mutex::new(QueueState {
                jobs,
                order,
                pending: VecDeque::new(),
                cancels: HashMap::new(),
            }),
            notify: Notify::new(),
        });

        queue.persist_history().await;

        let worker_ref = Arc::clone(&queue);
        tokio::spawn(async move {
            worker_ref.worker_loop().await;
        });

        Ok(queue)
    }

    async fn prepare_record(&self, req: JobRequest) -> Result<JobRecord, String> {
        let p = validate_request(req)?;
        if let Some(init_id) = p.init_job_id {
            let st = self.state.lock().await;
            let Some(ref_job) = st.jobs.get(&init_id) else {
                return Err("Immagine di riferimento (init_job_id) non trovata.".to_string());
            };
            if ref_job.status != JobStatus::Completed {
                return Err("L'immagine di riferimento non è ancora completata.".to_string());
            }
        }
        if let Some(upload_id) = p.init_upload_id {
            if self.resolve_upload_path(upload_id).is_none() {
                return Err("Immagine caricata (init_upload_id) non trovata su disco.".to_string());
            }
        }
        if let Some(audio_id) = p.audio_job_id {
            let st = self.state.lock().await;
            let Some(ref_audio) = st.jobs.get(&audio_id) else {
                return Err("Audio di riferimento (audio_job_id) non trovato.".to_string());
            };
            if ref_audio.mode != JobMode::Audio || ref_audio.status != JobStatus::Completed {
                return Err("Il job audio selezionato non è completato.".to_string());
            }
        }
        if let Some(audio_upload_id) = p.audio_upload_id {
            if self.resolve_audio_upload_path(audio_upload_id).is_none() {
                return Err("File audio caricato (audio_upload_id) non trovato su disco.".to_string());
            }
        }

        Ok(JobRecord {
            id: Uuid::new_v4(),
            mode: p.mode,
            status: JobStatus::Queued,
            prompt: p.prompt,
            negative_prompt: p.negative_prompt,
            styled_prompt: p.styled_prompt,
            styled_negative: p.styled_negative,
            style_id: p.style_id,
            width: p.width,
            height: p.height,
            steps: p.steps,
            cfg_scale: p.cfg_scale,
            seed: p.seed,
            video_frames: p.video_frames,
            fps: p.fps,
            duration_secs: p.duration_secs,
            num_segments: p.num_segments,
            init_job_id: p.init_job_id,
            checkpoint: p.checkpoint,
            loras: p.loras,
            init_upload_id: p.init_upload_id,
            strength: p.strength,
            video_engine: p.video_engine,
            audio_engine: p.audio_engine,
            lyrics: p.lyrics,
            tts_voice: p.tts_voice,
            tts_language: p.tts_language,
            tts_pause_ms: p.tts_pause_ms,
            audio_job_id: p.audio_job_id,
            audio_upload_id: p.audio_upload_id,
            model_used: "pending".to_string(),
            applied_flags: Vec::new(),
            progress_pct: 0,
            phase: "In coda".to_string(),
            last_log: String::new(),
            error: None,
            output_file: None,
            thumb_file: None,
            created_at: Utc::now(),
            started_at: None,
            finished_at: None,
            elapsed_secs: None,
        })
    }

    pub async fn enqueue(&self, req: JobRequest) -> Result<JobRecord, String> {
        let record = self.prepare_record(req).await?;
        let id = record.id;
        {
            let mut st = self.state.lock().await;
            st.order.push(id);
            st.pending.push_back(id);
            st.jobs.insert(id, record.clone());
        }
        self.persist_history().await;
        self.notify.notify_one();
        Ok(record)
    }

    pub async fn enqueue_batch(
        &self,
        req: JobRequest,
        count: u32,
    ) -> Result<Vec<JobRecord>, String> {
        if !(1..=4).contains(&count) {
            return Err("Il batch deve generare da 1 a 4 varianti.".to_string());
        }
        let mut records = Vec::with_capacity(count as usize);
        for idx in 0..count {
            let mut v_req = req.clone();
            v_req.seed = match req.seed {
                Some(s) if s >= 0 => Some(s + i64::from(idx)),
                _ => None,
            };
            records.push(self.prepare_record(v_req).await?);
        }
        {
            let mut st = self.state.lock().await;
            for rec in &records {
                st.order.push(rec.id);
                st.pending.push_back(rec.id);
                st.jobs.insert(rec.id, rec.clone());
            }
        }
        self.persist_history().await;
        self.notify.notify_one();
        Ok(records)
    }

    pub async fn list_jobs(&self) -> Vec<JobRecord> {
        let st = self.state.lock().await;
        st.order
            .iter()
            .rev()
            .filter_map(|id| st.jobs.get(id).cloned())
            .collect()
    }

    pub async fn get_job(&self, id: Uuid) -> Option<JobRecord> {
        let st = self.state.lock().await;
        st.jobs.get(&id).cloned()
    }

    pub async fn cancel_job(&self, id: Uuid) -> Result<JobRecord, String> {
        let updated = {
            let mut st = self.state.lock().await;
            let Some(job) = st.jobs.get(&id).cloned() else {
                return Err("Job non trovato.".to_string());
            };
            match job.status {
                JobStatus::Queued => {
                    st.pending.retain(|qid| qid != &id);
                    let entry = st.jobs.get_mut(&id).unwrap();
                    entry.status = JobStatus::Cancelled;
                    entry.phase = "Annullato".to_string();
                    entry.finished_at = Some(Utc::now());
                    entry.clone()
                }
                JobStatus::Running => {
                    if let Some(tx) = st.cancels.get(&id) {
                        let _ = tx.send(true);
                    }
                    let entry = st.jobs.get_mut(&id).unwrap();
                    entry.phase = "Annullamento in corso...".to_string();
                    entry.clone()
                }
                _ => return Err("Il job è già terminato.".to_string()),
            }
        };
        self.persist_history().await;
        Ok(updated)
    }

    pub async fn delete_job(&self, id: Uuid) -> Result<(), (StatusCode, String)> {
        let files_to_delete: Vec<PathBuf> = {
            let mut st = self.state.lock().await;
            let Some(job) = st.jobs.get(&id).cloned() else {
                return Err((StatusCode::NOT_FOUND, "Job non trovato.".to_string()));
            };
            if job.status == JobStatus::Running {
                return Err((
                    StatusCode::CONFLICT,
                    "Impossibile eliminare un job in esecuzione: annullalo prima.".to_string(),
                ));
            }
            st.order.retain(|oid| oid != &id);
            st.pending.retain(|pid| pid != &id);
            st.cancels.remove(&id);
            st.jobs.remove(&id);

            let mut paths = Vec::new();
            for name in [&job.output_file, &job.thumb_file].into_iter().flatten() {
                let p = Path::new(name);
                if p.file_name().and_then(|s| s.to_str()) == Some(name.as_str()) {
                    paths.push(self.cfg.output_dir.join(name));
                }
            }
            paths
        };

        for path in files_to_delete {
            let _ = tokio::fs::remove_file(path).await;
        }
        self.persist_history().await;
        Ok(())
    }

    pub async fn save_upload(&self, bytes: &[u8]) -> Result<(Uuid, &'static str), String> {
        const MAX_UPLOAD_BYTES: usize = 15 * 1024 * 1024;
        if bytes.is_empty() {
            return Err("File vuoto.".to_string());
        }
        if bytes.len() > MAX_UPLOAD_BYTES {
            return Err("Immagine troppo grande (massimo 15 MB).".to_string());
        }
        let Some((ext, mime)) = detect_image_ext(bytes) else {
            return Err("Formato non supportato: carica un file PNG, JPEG o WebP.".to_string());
        };
        let id = Uuid::new_v4();
        let path = self
            .cfg
            .output_dir
            .join(format!("upload_{}.{ext}", id.hyphenated()));
        tokio::fs::write(&path, bytes)
            .await
            .map_err(|e| format!("Salvataggio upload fallito: {e}"))?;
        Ok((id, mime))
    }

    pub fn resolve_upload_path(&self, id: Uuid) -> Option<(PathBuf, &'static str)> {
        let stem = id.hyphenated().to_string();
        for (ext, mime) in [("png", "image/png"), ("jpg", "image/jpeg"), ("webp", "image/webp")] {
            let p = self.cfg.output_dir.join(format!("upload_{stem}.{ext}"));
            if p.is_file() {
                return Some((p, mime));
            }
        }
        None
    }

    pub async fn save_audio_upload(
        &self,
        bytes: &[u8],
        filename_hint: Option<&str>,
    ) -> Result<(Uuid, &'static str), String> {
        const MAX_AUDIO_UPLOAD_BYTES: usize = 25 * 1024 * 1024;
        if bytes.is_empty() {
            return Err("File audio vuoto.".to_string());
        }
        if bytes.len() > MAX_AUDIO_UPLOAD_BYTES {
            return Err("File audio troppo grande (massimo 25 MB).".to_string());
        }
        let Some((ext, mime)) = detect_audio_ext(bytes, filename_hint) else {
            return Err("Formato audio non supportato: usa WAV, MP3, OGG, FLAC o M4A.".to_string());
        };
        let id = Uuid::new_v4();
        let path = self
            .cfg
            .output_dir
            .join(format!("upload_audio_{}.{ext}", id.hyphenated()));
        tokio::fs::write(&path, bytes)
            .await
            .map_err(|e| format!("Salvataggio audio fallito: {e}"))?;
        Ok((id, mime))
    }

    pub fn resolve_audio_upload_path(&self, id: Uuid) -> Option<(PathBuf, &'static str)> {
        let stem = id.hyphenated().to_string();
        for (ext, mime) in [
            ("wav", "audio/wav"),
            ("mp3", "audio/mpeg"),
            ("ogg", "audio/ogg"),
            ("flac", "audio/flac"),
            ("m4a", "audio/mp4"),
        ] {
            let p = self
                .cfg
                .output_dir
                .join(format!("upload_audio_{stem}.{ext}"));
            if p.is_file() {
                return Some((p, mime));
            }
        }
        None
    }

    pub async fn resolve_media_path(&self, id: Uuid) -> Option<(PathBuf, &'static str)> {
        let st = self.state.lock().await;
        let job = st.jobs.get(&id)?;
        if job.status != JobStatus::Completed {
            return None;
        }
        let stem = id.hyphenated().to_string();
        match job.mode {
            JobMode::Image => {
                let p = self.cfg.output_dir.join(format!("{stem}.png"));
                p.is_file().then_some((p, "image/png"))
            }
            JobMode::Video => {
                let p = self.cfg.output_dir.join(format!("{stem}.mp4"));
                p.is_file().then_some((p, "video/mp4"))
            }
            JobMode::Audio => {
                for (ext, mime) in [("wav", "audio/wav"), ("mp3", "audio/mpeg")] {
                    let p = self.cfg.output_dir.join(format!("{stem}.{ext}"));
                    if p.is_file() {
                        return Some((p, mime));
                    }
                }
                None
            }
        }
    }

    pub async fn resolve_thumb_path(&self, id: Uuid) -> Option<(PathBuf, &'static str)> {
        let st = self.state.lock().await;
        let job = st.jobs.get(&id)?;
        if job.status != JobStatus::Completed {
            return None;
        }
        let stem = id.hyphenated().to_string();
        match job.mode {
            JobMode::Image => {
                let p = self.cfg.output_dir.join(format!("{stem}.png"));
                p.is_file().then_some((p, "image/png"))
            }
            JobMode::Video => {
                let p = self.cfg.output_dir.join(format!("{stem}_thumb.png"));
                p.is_file().then_some((p, "image/png"))
            }
            JobMode::Audio => None,
        }
    }

    pub async fn mux_audio_into_video(
        &self,
        video_job_id: Uuid,
        audio_job_id: Uuid,
    ) -> Result<JobRecord, (StatusCode, String)> {
        let (video_job, audio_job, video_path, audio_path) = {
            let st = self.state.lock().await;
            let v_job = st.jobs.get(&video_job_id).cloned().ok_or_else(|| {
                (StatusCode::NOT_FOUND, "Video non trovato.".to_string())
            })?;
            let a_job = st.jobs.get(&audio_job_id).cloned().ok_or_else(|| {
                (StatusCode::NOT_FOUND, "Audio non trovato.".to_string())
            })?;
            if v_job.mode != JobMode::Video || v_job.status != JobStatus::Completed {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "Il job sorgente deve essere un video completato.".to_string(),
                ));
            }
            if a_job.mode != JobMode::Audio || a_job.status != JobStatus::Completed {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "Il job audio deve essere un audio completato.".to_string(),
                ));
            }
            let v_path = self
                .cfg
                .output_dir
                .join(format!("{}.mp4", video_job_id.hyphenated()));
            if !v_path.is_file() {
                return Err((
                    StatusCode::NOT_FOUND,
                    "File MP4 video non trovato su disco.".to_string(),
                ));
            }
            let mut found_audio = None;
            for ext in ["wav", "mp3"] {
                let p = self
                    .cfg
                    .output_dir
                    .join(format!("{}.{ext}", audio_job_id.hyphenated()));
                if p.is_file() {
                    found_audio = Some(p);
                    break;
                }
            }
            let a_path = found_audio.ok_or_else(|| {
                (
                    StatusCode::NOT_FOUND,
                    "File audio WAV/MP3 non trovato su disco.".to_string(),
                )
            })?;
            (v_job, a_job, v_path, a_path)
        };

        let new_id = Uuid::new_v4();
        let new_stem = new_id.hyphenated().to_string();
        let out_name = format!("{new_stem}.mp4");
        let out_path = self.cfg.output_dir.join(&out_name);

        let ffmpeg_out = Command::new(&self.cfg.ffmpeg_bin)
            .args([
                "-y",
                "-i",
                &video_path.to_string_lossy(),
                "-i",
                &audio_path.to_string_lossy(),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                &out_path.to_string_lossy(),
            ])
            .output()
            .await
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Avvio ffmpeg mux fallito: {e}"),
                )
            })?;

        if !ffmpeg_out.status.success() || !out_path.is_file() {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                format!(
                    "Mux audio+video ffmpeg fallito: {}",
                    String::from_utf8_lossy(&ffmpeg_out.stderr)
                ),
            ));
        }

        let old_thumb = self
            .cfg
            .output_dir
            .join(format!("{}_thumb.png", video_job_id.hyphenated()));
        let new_thumb_name = if old_thumb.is_file() {
            let tn = format!("{new_stem}_thumb.png");
            let tp = self.cfg.output_dir.join(&tn);
            let _ = tokio::fs::copy(&old_thumb, &tp).await;
            Some(tn)
        } else {
            None
        };

        let now = Utc::now();
        let record = JobRecord {
            id: new_id,
            mode: JobMode::Video,
            status: JobStatus::Completed,
            prompt: format!("{} [Audio: {}]", video_job.prompt, audio_job.prompt),
            negative_prompt: video_job.negative_prompt,
            styled_prompt: video_job.styled_prompt,
            styled_negative: video_job.styled_negative,
            style_id: video_job.style_id,
            width: video_job.width,
            height: video_job.height,
            steps: video_job.steps,
            cfg_scale: video_job.cfg_scale,
            seed: video_job.seed,
            video_frames: video_job.video_frames,
            fps: video_job.fps,
            duration_secs: video_job.duration_secs,
            num_segments: video_job.num_segments,
            init_job_id: Some(video_job.id),
            checkpoint: video_job.checkpoint,
            loras: video_job.loras,
            init_upload_id: video_job.init_upload_id,
            strength: video_job.strength,
            video_engine: video_job.video_engine,
            audio_engine: audio_job.audio_engine,
            lyrics: audio_job.lyrics,
            tts_voice: audio_job.tts_voice,
            tts_language: audio_job.tts_language,
            tts_pause_ms: audio_job.tts_pause_ms,
            audio_job_id: Some(audio_job.id),
            audio_upload_id: None,
            model_used: format!("{} + {}", video_job.model_used, audio_job.model_used),
            applied_flags: vec!["ffmpeg-audio-mux".to_string()],
            progress_pct: 100,
            phase: "Completato (Video + Audio)".to_string(),
            last_log: "Mux audio AAC 192k completato".to_string(),
            error: None,
            output_file: Some(out_name),
            thumb_file: new_thumb_name,
            created_at: now,
            started_at: Some(now),
            finished_at: Some(now),
            elapsed_secs: Some(0.1),
        };

        {
            let mut st = self.state.lock().await;
            st.order.push(record.id);
            st.jobs.insert(record.id, record.clone());
        }
        self.persist_history().await;
        Ok(record)
    }

    async fn worker_loop(&self) {
        loop {
            let next_id = {
                let mut st = self.state.lock().await;
                st.pending.pop_front()
            };

            let Some(id) = next_id else {
                self.notify.notified().await;
                continue;
            };

            self.run_single_job(id).await;
        }
    }

    async fn run_single_job(&self, id: Uuid) {
        let job = {
            let mut st = self.state.lock().await;
            let Some(entry) = st.jobs.get_mut(&id) else {
                return;
            };
            if entry.status == JobStatus::Cancelled {
                return;
            }
            entry.status = JobStatus::Running;
            entry.started_at = Some(Utc::now());
            entry.progress_pct = 2;
            entry.phase = "Preparazione ambiente".to_string();
            entry.clone()
        };

        let (cancel_tx, mut cancel_rx) = watch::channel(false);
        {
            let mut st = self.state.lock().await;
            st.cancels.insert(id, cancel_tx);
        }
        self.persist_history().await;

        let t0 = Instant::now();
        let res = self.execute_job(&job, &mut cancel_rx).await;
        let elapsed = t0.elapsed().as_secs_f64();

        {
            let mut st = self.state.lock().await;
            st.cancels.remove(&id);
            if let Some(entry) = st.jobs.get_mut(&id) {
                entry.finished_at = Some(Utc::now());
                entry.elapsed_secs = Some((elapsed * 100.0).round() / 100.0);
                match res {
                    Ok((out_file, thumb_file)) => {
                        entry.status = JobStatus::Completed;
                        entry.progress_pct = 100;
                        entry.phase = "Completato".to_string();
                        entry.output_file = Some(out_file);
                        entry.thumb_file = thumb_file;
                    }
                    Err(JobExecError::Cancelled) => {
                        entry.status = JobStatus::Cancelled;
                        entry.phase = "Annullato".to_string();
                        entry.error = Some("Annullato dall'utente.".to_string());
                    }
                    Err(JobExecError::Failed(msg)) => {
                        entry.status = JobStatus::Failed;
                        entry.phase = "Errore".to_string();
                        entry.error = Some(msg);
                    }
                }
            }
        }
        self.persist_history().await;
    }

    async fn execute_job(
        &self,
        job: &JobRecord,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<(String, Option<String>), JobExecError> {
        let hw = detect_hardware().await;
        let has_broker = self.cfg.gpu_broker.as_ref().is_some_and(|p| p.is_file());
        if !has_broker {
            let is_talkinghead = matches!(job.mode, JobMode::Video)
                && job
                    .video_engine
                    .as_deref()
                    .is_some_and(is_talkinghead_video_engine);
            let needs_large_vram = (!matches!(job.mode, JobMode::Audio) && !is_talkinghead)
                || matches!(
                    job.audio_engine.as_deref(),
                    Some(AUDIO_ENGINE_ACESTEP | AUDIO_ENGINE_QWEN3_TTS)
                );
            if needs_large_vram {
                check_vram_headroom(hw.vram_total_mib, hw.vram_free_mib)
                    .map_err(JobExecError::Failed)?;
            }
        }
        let rec = recommended_flags(&hw);
        let stem = job.id.hyphenated().to_string();

        match job.mode {
            JobMode::Image => {
                if !self.cfg.sd_cli.is_file() {
                    return Err(JobExecError::Failed(format!(
                        "sd-cli non trovato in {:?}",
                        self.cfg.sd_cli
                    )));
                }
                self.execute_image_job(job, &stem, &rec, cancel_rx).await
            }
            JobMode::Video => {
                if job
                    .video_engine
                    .as_deref()
                    .is_some_and(is_talkinghead_video_engine)
                {
                    return self.execute_talkinghead_job(job, &stem, &hw, cancel_rx).await;
                }
                if !self.cfg.sd_cli.is_file() {
                    return Err(JobExecError::Failed(format!(
                        "sd-cli non trovato in {:?}",
                        self.cfg.sd_cli
                    )));
                }
                self.execute_video_job(job, &stem, &rec, cancel_rx).await
            }
            JobMode::Audio => self.execute_audio_job(job, &stem, &hw, cancel_rx).await,
        }
    }

    async fn resolve_init_source(
        &self,
        init_job_id: Option<Uuid>,
        init_upload_id: Option<Uuid>,
        label: &str,
    ) -> Result<Option<PathBuf>, JobExecError> {
        if let Some(init_id) = init_job_id {
            let (p, _) = self.resolve_thumb_path(init_id).await.ok_or_else(|| {
                JobExecError::Failed(format!("{label} non disponibile su disco."))
            })?;
            return Ok(Some(p));
        }
        if let Some(upload_id) = init_upload_id {
            let (p, _) = self.resolve_upload_path(upload_id).ok_or_else(|| {
                JobExecError::Failed(format!("{label} caricata non disponibile su disco."))
            })?;
            return Ok(Some(p));
        }
        Ok(None)
    }

    async fn execute_image_job(
        &self,
        job: &JobRecord,
        stem: &str,
        rec: &crate::hardware::RecommendedFlags,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<(String, Option<String>), JobExecError> {
        let ckpt_name = match &job.checkpoint {
            Some(name) => {
                if !is_safe_checkpoint_name(name) {
                    return Err(JobExecError::Failed("Nome checkpoint non valido.".into()));
                }
                name.clone()
            }
            None => resolve_default_image_checkpoint(&self.cfg.models_dir).ok_or_else(|| {
                JobExecError::Failed(format!(
                    "Nessun checkpoint trovato in {:?} (installa RealVisXL V5.0 Lightning, SDXL Turbo o FLUX.3 Klein dalla UI).",
                    self.cfg.models_dir
                ))
            })?,
        };
        if is_flux3_checkpoint(&ckpt_name) {
            return self
                .execute_flux3_image_job(job, stem, &ckpt_name, rec, cancel_rx)
                .await;
        }
        let ckpt = self.cfg.models_dir.join(&ckpt_name);
        let vae = self.cfg.models_dir.join("sdxl_vae.safetensors");
        if !ckpt.is_file() || !vae.is_file() {
            return Err(JobExecError::Failed(format!(
                "Modelli SDXL mancanti in {:?} (servono {} e sdxl_vae.safetensors)",
                self.cfg.models_dir, ckpt_name
            )));
        }

        let mut prompt_with_loras = job.styled_prompt.clone();
        let loras_dir = self.cfg.models_dir.join("loras");
        let mut applied_flags = rec.image_extra_args.clone();
        if !job.loras.is_empty() {
            let mut lora_tags = Vec::with_capacity(job.loras.len());
            for lora in &job.loras {
                let l_path = loras_dir.join(&lora.name);
                if !l_path.is_file() {
                    return Err(JobExecError::Failed(format!(
                        "LoRA '{}' non trovato in {:?}",
                        lora.name, loras_dir
                    )));
                }
                let l_stem = safetensors_stem(&lora.name);
                lora_tags.push(format!("<lora:{l_stem}:{:.2}>", lora.weight));
            }
            prompt_with_loras.push(' ');
            prompt_with_loras.push_str(&lora_tags.join(" "));
            applied_flags.push("--lora-model-dir".into());
            applied_flags.push(loras_dir.to_string_lossy().into_owned());
            applied_flags.push("--lora-apply-mode".into());
            applied_flags.push("auto".into());
        }

        let init_img = self
            .resolve_init_source(
                job.init_job_id,
                job.init_upload_id,
                "Immagine di partenza Img2Img",
            )
            .await?;

        let out_name = format!("{stem}.png");
        let out_path = self.cfg.output_dir.join(&out_name);
        let mut args = vec![
            "-m".into(),
            ckpt.to_string_lossy().into_owned(),
            "--vae".into(),
            vae.to_string_lossy().into_owned(),
            "-W".into(),
            job.width.to_string(),
            "-H".into(),
            job.height.to_string(),
            "--steps".into(),
            job.steps.to_string(),
            "--cfg-scale".into(),
            format!("{:.2}", job.cfg_scale),
            "--seed".into(),
            job.seed.to_string(),
            "-p".into(),
            prompt_with_loras,
        ];
        if !job.styled_negative.is_empty() {
            args.push("-n".into());
            args.push(job.styled_negative.clone());
        }
        if !job.loras.is_empty() {
            args.push("--lora-model-dir".into());
            args.push(loras_dir.to_string_lossy().into_owned());
            args.push("--lora-apply-mode".into());
            args.push("auto".into());
        }
        if let Some(ref init_path) = init_img {
            let strength = job.strength.unwrap_or(0.65);
            args.push("-i".into());
            args.push(init_path.to_string_lossy().into_owned());
            args.push("--strength".into());
            args.push(format!("{strength:.2}"));
            applied_flags.push(format!("--strength={strength:.2}"));
        }
        args.extend(rec.image_extra_args.clone());
        args.extend([
            "-o".into(),
            out_path.to_string_lossy().into_owned(),
            "-v".into(),
        ]);

        self.set_job_meta(
            job.id,
            ckpt_name,
            applied_flags,
            "Caricamento modello".to_string(),
            5,
        )
        .await;

        self.run_sd_cli_segment(
            job.id,
            &args,
            &[],
            7400,
            None,
            5,
            96,
            cancel_rx,
            std::slice::from_ref(&out_path),
        )
        .await?;

        if !out_path.is_file() {
            return Err(JobExecError::Failed(format!(
                "File di output atteso non trovato: {:?}",
                out_path
            )));
        }

        Ok((out_name.clone(), Some(out_name)))
    }

    async fn execute_flux3_image_job(
        &self,
        job: &JobRecord,
        stem: &str,
        ckpt_name: &str,
        rec: &crate::hardware::RecommendedFlags,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<(String, Option<String>), JobExecError> {
        let ckpt = self.cfg.models_dir.join(ckpt_name);
        let llm = self.cfg.models_dir.join("Qwen3VL-4B-Instruct-Q4_K_M.gguf");
        let vae = self.cfg.models_dir.join("flux2-vae.safetensors");
        let mut missing = Vec::new();
        if !ckpt.is_file() {
            missing.push(ckpt_name);
        }
        if !llm.is_file() {
            missing.push("Qwen3VL-4B-Instruct-Q4_K_M.gguf");
        }
        if !vae.is_file() {
            missing.push("flux2-vae.safetensors");
        }
        if !missing.is_empty() {
            return Err(JobExecError::Failed(format!(
                "File FLUX.3 Klein mancanti in {:?}: {} (installali da Modelli & LoRA).",
                self.cfg.models_dir,
                missing.join(", ")
            )));
        }

        let init_img = self
            .resolve_init_source(
                job.init_job_id,
                job.init_upload_id,
                "Immagine di riferimento per FLUX.3 Edit",
            )
            .await?;

        let out_name = format!("{stem}.png");
        let out_path = self.cfg.output_dir.join(&out_name);
        let (args, applied_flags) = build_flux3_args(
            &ckpt,
            &llm,
            &vae,
            job,
            init_img.as_deref(),
            &rec.image_extra_args,
            &out_path,
        );

        let model_label = if init_img.is_some() {
            format!("{ckpt_name} (Edit)")
        } else {
            ckpt_name.to_string()
        };
        self.set_job_meta(
            job.id,
            model_label,
            applied_flags,
            "Caricamento modello".to_string(),
            5,
        )
        .await;

        self.run_sd_cli_segment(
            job.id,
            &args,
            &[],
            7400,
            None,
            5,
            96,
            cancel_rx,
            std::slice::from_ref(&out_path),
        )
        .await?;

        if !out_path.is_file() {
            return Err(JobExecError::Failed(format!(
                "File di output atteso non trovato: {:?}",
                out_path
            )));
        }

        Ok((out_name.clone(), Some(out_name)))
    }

    async fn execute_video_job(
        &self,
        job: &JobRecord,
        stem: &str,
        rec: &crate::hardware::RecommendedFlags,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<(String, Option<String>), JobExecError> {
        let is_wan22 = job.video_engine.as_deref() == Some(VIDEO_ENGINE_WAN22_5B);
        let t5 = self.cfg.models_dir.join("umt5-xxl-encoder-Q4_K_M.gguf");
        let num_segments = job.num_segments.unwrap_or(1).max(1);
        let seg_frames = job.video_frames.unwrap_or(33);
        let fps = job.fps.unwrap_or(16);
        let has_init = job.init_job_id.is_some() || job.init_upload_id.is_some();

        let wan22_model = self.cfg.models_dir.join("Wan2.2-TI2V-5B-Q4_K_M.gguf");
        let wan22_vae = self.cfg.models_dir.join("wan2.2_vae.safetensors");
        let t2v_q8 = self.cfg.models_dir.join("Wan2.1-T2V-1.3B-Q8_0.gguf");
        let t2v_q4 = self.cfg.models_dir.join("Wan2.1-T2V-1.3B-Q4_K_S.gguf");
        let vace_q8 = self.cfg.models_dir.join("wan2.1-vace-1.3b-q8_0.gguf");
        let wan21_vae = self.cfg.models_dir.join("wan_2.1_vae.safetensors");

        let (vae_path, t2v_model, model_label, video_extra_args, need_mib) = if is_wan22 {
            if !wan22_model.is_file() || !wan22_vae.is_file() || !t5.is_file() {
                return Err(JobExecError::Failed(format!(
                    "File Wan 2.2 TI2V 5B mancanti in {:?} (servono Wan2.2-TI2V-5B-Q4_K_M.gguf, wan2.2_vae.safetensors, umt5-xxl-encoder-Q4_K_M.gguf)",
                    self.cfg.models_dir
                )));
            }
            (
                wan22_vae,
                None,
                "Wan2.2-TI2V-5B-Q4_K_M.gguf".to_string(),
                build_wan22_extra_args(&rec.video_extra_args),
                7400_u64,
            )
        } else {
            if !t5.is_file() || !wan21_vae.is_file() {
                return Err(JobExecError::Failed(format!(
                    "File companion Wan 2.1 mancanti in {:?} (umt5-xxl-encoder-Q4_K_M.gguf / wan_2.1_vae.safetensors)",
                    self.cfg.models_dir
                )));
            }
            if (num_segments > 1 || has_init) && !vace_q8.is_file() {
                return Err(JobExecError::Failed(format!(
                    "Modello Wan 2.1 VACE 1.3B mancante in {:?} (serve wan2.1-vace-1.3b-q8_0.gguf per video >2s o Image-to-Video)",
                    self.cfg.models_dir
                )));
            }
            let t2v = if t2v_q8.is_file() {
                Some((t2v_q8, "Wan2.1-T2V-1.3B-Q8_0.gguf".to_string()))
            } else if t2v_q4.is_file() {
                Some((t2v_q4, "Wan2.1-T2V-1.3B-Q4_K_S.gguf".to_string()))
            } else {
                None
            };
            let label = if has_init {
                "wan2.1-vace-1.3b-q8_0.gguf".to_string()
            } else if num_segments > 1 {
                match &t2v {
                    Some((_, name)) => format!("{name} + wan2.1-vace-1.3b-q8_0.gguf"),
                    None => "wan2.1-vace-1.3b-q8_0.gguf".to_string(),
                }
            } else {
                match &t2v {
                    Some((_, name)) => name.clone(),
                    None if vace_q8.is_file() => "wan2.1-vace-1.3b-q8_0.gguf".to_string(),
                    None => {
                        return Err(JobExecError::Failed(format!(
                            "Nessun modello Wan 2.1 1.3B GGUF trovato in {:?}",
                            self.cfg.models_dir
                        )));
                    }
                }
            };
            (wan21_vae, t2v, label, rec.video_extra_args.clone(), 6400_u64)
        };

        let init_image_path = self
            .resolve_init_source(
                job.init_job_id,
                job.init_upload_id,
                "Immagine di riferimento",
            )
            .await?;

        let mut applied_flags: Vec<String> = rec
            .video_env
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        applied_flags.extend(video_extra_args.clone());

        self.set_job_meta(
            job.id,
            model_label,
            applied_flags,
            if num_segments > 1 {
                format!("Blocco 1/{num_segments} · Preparazione")
            } else {
                "Caricamento modello".to_string()
            },
            4,
        )
        .await;

        let mut temp_files: Vec<PathBuf> = Vec::new();
        let mut seg_avis: Vec<PathBuf> = Vec::new();
        let mut current_ref_img = init_image_path;

        for seg_idx in 0..num_segments {
            if *cancel_rx.borrow() {
                cleanup_paths(&temp_files).await;
                return Err(JobExecError::Cancelled);
            }

            let seg_avi = self.cfg.output_dir.join(format!("{stem}_seg{seg_idx}.avi"));
            temp_files.push(seg_avi.clone());

            let seg_seed = job.seed + i64::from(seg_idx);
            let args = if is_wan22 {
                build_video_sd_args(
                    &wan22_model,
                    &t5,
                    &vae_path,
                    current_ref_img.as_deref(),
                    job,
                    seg_frames,
                    fps,
                    seg_seed,
                    &video_extra_args,
                    &seg_avi,
                )
            } else if let Some(init_img) = current_ref_img.as_deref() {
                let seg_dgl = self.cfg.output_dir.join(format!("{stem}_seg{seg_idx}.dgl"));
                let dgl_src = render_vace_i2v_dgl(
                    &vace_q8,
                    &t5,
                    &vae_path,
                    init_img,
                    job,
                    seg_frames,
                    fps,
                    seg_seed,
                    &video_extra_args,
                    &seg_avi,
                );
                tokio::fs::write(&seg_dgl, dgl_src).await.map_err(|e| {
                    JobExecError::Failed(format!("Scrittura script DGL fallita: {e}"))
                })?;
                temp_files.push(seg_dgl.clone());
                build_video_dgl_args(&seg_dgl, &video_extra_args)
            } else {
                let dit_path = match &t2v_model {
                    Some((p, _)) => p.as_path(),
                    None => vace_q8.as_path(),
                };
                build_video_sd_args(
                    dit_path,
                    &t5,
                    &vae_path,
                    None,
                    job,
                    seg_frames,
                    fps,
                    seg_seed,
                    &video_extra_args,
                    &seg_avi,
                )
            };

            let pct_start = 4 + ((seg_idx * 90) / num_segments) as u8;
            let pct_end = 4 + (((seg_idx + 1) * 90) / num_segments) as u8;
            let prefix = (num_segments > 1).then(|| format!("Blocco {}/{num_segments}", seg_idx + 1));

            let run_res = self
                .run_sd_cli_segment(
                    job.id,
                    &args,
                    &rec.video_env,
                    need_mib,
                    prefix.as_deref(),
                    pct_start,
                    pct_end,
                    cancel_rx,
                    &temp_files,
                )
                .await;

            if let Err(e) = run_res {
                cleanup_paths(&temp_files).await;
                return Err(e);
            }
            if !seg_avi.is_file() {
                cleanup_paths(&temp_files).await;
                return Err(JobExecError::Failed(format!(
                    "Segmento {seg_idx} non prodotto: {:?}",
                    seg_avi
                )));
            }
            seg_avis.push(seg_avi.clone());

            if seg_idx + 1 < num_segments {
                let last_png = self
                    .cfg
                    .output_dir
                    .join(format!("{stem}_seg{seg_idx}_last.png"));
                temp_files.push(last_png.clone());
                if let Err(e) = extract_video_frame(
                    &self.cfg.ffmpeg_bin,
                    &seg_avi,
                    seg_frames.saturating_sub(1),
                    &last_png,
                )
                .await
                {
                    cleanup_paths(&temp_files).await;
                    return Err(JobExecError::Failed(e));
                }
                current_ref_img = Some(last_png);
            }
        }

        {
            let mut st = self.state.lock().await;
            if let Some(entry) = st.jobs.get_mut(&job.id) {
                entry.progress_pct = 96;
                entry.phase = if num_segments > 1 {
                    format!("Unione {num_segments} blocchi e codifica MP4")
                } else {
                    "Codifica MP4 e miniatura".to_string()
                };
            }
        }

        let final_mp4_name = format!("{stem}.mp4");
        let final_mp4_path = self.cfg.output_dir.join(&final_mp4_name);
        if let Err(e) = stitch_video_segments(&self.cfg.ffmpeg_bin, &seg_avis, &final_mp4_path).await
        {
            cleanup_paths(&temp_files).await;
            return Err(JobExecError::Failed(e));
        }

        let thumb_name = format!("{stem}_thumb.png");
        let thumb_path = self.cfg.output_dir.join(&thumb_name);
        let total_frames = seg_frames + (num_segments - 1) * seg_frames.saturating_sub(1);
        let mid_frame = (total_frames / 2).saturating_sub(1);
        if let Err(e) =
            extract_video_frame(&self.cfg.ffmpeg_bin, &final_mp4_path, mid_frame, &thumb_path).await
        {
            cleanup_paths(&temp_files).await;
            return Err(JobExecError::Failed(e));
        }

        cleanup_paths(&temp_files).await;
        Ok((final_mp4_name, Some(thumb_name)))
    }

    async fn execute_talkinghead_job(
        &self,
        job: &JobRecord,
        stem: &str,
        hw: &crate::hardware::HardwareSnapshot,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<(String, Option<String>), JobExecError> {
        let audio_cli = self
            .cfg
            .audio_cli
            .as_ref()
            .filter(|p| p.is_file())
            .ok_or_else(|| {
                JobExecError::Failed(
                    "audiocpp_cli non configurato o non trovato (avvia con --audio-cli /percorso/audiocpp_cli)."
                        .into(),
                )
            })?;

        let engine = job
            .video_engine
            .as_deref()
            .unwrap_or(VIDEO_ENGINE_TALKINGHEAD);
        let is_ditto = engine == VIDEO_ENGINE_DITTO;
        let model_fname = if is_ditto {
            "ditto-f16.gguf"
        } else {
            "talkinghead-realtime-f16.gguf"
        };
        let model_path = self.cfg.models_dir.join(model_fname);
        if !model_path.is_file() {
            return Err(JobExecError::Failed(format!(
                "Modello mancante in {:?}: {} (installalo dal Gestore Modelli).",
                self.cfg.models_dir, model_fname
            )));
        }

        let portrait_path = self
            .resolve_init_source(job.init_job_id, job.init_upload_id, "Ritratto")
            .await?
            .ok_or_else(|| JobExecError::Failed("Ritratto di riferimento mancante.".into()))?;

        let audio_path = if let Some(audio_id) = job.audio_job_id {
            let (p, mime) = self.resolve_media_path(audio_id).await.ok_or_else(|| {
                JobExecError::Failed("File audio sorgente non trovato su disco.".into())
            })?;
            if !mime.starts_with("audio/") {
                return Err(JobExecError::Failed(
                    "Il job sorgente selezionato non è un file audio.".into(),
                ));
            }
            p
        } else if let Some(upload_id) = job.audio_upload_id {
            let (p, _) = self.resolve_audio_upload_path(upload_id).ok_or_else(|| {
                JobExecError::Failed("File audio caricato non trovato su disco.".into())
            })?;
            p
        } else {
            return Err(JobExecError::Failed("Sorgente audio mancante.".into()));
        };

        let tmp_dir = self.cfg.output_dir.join(format!("th_tmp_{stem}"));
        let frames_dir = tmp_dir.join("frames");
        if let Err(e) = tokio::fs::create_dir_all(&frames_dir).await {
            return Err(JobExecError::Failed(format!(
                "Creazione directory temporanea Talking Head fallita: {e}"
            )));
        }

        let input_wav = tmp_dir.join("input.wav");
        if let Err(e) = normalize_audio_to_wav(&self.cfg.ffmpeg_bin, &audio_path, &input_wav).await {
            let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
            return Err(JobExecError::Failed(e));
        }

        let effective_portrait = if portrait_path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("webp"))
        {
            let conv = tmp_dir.join("portrait.png");
            if let Err(e) = convert_to_png(&self.cfg.ffmpeg_bin, &portrait_path, &conv).await {
                let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
                return Err(JobExecError::Failed(e));
            }
            conv
        } else {
            portrait_path
        };

        let use_cuda = hw.vram_total_mib > 0;
        let backend = if use_cuda { "cuda" } else { "cpu" };
        if is_ditto && !use_cuda {
            let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
            return Err(JobExecError::Failed(
                "DITTO TalkingHead richiede una GPU CUDA con cuDNN.".into(),
            ));
        }

        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(4);
        let cli_args = build_talkinghead_cli_args(
            engine,
            &model_path,
            &input_wav,
            &effective_portrait,
            &frames_dir,
            threads,
            backend,
        );
        let envs = build_audio_cli_envs(audio_cli);
        let need_mib = if is_ditto { 4000 } else { 2500 };
        let label = if is_ditto {
            "DITTO TalkingHead"
        } else {
            "Ampixa TalkingHead"
        };

        let mut applied_flags = vec![
            format!("--family {}", if is_ditto { "ditto" } else { "talkinghead" }),
            format!("--backend {backend}"),
            format!("--threads {threads}"),
        ];
        if is_ditto {
            applied_flags.push("renderer=cudnn (F16)".to_string());
        }

        self.set_job_meta(
            job.id,
            model_fname.to_string(),
            applied_flags,
            format!("{label} · preparazione"),
            8,
        )
        .await;

        let run_res = self
            .run_tool_segment(
                audio_cli,
                "audiocpp_cli",
                job.id,
                &cli_args,
                &envs,
                need_mib,
                Some(label),
                10,
                82,
                cancel_rx,
                &[],
            )
            .await;
        if let Err(err) = run_res {
            let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
            return Err(err);
        }

        {
            let mut st = self.state.lock().await;
            if let Some(entry) = st.jobs.get_mut(&job.id) {
                entry.progress_pct = 86;
                entry.phase = format!("{label} · codifica MP4 + audio");
            }
        }

        let (logged_w, logged_h, logged_fps) = {
            let st = self.state.lock().await;
            st.jobs
                .get(&job.id)
                .map(|j| (j.width, j.height, j.fps.unwrap_or(25)))
                .unwrap_or((0, 0, 25))
        };

        let out_name = format!("{stem}.mp4");
        let out_mp4 = self.cfg.output_dir.join(&out_name);
        let (final_w, final_h, final_fps) = match encode_talkinghead_frames_to_mp4(
            &self.cfg.ffmpeg_bin,
            &frames_dir,
            &input_wav,
            &out_mp4,
            logged_w,
            logged_h,
            logged_fps,
        )
        .await
        {
            Ok(dims) => dims,
            Err(e) => {
                let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
                return Err(JobExecError::Failed(e));
            }
        };

        {
            let mut st = self.state.lock().await;
            if let Some(entry) = st.jobs.get_mut(&job.id) {
                entry.width = final_w;
                entry.height = final_h;
                entry.fps = Some(final_fps);
                entry.progress_pct = 96;
                entry.phase = "Estrazione miniatura".to_string();
            }
        }

        let thumb_name = format!("{stem}_thumb.png");
        let thumb_path = self.cfg.output_dir.join(&thumb_name);
        let thumb_opt = match extract_video_frame(&self.cfg.ffmpeg_bin, &out_mp4, 0, &thumb_path).await {
            Ok(()) => Some(thumb_name),
            Err(_) => None,
        };

        let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
        if !out_mp4.is_file() {
            return Err(JobExecError::Failed(format!(
                "File MP4 Talking Head atteso non trovato: {:?}",
                out_mp4
            )));
        }
        Ok((out_name, thumb_opt))
    }

    async fn execute_audio_job(
        &self,
        job: &JobRecord,
        stem: &str,
        hw: &crate::hardware::HardwareSnapshot,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<(String, Option<String>), JobExecError> {
        let audio_cli = self
            .cfg
            .audio_cli
            .as_ref()
            .filter(|p| p.is_file())
            .ok_or_else(|| {
                JobExecError::Failed(
                    "audiocpp_cli non configurato o non trovato (avvia con --audio-cli /percorso/audiocpp_cli)."
                        .into(),
                )
            })?;

        let engine = job
            .audio_engine
            .as_deref()
            .unwrap_or(AUDIO_ENGINE_SA3_MUSIC);
        let (model_fname, need_mib) = match engine {
            AUDIO_ENGINE_SA3_SFX => ("stable-audio-3-small-sfx-q8_0.gguf", 2500_u64),
            AUDIO_ENGINE_ACESTEP => ("ace-step-1.5-turbo-q8_0.gguf", 7400_u64),
            AUDIO_ENGINE_QWEN3_TTS => ("qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf", 4200_u64),
            AUDIO_ENGINE_KOKORO_TTS => ("kokoro-82m-multilingual-q8_0.gguf", 1500_u64),
            _ => ("stable-audio-3-small-music-q8_0.gguf", 2500_u64),
        };
        let model_path = self.cfg.models_dir.join(model_fname);
        if !model_path.is_file() {
            return Err(JobExecError::Failed(format!(
                "Modello audio mancante in {:?}: {} (scaricalo da Modelli & LoRA).",
                self.cfg.models_dir, model_fname
            )));
        }

        let use_cuda = hw.vram_total_mib > 0;
        let out_name = format!("{stem}.wav");
        let out_path = self.cfg.output_dir.join(&out_name);

        if matches!(engine, AUDIO_ENGINE_QWEN3_TTS | AUDIO_ENGINE_KOKORO_TTS) {
            let lang = normalize_tts_language(job.tts_language.as_deref());
            let turns = parse_dialogue_turns(
                &job.styled_prompt,
                engine,
                &lang,
                job.tts_voice.as_deref(),
            )
            .map_err(JobExecError::Failed)?;
            let pause_ms = job.tts_pause_ms.unwrap_or(300).min(2000);
            let tmp_dir = self.cfg.output_dir.join(format!(".tts_tmp_{stem}"));
            let turns_dir = tmp_dir.join("turns");
            tokio::fs::create_dir_all(&turns_dir)
                .await
                .map_err(|e| JobExecError::Failed(format!("Creazione cartella TTS fallita: {e}")))?;

            let req_path = tmp_dir.join("requests.json");
            let seq_json = build_tts_request_sequence_json(engine, &turns, &lang, job.seed);
            let seq_bytes = serde_json::to_vec_pretty(&seq_json).map_err(|e| {
                JobExecError::Failed(format!("Serializzazione request-sequence fallita: {e}"))
            })?;
            if let Err(e) = tokio::fs::write(&req_path, &seq_bytes).await {
                let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
                return Err(JobExecError::Failed(format!(
                    "Scrittura requests.json fallita: {e}"
                )));
            }

            let family = if engine == AUDIO_ENGINE_QWEN3_TTS {
                "qwen3_tts"
            } else {
                "kokoro_tts"
            };
            let backend = if use_cuda { "cuda" } else { "cpu" };
            let args = vec![
                "--task".into(),
                "tts".into(),
                "--family".into(),
                family.into(),
                "--model".into(),
                model_path.to_string_lossy().into_owned(),
                "--backend".into(),
                backend.into(),
                "--request-sequence".into(),
                req_path.to_string_lossy().into_owned(),
                "--out-dir".into(),
                turns_dir.to_string_lossy().into_owned(),
                "--metrics".into(),
                "--log".into(),
            ];
            let applied_flags = vec![
                format!("--family {family}"),
                format!("--backend {backend}"),
                format!("turns={}", turns.len()),
                format!("lang={lang}"),
                format!("pause={pause_ms}ms"),
            ];
            self.set_job_meta(
                job.id,
                model_fname.to_string(),
                applied_flags,
                format!("Sintesi parlato ({} battut{})", turns.len(), if turns.len() == 1 { "a" } else { "e" }),
                10,
            )
            .await;

            let run_res = self
                .run_tool_segment(
                    audio_cli,
                    "audiocpp_cli",
                    job.id,
                    &args,
                    &[],
                    need_mib,
                    Some("Parlato TTS"),
                    10,
                    85,
                    cancel_rx,
                    &[],
                )
                .await;
            if let Err(err) = run_res {
                let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
                return Err(err);
            }

            let mut turn_paths = Vec::with_capacity(turns.len());
            for idx in 0..turns.len() {
                let p = turns_dir.join(format!("turn_{idx:03}.wav"));
                if !p.is_file() {
                    let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
                    return Err(JobExecError::Failed(format!(
                        "Battuta TTS mancante dopo sintesi: {:?}",
                        p
                    )));
                }
                turn_paths.push(p);
            }

            if turn_paths.len() == 1 {
                if let Err(e) = tokio::fs::rename(&turn_paths[0], &out_path).await {
                    if let Err(ce) = tokio::fs::copy(&turn_paths[0], &out_path).await {
                        let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
                        return Err(JobExecError::Failed(format!(
                            "Salvataggio WAV TTS fallito: {e} / {ce}"
                        )));
                    }
                }
            } else {
                {
                    let mut st = self.state.lock().await;
                    if let Some(j) = st.jobs.get_mut(&job.id) {
                        j.phase = "Montaggio dialogo (ffmpeg)".into();
                        j.progress_pct = 90;
                    }
                }
                if let Err(e) =
                    stitch_audio_turns_with_ffmpeg(&self.cfg.ffmpeg_bin, &turn_paths, pause_ms, &out_path)
                        .await
                {
                    let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
                    return Err(JobExecError::Failed(e));
                }
            }

            let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
            if !out_path.is_file() {
                return Err(JobExecError::Failed(format!(
                    "File audio finale non trovato: {:?}",
                    out_path
                )));
            }
            return Ok((out_name, None));
        }

        let low_vram = hw.vram_total_mib > 0 && hw.vram_total_mib <= 10_240;
        let (args, applied_flags) =
            build_audio_cli_args(&model_path, engine, job, use_cuda, low_vram, &out_path);

        self.set_job_meta(
            job.id,
            model_fname.to_string(),
            applied_flags,
            "Generazione audio".to_string(),
            10,
        )
        .await;

        self.run_tool_segment(
            audio_cli,
            "audiocpp_cli",
            job.id,
            &args,
            &[],
            need_mib,
            None,
            10,
            96,
            cancel_rx,
            std::slice::from_ref(&out_path),
        )
        .await?;

        if !out_path.is_file() {
            return Err(JobExecError::Failed(format!(
                "File audio atteso non trovato: {:?}",
                out_path
            )));
        }

        Ok((out_name, None))
    }

    async fn set_job_meta(
        &self,
        id: Uuid,
        model_used: String,
        applied_flags: Vec<String>,
        phase: String,
        progress_pct: u8,
    ) {
        let mut st = self.state.lock().await;
        if let Some(entry) = st.jobs.get_mut(&id) {
            entry.model_used = model_used;
            entry.applied_flags = applied_flags;
            entry.phase = phase;
            entry.progress_pct = progress_pct;
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_sd_cli_segment(
        &self,
        job_id: Uuid,
        sd_args: &[String],
        envs: &[(String, String)],
        need_mib: u64,
        phase_prefix: Option<&str>,
        pct_start: u8,
        pct_end: u8,
        cancel_rx: &mut watch::Receiver<bool>,
        temp_files: &[PathBuf],
    ) -> Result<(), JobExecError> {
        self.run_tool_segment(
            &self.cfg.sd_cli,
            "sd-cli",
            job_id,
            sd_args,
            envs,
            need_mib,
            phase_prefix,
            pct_start,
            pct_end,
            cancel_rx,
            temp_files,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_tool_segment(
        &self,
        tool_bin: &Path,
        tool_label: &str,
        job_id: Uuid,
        tool_args: &[String],
        envs: &[(String, String)],
        need_mib: u64,
        phase_prefix: Option<&str>,
        pct_start: u8,
        pct_end: u8,
        cancel_rx: &mut watch::Receiver<bool>,
        temp_files: &[PathBuf],
    ) -> Result<(), JobExecError> {
        let has_broker = self.cfg.gpu_broker.as_deref().is_some_and(|p| p.is_file());
        let (bin, args) = build_broker_command(
            self.cfg.gpu_broker.as_deref(),
            tool_bin,
            tool_args,
            need_mib,
        );

        const MAX_BUSY_RETRIES: usize = 6;
        let span = pct_end.saturating_sub(pct_start) as u16;

        for attempt in 0..=MAX_BUSY_RETRIES {
            let mut cmd = Command::new(&bin);
            cmd.args(&args)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            for (k, v) in envs {
                cmd.env(k, v);
            }

            let mut child = cmd
                .spawn()
                .map_err(|e| JobExecError::Failed(format!("Avvio {:?} fallito: {e}", bin)))?;

            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            let (tx, mut rx) = mpsc::unbounded_channel::<String>();
            if let Some(out) = stdout {
                let tx_out = tx.clone();
                tokio::spawn(async move {
                    stream_pipe(out, tx_out).await;
                });
            }
            if let Some(err) = stderr {
                let tx_err = tx.clone();
                tokio::spawn(async move {
                    stream_pipe(err, tx_err).await;
                });
            }
            drop(tx);

            let mut stage = ProgressStage::Loading;
            let mut recent_lines: VecDeque<String> = VecDeque::with_capacity(20);

            let wait_result = loop {
                tokio::select! {
                    _ = cancel_rx.changed() => {
                        if *cancel_rx.borrow() {
                            terminate_child_gracefully(&mut child).await;
                            cleanup_paths(temp_files).await;
                            return Err(JobExecError::Cancelled);
                        }
                    }
                    maybe_line = rx.recv() => {
                        if let Some(line) = maybe_line {
                            if recent_lines.len() >= 20 {
                                recent_lines.pop_front();
                            }
                            recent_lines.push_back(line.clone());
                            let (new_stage, local_pct, phase) = parse_sd_cli_progress(&line, stage.clone());
                            stage = new_stage;
                            let th_dims = parse_talkinghead_rgb_output(&line);
                            let mut st = self.state.lock().await;
                            if let Some(entry) = st.jobs.get_mut(&job_id) {
                                if let Some((w, h, fps)) = th_dims {
                                    entry.width = w;
                                    entry.height = h;
                                    entry.fps = Some(fps);
                                }
                                if let Some(lp) = local_pct {
                                    let mapped = pct_start.saturating_add(((u16::from(lp) * span) / 100) as u8);
                                    if mapped > entry.progress_pct {
                                        entry.progress_pct = mapped;
                                    }
                                }
                                if let Some(ph) = phase {
                                    entry.phase = match phase_prefix {
                                        Some(pref) => format!("{pref} · {ph}"),
                                        None => ph,
                                    };
                                }
                                entry.last_log = line;
                            }
                        } else {
                            break child.wait().await;
                        }
                    }
                }
            };

            let status = wait_result
                .map_err(|e| JobExecError::Failed(format!("Errore attesa processo: {e}")))?;

            if status.success() {
                return Ok(());
            }

            if has_broker && status.code() == Some(3) && attempt < MAX_BUSY_RETRIES {
                let next_try = attempt + 1;
                {
                    let mut st = self.state.lock().await;
                    if let Some(entry) = st.jobs.get_mut(&job_id) {
                        let msg = format!("GPU occupata · nuovo tentativo ({next_try}/{MAX_BUSY_RETRIES})");
                        entry.phase = match phase_prefix {
                            Some(pref) => format!("{pref} · {msg}"),
                            None => msg,
                        };
                    }
                }
                tokio::select! {
                    _ = cancel_rx.changed() => {
                        if *cancel_rx.borrow() {
                            cleanup_paths(temp_files).await;
                            return Err(JobExecError::Cancelled);
                        }
                    }
                    _ = tokio::time::sleep(std::time::Duration::from_secs(5)) => {}
                }
                continue;
            }

            let tail = recent_lines.into_iter().collect::<Vec<_>>().join(" | ");
            return Err(JobExecError::Failed(format!(
                "{tool_label} terminato con codice {:?}: {tail}",
                status.code()
            )));
        }

        unreachable!("busy retry loop always returns")
    }

    async fn persist_history(&self) {
        let records: Vec<JobRecord> = {
            let st = self.state.lock().await;
            st.order
                .iter()
                .filter_map(|id| st.jobs.get(id).cloned())
                .collect()
        };
        let path = self.cfg.output_dir.join("history.json");
        let tmp = self.cfg.output_dir.join("history.json.tmp");
        if let Ok(json) = serde_json::to_string_pretty(&records) {
            if tokio::fs::write(&tmp, json).await.is_ok() {
                let _ = tokio::fs::rename(&tmp, &path).await;
            }
        }
    }
}

/// Adapts hardware video flags from Wan 2.1 (`flow-shift 8.0`, `--rng cpu`) to Wan 2.2 TI2V 5B.
pub fn build_wan22_extra_args(base: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(base.len() + 6);
    let mut i = 0;
    let mut has_vae_tiling = false;
    while i < base.len() {
        let arg = &base[i];
        if arg == "--flow-shift" || arg == "--rng" || arg == "--vae-tile-size" {
            i += 2;
            continue;
        }
        if arg == "--temporal-tiling" {
            i += 1;
            continue;
        }
        if arg == "--vae-tiling" {
            has_vae_tiling = true;
        }
        out.push(arg.clone());
        i += 1;
    }
    if !has_vae_tiling {
        out.push("--vae-tiling".into());
    }
    out.extend([
        "--flow-shift".into(),
        "3.0".into(),
        "--temporal-tiling".into(),
        "--vae-tile-size".into(),
        "256x256".into(),
    ]);
    out
}

fn build_flux3_args(
    ckpt_path: &Path,
    llm_path: &Path,
    vae_path: &Path,
    job: &JobRecord,
    init_image: Option<&Path>,
    extra_args: &[String],
    out_path: &Path,
) -> (Vec<String>, Vec<String>) {
    let mut args = vec![
        "--diffusion-model".into(),
        ckpt_path.to_string_lossy().into_owned(),
        "--llm".into(),
        llm_path.to_string_lossy().into_owned(),
        "--vae".into(),
        vae_path.to_string_lossy().into_owned(),
        "-W".into(),
        job.width.to_string(),
        "-H".into(),
        job.height.to_string(),
        "--steps".into(),
        job.steps.to_string(),
        "--cfg-scale".into(),
        format!("{:.2}", job.cfg_scale),
        "--sampling-method".into(),
        "euler".into(),
        "--seed".into(),
        job.seed.to_string(),
        "-p".into(),
        job.styled_prompt.clone(),
    ];
    let mut applied_flags = Vec::new();
    if let Some(init_path) = init_image {
        args.push("-r".into());
        args.push(init_path.to_string_lossy().into_owned());
        applied_flags.push("-r (FLUX.3 Edit)".into());
    }
    if !extra_args.iter().any(|a| a == "--offload-to-cpu") {
        args.push("--offload-to-cpu".into());
        applied_flags.push("--offload-to-cpu".into());
    }
    args.extend(extra_args.iter().cloned());
    applied_flags.extend(extra_args.iter().cloned());
    args.extend([
        "-o".into(),
        out_path.to_string_lossy().into_owned(),
        "-v".into(),
    ]);
    (args, applied_flags)
}

pub fn build_audio_cli_args(
    model_path: &Path,
    engine: &str,
    job: &JobRecord,
    use_cuda: bool,
    low_vram: bool,
    out_path: &Path,
) -> (Vec<String>, Vec<String>) {
    let is_acestep = engine == AUDIO_ENGINE_ACESTEP;
    let family = if is_acestep { "ace_step" } else { "stable_audio" };
    let backend = if use_cuda { "cuda" } else { "cpu" };
    let mut args = vec![
        "--task".into(),
        "gen".into(),
        "--family".into(),
        family.into(),
        "--model".into(),
        model_path.to_string_lossy().into_owned(),
        "--backend".into(),
        backend.into(),
    ];
    let mut applied_flags = vec![format!("--family {family}"), format!("--backend {backend}")];

    if is_acestep {
        args.extend(["--task-route".into(), "text2music".into()]);
        if low_vram {
            args.extend([
                "--session-option".into(),
                "ace_step.mem_saver=true".into(),
                "--session-option".into(),
                "ace_step.vae_tile_frames=128".into(),
                "--session-option".into(),
                "ace_step.vae_tile_overlap_frames=32".into(),
            ]);
            applied_flags.push("mem_saver+vae_tile=128/32".into());
        }
        if let Some(ref l) = job.lyrics {
            let trimmed = l.trim();
            if !trimmed.is_empty() {
                args.push("--lyrics".into());
                args.push(trimmed.to_string());
                applied_flags.push("--lyrics".into());
            }
        }
    }

    let dur = job
        .duration_secs
        .unwrap_or(if is_acestep { 20 } else { 15 });
    args.extend([
        "--text".into(),
        job.styled_prompt.clone(),
        "--duration-seconds".into(),
        dur.to_string(),
        "--seed".into(),
        job.seed.to_string(),
        "--metrics".into(),
        "--log".into(),
        "--out".into(),
        out_path.to_string_lossy().into_owned(),
    ]);
    (args, applied_flags)
}

const QWEN3_CUSTOM_VOICES: &[&str] = &[
    "Ryan", "Serena", "Aiden", "Vivian", "Dylan", "Sohee", "Eric", "Ono_Anna", "Uncle_Fu",
];

pub fn normalize_tts_language(raw: Option<&str>) -> String {
    match raw.map(str::trim).unwrap_or("it").to_lowercase().as_str() {
        "" | "it" | "it-it" | "italian" | "italiano" => "it".to_string(),
        "en" | "en-us" | "en-gb" | "english" | "inglese" => "en".to_string(),
        "es" | "es-es" | "spanish" | "spagnolo" | "español" => "es".to_string(),
        "fr" | "fr-fr" | "french" | "francese" => "fr".to_string(),
        "de" | "de-de" | "german" | "tedesco" => "de".to_string(),
        "pt" | "pt-br" | "portuguese" | "portoghese" => "pt".to_string(),
        "ja" | "japanese" => "ja".to_string(),
        "zh" | "chinese" => "zh".to_string(),
        "ko" | "korean" => "ko".to_string(),
        "ru" | "russian" => "ru".to_string(),
        _ => "it".to_string(),
    }
}

fn default_voice_for_engine(engine: &str, lang: &str) -> &'static str {
    if engine == AUDIO_ENGINE_KOKORO_TTS {
        match lang {
            "en" => "af_heart",
            "es" => "ef_dora",
            "fr" => "ff_siwis",
            "pt" => "pf_dora",
            "ja" => "jf_alpha",
            "zh" => "zf_xiaobei",
            _ => "if_sara",
        }
    } else {
        "Serena"
    }
}

fn voice_palette_for_engine(engine: &str, lang: &str) -> &'static [&'static str] {
    if engine == AUDIO_ENGINE_KOKORO_TTS {
        match lang {
            "en" => &["af_heart", "am_adam", "af_bella", "am_michael"],
            "es" => &["em_alex", "ef_dora"],
            "fr" => &["ff_siwis"],
            "pt" => &["pm_alex", "pf_dora"],
            "ja" => &["jm_kumo", "jf_alpha"],
            "zh" => &["zm_yunjian", "zf_xiaobei"],
            _ => &["im_nicola", "if_sara"],
        }
    } else {
        QWEN3_CUSTOM_VOICES
    }
}

fn normalize_voice_for_engine(engine: &str, raw: &str) -> String {
    let trimmed = raw.trim();
    if engine == AUDIO_ENGINE_QWEN3_TTS {
        for &v in QWEN3_CUSTOM_VOICES {
            if v.eq_ignore_ascii_case(trimmed) {
                return v.to_string();
            }
        }
        "Serena".to_string()
    } else {
        trimmed.to_lowercase()
    }
}

fn is_known_voice_token(engine: &str, token: &str) -> bool {
    let t = token.trim();
    if engine == AUDIO_ENGINE_QWEN3_TTS {
        QWEN3_CUSTOM_VOICES.iter().any(|v| v.eq_ignore_ascii_case(t))
    } else {
        let low = t.to_lowercase();
        let prefixes = [
            "af_", "am_", "bf_", "bm_", "ef_", "em_", "ff_", "hf_", "hm_", "if_", "im_", "jf_",
            "jm_", "pf_", "pm_", "zf_", "zm_",
        ];
        prefixes.iter().any(|p| low.starts_with(p)) && low.len() > 3
    }
}

fn is_plausible_speaker_label(label: &str) -> bool {
    let t = label.trim();
    if t.is_empty() || t.len() > 32 {
        return false;
    }
    let words: Vec<&str> = t.split_whitespace().collect();
    if words.is_empty() || words.len() > 3 {
        return false;
    }
    if t.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    !matches!(t.to_lowercase().as_str(), "http" | "https" | "ftp" | "note" | "nota")
        && t.chars()
            .all(|c| c.is_alphanumeric() || c == ' ' || c == '_' || c == '-' || c == '.')
}

fn resolve_speaker_voice(
    name_map: &mut HashMap<String, String>,
    next_idx: &mut usize,
    engine: &str,
    palette: &[&str],
    name: &str,
) -> String {
    let key = name.trim().to_lowercase();
    if let Some(existing) = name_map.get(&key) {
        return existing.clone();
    }
    let chosen = if is_known_voice_token(engine, name) {
        normalize_voice_for_engine(engine, name)
    } else {
        let v = palette[*next_idx % palette.len()].to_string();
        *next_idx += 1;
        v
    };
    name_map.insert(key, chosen.clone());
    chosen
}

pub fn parse_dialogue_turns(
    script: &str,
    engine: &str,
    language: &str,
    default_voice: Option<&str>,
) -> Result<Vec<DialogueTurn>, String> {
    let trimmed = script.trim();
    if trimmed.is_empty() {
        return Err("Inserisci un testo o un copione da pronunciare.".into());
    }
    if trimmed.chars().count() > 6000 {
        return Err("Il testo/copione supera il limite di 6000 caratteri.".into());
    }

    let fallback_voice = default_voice
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|v| normalize_voice_for_engine(engine, v))
        .unwrap_or_else(|| default_voice_for_engine(engine, language).to_string());
    let palette = voice_palette_for_engine(engine, language);
    let mut name_map: HashMap<String, String> = HashMap::new();
    let mut next_idx = 0usize;

    let mut turns: Vec<DialogueTurn> = Vec::new();
    let mut saw_speaker_prefix = false;

    for raw_line in trimmed.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        if let Some(rest) = line.strip_prefix('[') {
            if let Some(close_idx) = rest.find("]:") {
                let header = rest[..close_idx].trim();
                let body = rest[close_idx + 2..].trim();
                if !body.is_empty() {
                    saw_speaker_prefix = true;
                    let parts: Vec<&str> = header
                        .split('|')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .collect();
                    let (speaker, instruct) = match parts.as_slice() {
                        [only] => (
                            resolve_speaker_voice(&mut name_map, &mut next_idx, engine, palette, only),
                            None,
                        ),
                        [first, second] => {
                            if is_known_voice_token(engine, first) {
                                (
                                    normalize_voice_for_engine(engine, first),
                                    Some((*second).to_string()),
                                )
                            } else if is_known_voice_token(engine, second) {
                                let v = normalize_voice_for_engine(engine, second);
                                name_map.insert(first.to_lowercase(), v.clone());
                                (v, None)
                            } else {
                                (
                                    resolve_speaker_voice(
                                        &mut name_map,
                                        &mut next_idx,
                                        engine,
                                        palette,
                                        first,
                                    ),
                                    Some((*second).to_string()),
                                )
                            }
                        }
                        [name, voice, inst, ..] => {
                            let v = if is_known_voice_token(engine, voice) {
                                normalize_voice_for_engine(engine, voice)
                            } else {
                                resolve_speaker_voice(
                                    &mut name_map,
                                    &mut next_idx,
                                    engine,
                                    palette,
                                    voice,
                                )
                            };
                            name_map.insert(name.to_lowercase(), v.clone());
                            (v, Some((*inst).to_string()))
                        }
                        [] => (fallback_voice.clone(), None),
                    };
                    turns.push(DialogueTurn {
                        speaker,
                        instruct: instruct.filter(|_| engine == AUDIO_ENGINE_QWEN3_TTS),
                        text: body.to_string(),
                    });
                    continue;
                }
            }
        }

        if let Some(colon_idx) = line.find(':') {
            if colon_idx > 0 && colon_idx <= 32 {
                let label = line[..colon_idx].trim();
                let body = line[colon_idx + 1..].trim();
                if is_plausible_speaker_label(label) && !body.is_empty() {
                    saw_speaker_prefix = true;
                    let speaker =
                        resolve_speaker_voice(&mut name_map, &mut next_idx, engine, palette, label);
                    turns.push(DialogueTurn {
                        speaker,
                        instruct: None,
                        text: body.to_string(),
                    });
                    continue;
                }
            }
        }

        if let Some(last) = turns.last_mut().filter(|_| !saw_speaker_prefix) {
            last.text.push(' ');
            last.text.push_str(line);
        } else {
            let speaker = turns
                .last()
                .map(|t| t.speaker.clone())
                .unwrap_or_else(|| fallback_voice.clone());
            turns.push(DialogueTurn {
                speaker,
                instruct: None,
                text: line.to_string(),
            });
        }
    }

    if turns.is_empty() {
        return Err("Nessuna battuta valida trovata nel testo.".into());
    }
    if turns.len() > 40 {
        return Err("Il dialogo supera il limite massimo di 40 battute per job.".into());
    }
    Ok(turns)
}

fn qwen3_language_name(lang: &str) -> &'static str {
    match lang {
        "en" => "English",
        "es" => "Spanish",
        "fr" => "French",
        "de" => "German",
        "pt" => "Portuguese",
        "ja" => "Japanese",
        "zh" => "Chinese",
        "ko" => "Korean",
        "ru" => "Russian",
        _ => "Italian",
    }
}

fn kokoro_language_for_voice(voice_id: &str, fallback_lang: &str) -> String {
    let low = voice_id.to_lowercase();
    if low.starts_with("if_") || low.starts_with("im_") {
        "it".into()
    } else if low.starts_with("af_") || low.starts_with("am_") {
        "en-us".into()
    } else if low.starts_with("bf_") || low.starts_with("bm_") {
        "en-gb".into()
    } else if low.starts_with("ef_") || low.starts_with("em_") {
        "es".into()
    } else if low.starts_with("ff_") {
        "fr".into()
    } else if low.starts_with("pf_") || low.starts_with("pm_") {
        "pt-br".into()
    } else if low.starts_with("jf_") || low.starts_with("jm_") {
        "ja".into()
    } else if low.starts_with("zf_") || low.starts_with("zm_") {
        "zh".into()
    } else {
        fallback_lang.to_string()
    }
}

pub fn build_tts_request_sequence_json(
    engine: &str,
    turns: &[DialogueTurn],
    language: &str,
    base_seed: i64,
) -> serde_json::Value {
    let requests: Vec<serde_json::Value> = turns
        .iter()
        .enumerate()
        .map(|(idx, turn)| {
            let turn_seed = if base_seed < 0 {
                1000 + idx as i64
            } else {
                base_seed.saturating_add(idx as i64)
            };
            if engine == AUDIO_ENGINE_KOKORO_TTS {
                serde_json::json!({
                    "id": format!("turn_{idx:03}"),
                    "text": turn.text,
                    "language": kokoro_language_for_voice(&turn.speaker, language),
                    "voice_id": turn.speaker,
                    "seed": turn_seed,
                })
            } else {
                let mut obj = serde_json::Map::new();
                obj.insert("id".into(), serde_json::json!(format!("turn_{idx:03}")));
                obj.insert("text".into(), serde_json::json!(turn.text));
                obj.insert(
                    "language".into(),
                    serde_json::json!(qwen3_language_name(language)),
                );
                obj.insert(
                    "speaker".into(),
                    serde_json::json!(normalize_voice_for_engine(AUDIO_ENGINE_QWEN3_TTS, &turn.speaker)),
                );
                if let Some(ref inst) = turn.instruct {
                    let trimmed = inst.trim();
                    if !trimmed.is_empty() {
                        obj.insert("instruct".into(), serde_json::json!(trimmed));
                    }
                }
                obj.insert("seed".into(), serde_json::json!(turn_seed));
                serde_json::Value::Object(obj)
            }
        })
        .collect();
    serde_json::json!({ "requests": requests })
}

async fn stitch_audio_turns_with_ffmpeg(
    ffmpeg_bin: &str,
    turn_paths: &[PathBuf],
    pause_ms: u32,
    out_wav: &Path,
) -> Result<(), String> {
    let mut args: Vec<String> = vec!["-y".into()];
    for p in turn_paths {
        args.extend(["-i".into(), p.to_string_lossy().into_owned()]);
    }

    let n = turn_paths.len();
    let pad_secs = format!("{:.3}", f64::from(pause_ms.min(2000)) / 1000.0);
    let mut filter = String::new();
    let mut concat_inputs = String::new();
    for idx in 0..n {
        if pause_ms > 0 && idx + 1 < n {
            filter.push_str(&format!("[{idx}:a]apad=pad_dur={pad_secs}[a{idx}];"));
        } else {
            filter.push_str(&format!("[{idx}:a]acopy[a{idx}];"));
        }
        concat_inputs.push_str(&format!("[a{idx}]"));
    }
    filter.push_str(&format!("{concat_inputs}concat=n={n}:v=0:a=1[outa]"));

    args.extend([
        "-filter_complex".into(),
        filter,
        "-map".into(),
        "[outa]".into(),
        "-c:a".into(),
        "pcm_s16le".into(),
        out_wav.to_string_lossy().into_owned(),
    ]);

    let out = Command::new(ffmpeg_bin)
        .args(&args)
        .output()
        .await
        .map_err(|e| format!("Avvio ffmpeg cucitura dialogo fallito: {e}"))?;

    if !out.status.success() || !out_wav.is_file() {
        return Err(format!(
            "Cucitura dialogo audio ffmpeg fallita: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_video_sd_args(
    dit_path: &Path,
    t5_path: &Path,
    vae_path: &Path,
    init_image: Option<&Path>,
    job: &JobRecord,
    frames: u32,
    fps: u32,
    seed: i64,
    extra_args: &[String],
    out_avi: &Path,
) -> Vec<String> {
    let mut a = vec![
        "-M".into(),
        "vid_gen".into(),
        "--diffusion-model".into(),
        dit_path.to_string_lossy().into_owned(),
        "--t5xxl".into(),
        t5_path.to_string_lossy().into_owned(),
        "--vae".into(),
        vae_path.to_string_lossy().into_owned(),
    ];
    if let Some(img) = init_image {
        a.push("-i".into());
        a.push(img.to_string_lossy().into_owned());
    }
    a.extend([
        "-W".into(),
        job.width.to_string(),
        "-H".into(),
        job.height.to_string(),
        "--video-frames".into(),
        frames.to_string(),
        "--fps".into(),
        fps.to_string(),
        "--steps".into(),
        job.steps.to_string(),
        "--cfg-scale".into(),
        format!("{:.2}", job.cfg_scale),
        "--sampling-method".into(),
        "euler".into(),
        "--seed".into(),
        seed.to_string(),
        "-p".into(),
        job.styled_prompt.clone(),
    ]);
    let neg = if job.styled_negative.is_empty() {
        "blurry, low quality, static, distorted, artifacts".to_string()
    } else {
        job.styled_negative.clone()
    };
    a.push("-n".into());
    a.push(neg);
    a.extend(extra_args.iter().cloned());
    a.extend([
        "-o".into(),
        out_avi.to_string_lossy().into_owned(),
        "-v".into(),
    ]);
    a
}

fn flag_value<'a>(extra_args: &'a [String], flag: &str) -> Option<&'a str> {
    extra_args
        .windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].as_str())
}

fn dgl_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' | '\r' | '\t' => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn build_video_dgl_args(dgl_script: &Path, extra_args: &[String]) -> Vec<String> {
    let mut a = vec!["-M".into(), "dgl".into()];
    if extra_args.iter().any(|x| x == "--offload-to-cpu") {
        a.push("--offload-to-cpu".into());
        a.push("--max-ram".into());
        a.push("8".into());
    }
    a.push("--script".into());
    a.push(dgl_script.to_string_lossy().into_owned());
    a
}

#[allow(clippy::too_many_arguments)]
fn render_vace_i2v_dgl(
    dit_path: &Path,
    t5_path: &Path,
    vae_path: &Path,
    init_img: &Path,
    job: &JobRecord,
    frames: u32,
    fps: u32,
    seed: i64,
    extra_args: &[String],
    out_avi: &Path,
) -> String {
    let flash = match flag_value(extra_args, "--flash-attn") {
        Some("off") => "off",
        Some("on") => "on",
        _ => "auto",
    };
    let conv = match flag_value(extra_args, "--conv-direct") {
        Some("off") => "off",
        Some("on") => "on",
        _ => "auto",
    };
    let te_backend = if flag_value(extra_args, "--params-backend")
        .is_some_and(|v| v.contains("disk"))
    {
        "disk"
    } else {
        "cpu"
    };
    let rng = match flag_value(extra_args, "--rng") {
        Some("cpu") => "cpu",
        _ => "cuda",
    };
    let flow_shift = flag_value(extra_args, "--flow-shift")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(8.0);
    let tiling = if extra_args.iter().any(|x| x == "--vae-tiling") {
        "true"
    } else {
        "false"
    };
    let neg_raw = if job.styled_negative.is_empty() {
        "blurry, low quality, static, distorted, artifacts"
    } else {
        &job.styled_negative
    };

    let dit_q = dgl_quote(&dit_path.to_string_lossy());
    let t5_q = dgl_quote(&t5_path.to_string_lossy());
    let vae_q = dgl_quote(&vae_path.to_string_lossy());
    let init_q = dgl_quote(&init_img.to_string_lossy());
    let pos_q = dgl_quote(&job.styled_prompt);
    let neg_q = dgl_quote(neg_raw);
    let out_q = dgl_quote(&out_avi.to_string_lossy());

    format!(
        r#"fn fit_canvas(input, width, height, mode) {{
    shape = tensor::shape(input)
    crop_width = math::min(shape[1], math::floor(shape[2] * width / height))
    crop_height = math::min(shape[2], math::floor(shape[1] * height / width))
    start = [math::floor((shape[1] - crop_width) / 2), math::floor((shape[2] - crop_height) / 2)]
    cropped = tensor::crop(input, axes = [1, 2], start = start, size = [crop_width, crop_height])
    return tensor::interpolate(cropped, size = [width, height], axes = [1, 2], mode = mode)
}}

fn main() {{
    model = load_dit({dit_q}, family = "wan2", flash_attn_mode = "{flash}", conv_direct_mode = "{conv}")
    text = load_text_encoder({t5_q}, family = "wan2", params_backend = "{te_backend}", flash_attn_mode = "{flash}", conv_direct_mode = "{conv}")
    vae = load_vae({vae_q}, family = "wan2", flash_attn_mode = "{flash}", conv_direct_mode = "{conv}")
    encode_rng = make_rng("{rng}", seed = {seed})
    first_img = image::load({init_q})
    first_frame_pixels = tensor::unsqueeze(image::to_f32(fit_canvas(first_img, {w}, {h}, mode = "nearest"), channels = 3), axis = 2)
    control_blank = tensor::full([{w}, {h}, {frames}, 3, 1], 0.5)
    inactive_pixels = tensor::replace_slice(control_blank, first_frame_pixels, axis = 2, start = 0)
    tile_cfg = tiling(enabled = {tiling})
    inactive = vae_to_dit_latents(vae, vae_encode(vae, inactive_pixels, rng = encode_rng, tiling = tile_cfg))
    reactive = vae_to_dit_latents(vae, vae_encode(vae, control_blank, rng = encode_rng, tiling = tile_cfg))
    vace_shape = tensor::shape(inactive)
    vace_channels = math::floor({w} / vace_shape[0]) * math::floor({h} / vace_shape[1])
    mask_keep = tensor::zeros([vace_shape[0], vace_shape[1], 1, vace_channels, 1])
    mask_gen = tensor::full([vace_shape[0], vace_shape[1], vace_shape[2] - 1, vace_channels, 1], 1)
    vace_mask = tensor::concat([mask_keep, mask_gen], axis = 2)
    vace_context = tensor::concat([inactive, reactive, vace_mask], axis = 3)
    base = tensor::zeros(latent_shape(vae, width = {w}, height = {h}, frames = {frames}))
    positive_text = encode_prompt(text, {pos_q}, width = {w}, height = {h})
    negative_text = encode_prompt(text, {neg_q}, width = {w}, height = {h})
    pos = predictor(model, positive_text, vace_context = vace_context, vace_strength = 1.0)
    neg = predictor(model, negative_text, vace_context = vace_context, vace_strength = 1.0)
    guided = cfg(pos, neg, scale = {cfg:.2})
    sigmas = make_sigmas(guided, latent = base, steps = {steps}, scheduler = "discrete", flow_shift = {flow_shift:.2})
    start = add_noise(guided, base, tensor::randn_like(base, rng = encode_rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = "euler", rng = encode_rng)
    output_frames = vae_decode(vae, dit_to_vae_latents(vae, latent), tiling = tile_cfg)
    video::save({out_q}, video = {{frames = output_frames, fps_num = {fps}, fps_den = 1}})
    return {{video = {{frames = output_frames, fps_num = {fps}, fps_den = 1}}}}
}}
"#,
        w = job.width,
        h = job.height,
        steps = job.steps,
        cfg = job.cfg_scale,
    )
}

async fn extract_video_frame(
    ffmpeg_bin: &str,
    video_path: &Path,
    frame_idx: u32,
    out_png: &Path,
) -> Result<(), String> {
    let select_expr = format!("select=eq(n\\,{frame_idx})");
    let out = Command::new(ffmpeg_bin)
        .args([
            "-y",
            "-i",
            &video_path.to_string_lossy(),
            "-vf",
            &select_expr,
            "-vframes",
            "1",
            &out_png.to_string_lossy(),
        ])
        .output()
        .await
        .map_err(|e| format!("Avvio ffmpeg estrazione frame fallito: {e}"))?;

    if !out.status.success() || !out_png.is_file() {
        return Err(format!(
            "Estrazione frame {frame_idx} fallita: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}

async fn stitch_video_segments(
    ffmpeg_bin: &str,
    seg_avis: &[PathBuf],
    mp4_path: &Path,
) -> Result<(), String> {
    let mut args: Vec<String> = vec!["-y".into()];
    if seg_avis.len() == 1 {
        args.extend(["-i".into(), seg_avis[0].to_string_lossy().into_owned()]);
    } else {
        for seg in seg_avis {
            args.extend(["-i".into(), seg.to_string_lossy().into_owned()]);
        }
        let mut filters = String::new();
        let mut concat_inputs = String::new();
        for idx in 0..seg_avis.len() {
            if idx == 0 {
                filters.push_str("[0:v]setpts=PTS-STARTPTS[v0];");
            } else {
                filters.push_str(&format!(
                    "[{idx}:v]trim=start_frame=1,setpts=PTS-STARTPTS[v{idx}];"
                ));
            }
            concat_inputs.push_str(&format!("[v{idx}]"));
        }
        filters.push_str(&format!(
            "{concat_inputs}concat=n={}:v=1:a=0[outv]",
            seg_avis.len()
        ));
        args.extend([
            "-filter_complex".into(),
            filters,
            "-map".into(),
            "[outv]".into(),
        ]);
    }

    args.extend([
        "-c:v".into(),
        "libx264".into(),
        "-pix_fmt".into(),
        "yuv420p".into(),
        "-crf".into(),
        "18".into(),
        "-movflags".into(),
        "+faststart".into(),
        mp4_path.to_string_lossy().into_owned(),
    ]);

    let out = Command::new(ffmpeg_bin)
        .args(&args)
        .output()
        .await
        .map_err(|e| format!("Avvio ffmpeg MP4 fallito: {e}"))?;

    if !out.status.success() || !mp4_path.is_file() {
        return Err(format!(
            "Conversione/cucitura MP4 fallita: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}

async fn cleanup_paths(paths: &[PathBuf]) {
    for p in paths {
        let _ = tokio::fs::remove_file(p).await;
    }
}

enum JobExecError {
    Cancelled,
    Failed(String),
}

async fn stream_pipe<R: AsyncRead + Unpin>(mut reader: R, tx: mpsc::UnboundedSender<String>) {
    let mut buf = [0u8; 2048];
    let mut acc = Vec::new();
    while let Ok(n) = reader.read(&mut buf).await {
        if n == 0 {
            break;
        }
        for &b in &buf[..n] {
            if b == b'\n' || b == b'\r' {
                if !acc.is_empty() {
                    let s = strip_ansi(&String::from_utf8_lossy(&acc));
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        let _ = tx.send(trimmed.to_string());
                    }
                    acc.clear();
                }
            } else if acc.len() < 4096 {
                acc.push(b);
            }
        }
    }
    if !acc.is_empty() {
        let s = strip_ansi(&String::from_utf8_lossy(&acc));
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            let _ = tx.send(trimmed.to_string());
        }
    }
}

fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for nc in chars.by_ref() {
                    if nc.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn parse_sd_cli_progress(
    line: &str,
    stage: ProgressStage,
) -> (ProgressStage, Option<u8>, Option<String>) {
    if line.contains("computing condition graph") || line.contains("conditioning cache") {
        return (
            ProgressStage::Conditioning,
            Some(16),
            Some("Encoding prompt".to_string()),
        );
    }
    if line.contains("sampling started:") {
        return (
            ProgressStage::Sampling,
            Some(20),
            Some("Sampling in corso...".to_string()),
        );
    }
    if line.contains("sampling completed") {
        return (
            ProgressStage::VaeDecode,
            Some(85),
            Some("Preparazione VAE decode".to_string()),
        );
    }
    if line.contains("VAE decode") || line.contains("processing ") && line.contains("tiles") {
        return (
            ProgressStage::VaeDecode,
            Some(87),
            Some("Decodifica VAE".to_string()),
        );
    }
    if line.contains("computing vae decode graph completed") {
        return (
            ProgressStage::VaeDecode,
            Some(95),
            Some("Salvataggio output".to_string()),
        );
    }
    if line.contains("save result") {
        return (
            ProgressStage::VaeDecode,
            Some(96),
            Some("Scrittura file".to_string()),
        );
    }

    if let Some((cur, total)) = extract_progress_fraction(line) {
        if let Some(sampling_ratio) = (cur * 64).checked_div(total) {
            let eta = extract_eta(line);
            match stage {
                ProgressStage::Sampling => {
                    let pct = 20 + sampling_ratio.min(64) as u8;
                    let phase = match eta {
                        Some(e) => format!("Sampling step {cur}/{total} (ETA {e})"),
                        None => format!("Sampling step {cur}/{total}"),
                    };
                    return (stage, Some(pct), Some(phase));
                }
                ProgressStage::VaeDecode => {
                    let pct = 86 + ((cur * 9).checked_div(total).unwrap_or(0)).min(9) as u8;
                    return (
                        stage,
                        Some(pct),
                        Some(format!("Decodifica VAE {cur}/{total}")),
                    );
                }
                ProgressStage::Loading | ProgressStage::Conditioning => {
                    let pct = 6 + ((cur * 9).checked_div(total).unwrap_or(0)).min(9) as u8;
                    return (
                        ProgressStage::Loading,
                        Some(pct),
                        Some(format!("Caricamento tensori {cur}/{total}")),
                    );
                }
            }
        }
    }

    (stage, None, None)
}

fn extract_progress_fraction(line: &str) -> Option<(u64, u64)> {
    if !line.contains('|') {
        return None;
    }
    let after_bar = line.rsplit('|').next()?;
    let token = after_bar.split_whitespace().next()?;
    let (a, b) = token.split_once('/')?;
    let cur = a.parse::<u64>().ok()?;
    let total = b.parse::<u64>().ok()?;
    Some((cur, total))
}

fn extract_eta(line: &str) -> Option<&str> {
    let idx = line.find("ETA ")?;
    let rest = &line[idx + 4..];
    rest.split_whitespace().next()
}

/// Sends SIGTERM and waits up to 5 seconds before escalating to SIGKILL so `gpu-broker`
/// can clean up `sd-cli` and restore any resident service cleanly on cancel.
async fn terminate_child_gracefully(child: &mut tokio::process::Child) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        let _ = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status()
            .await;
        if tokio::time::timeout(std::time::Duration::from_secs(5), child.wait())
            .await
            .is_ok()
        {
            return;
        }
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

/// Verifies there is enough free VRAM on the GPU before spawning `sd-cli` (used when no gpu-broker is configured).
pub fn check_vram_headroom(vram_total_mib: u64, vram_free_mib: u64) -> Result<(), String> {
    if vram_total_mib > 0 && vram_free_mib < 4000 {
        return Err(format!(
            "GPU occupata da un altro processo (VRAM libera: {} MiB su {} MiB). Attendi che il servizio attivo liberi la GPU e riprova.",
            vram_free_mib, vram_total_mib
        ));
    }
    Ok(())
}

pub fn detect_image_ext(bytes: &[u8]) -> Option<(&'static str, &'static str)> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(("png", "image/png"))
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some(("jpg", "image/jpeg"))
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some(("webp", "image/webp"))
    } else {
        None
    }
}

pub fn detect_audio_ext(bytes: &[u8], filename_hint: Option<&str>) -> Option<(&'static str, &'static str)> {
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return Some(("wav", "audio/wav"));
    }
    if bytes.starts_with(b"ID3")
        || (bytes.len() >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0)
    {
        return Some(("mp3", "audio/mpeg"));
    }
    if bytes.starts_with(b"OggS") {
        return Some(("ogg", "audio/ogg"));
    }
    if bytes.starts_with(b"fLaC") {
        return Some(("flac", "audio/flac"));
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        return Some(("m4a", "audio/mp4"));
    }
    if let Some(ext) = filename_hint.and_then(|n| n.rsplit_once('.').map(|(_, e)| e)) {
        match ext.to_ascii_lowercase().as_str() {
            "wav" => return Some(("wav", "audio/wav")),
            "mp3" => return Some(("mp3", "audio/mpeg")),
            "ogg" | "opus" => return Some(("ogg", "audio/ogg")),
            "flac" => return Some(("flac", "audio/flac")),
            "m4a" | "aac" => return Some(("m4a", "audio/mp4")),
            _ => {}
        }
    }
    None
}

pub fn build_talkinghead_cli_args(
    engine: &str,
    model_path: &Path,
    audio_path: &Path,
    portrait_path: &Path,
    out_dir: &Path,
    threads: usize,
    backend: &str,
) -> Vec<String> {
    let is_ditto = engine == VIDEO_ENGINE_DITTO;
    let family = if is_ditto { "ditto" } else { "talkinghead" };
    let mut args = vec![
        "--family".into(),
        family.into(),
        "--task".into(),
        "gen".into(),
        "--backend".into(),
        backend.into(),
        "--threads".into(),
        threads.to_string(),
        "--model".into(),
        model_path.to_string_lossy().into_owned(),
    ];
    if is_ditto {
        args.extend([
            "--session-option".into(),
            "ditto.exec_plan={\"renderer\":{\"impl\":\"cudnn\"}}".into(),
        ]);
    }
    args.extend([
        "--audio".into(),
        audio_path.to_string_lossy().into_owned(),
        "--request-option".into(),
        format!("reference_image_file={}", portrait_path.to_string_lossy()),
        "--out-dir".into(),
        out_dir.to_string_lossy().into_owned(),
        "--log".into(),
    ]);
    args
}

pub fn build_audio_cli_envs(audio_cli: &Path) -> Vec<(String, String)> {
    let mut found_cudnn_lib = None;
    let mut cur = audio_cli.parent();
    for _ in 0..4 {
        let Some(dir) = cur else {
            break;
        };
        let candidate = dir.join("cudnn").join("lib");
        if candidate.is_dir() {
            found_cudnn_lib = Some(candidate);
            break;
        }
        cur = dir.parent();
    }
    let Some(cudnn_lib) = found_cudnn_lib else {
        return Vec::new();
    };
    let cudnn_str = cudnn_lib.to_string_lossy().into_owned();
    let combined = match std::env::var("LD_LIBRARY_PATH") {
        Ok(existing) if !existing.trim().is_empty() => format!("{cudnn_str}:{existing}"),
        _ => cudnn_str,
    };
    vec![("LD_LIBRARY_PATH".to_string(), combined)]
}

pub fn parse_talkinghead_rgb_output(line: &str) -> Option<(u32, u32, u32)> {
    let marker = "RGB output:";
    let idx = line.find(marker)?;
    let rest = line[idx + marker.len()..].trim();
    let (dims_part, fps_part) = rest.split_once(',')?;
    let (w_str, h_str) = dims_part.trim().split_once('x')?;
    let w = w_str.trim().parse::<u32>().ok()?;
    let h = h_str.trim().parse::<u32>().ok()?;
    let fps_token = fps_part.split_whitespace().next()?;
    let fps = fps_token.parse::<u32>().ok()?;
    if w == 0 || h == 0 || fps == 0 {
        return None;
    }
    Some((w, h, fps))
}

pub fn decode_hex(hex: &str) -> Result<Vec<u8>, String> {
    let bytes = hex.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return Err("Payload esadecimale di lunghezza dispari.".into());
    }
    let hex_val = |b: u8| -> Result<u8, String> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(format!("Carattere esadecimale non valido: {}", b as char)),
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = hex_val(pair[0])?;
        let lo = hex_val(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

async fn normalize_audio_to_wav(ffmpeg_bin: &str, src: &Path, dst_wav: &Path) -> Result<(), String> {
    let out = Command::new(ffmpeg_bin)
        .args([
            "-y",
            "-i",
            &src.to_string_lossy(),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "24000",
            "-c:a",
            "pcm_s16le",
            &dst_wav.to_string_lossy(),
        ])
        .output()
        .await
        .map_err(|e| format!("Avvio ffmpeg normalizzazione audio fallito: {e}"))?;
    if !out.status.success() || !dst_wav.is_file() {
        return Err(format!(
            "Normalizzazione WAV fallita: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}

async fn convert_to_png(ffmpeg_bin: &str, src: &Path, dst_png: &Path) -> Result<(), String> {
    let out = Command::new(ffmpeg_bin)
        .args([
            "-y",
            "-i",
            &src.to_string_lossy(),
            "-frames:v",
            "1",
            &dst_png.to_string_lossy(),
        ])
        .output()
        .await
        .map_err(|e| format!("Avvio ffmpeg conversione ritratto fallito: {e}"))?;
    if !out.status.success() || !dst_png.is_file() {
        return Err(format!(
            "Conversione ritratto in PNG fallita: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}

fn collect_sorted_artifacts(dir: &Path, ext: &str) -> Result<Vec<PathBuf>, String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("Lettura directory frame fallita: {e}"))?;
    let mut items: Vec<(usize, PathBuf)> = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("Errore lettura file frame: {e}"))?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some(ext) {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some((_, idx_str)) = stem.rsplit_once('_') else {
            continue;
        };
        if let Ok(idx) = idx_str.parse::<usize>() {
            items.push((idx, path));
        }
    }
    items.sort_by_key(|(idx, _)| *idx);
    Ok(items.into_iter().map(|(_, p)| p).collect())
}

#[derive(Deserialize)]
struct VideoArtifactMeta {
    width: serde_json::Value,
    height: serde_json::Value,
    fps: serde_json::Value,
    frames: serde_json::Value,
    format: String,
}

#[derive(Deserialize)]
struct VideoArtifactFile {
    meta: VideoArtifactMeta,
    payload_hex: String,
}

fn parse_json_u32(val: &serde_json::Value) -> Option<u32> {
    val.as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .or_else(|| val.as_str().and_then(|s| s.trim().parse::<u32>().ok()))
}

async fn encode_talkinghead_frames_to_mp4(
    ffmpeg_bin: &str,
    frames_dir: &Path,
    audio_wav: &Path,
    out_mp4: &Path,
    logged_w: u32,
    logged_h: u32,
    logged_fps: u32,
) -> Result<(u32, u32, u32), String> {
    let json_files = collect_sorted_artifacts(frames_dir, "json")?;
    let rgb_files = if json_files.is_empty() {
        collect_sorted_artifacts(frames_dir, "rgb")?
    } else {
        Vec::new()
    };

    if json_files.is_empty() && rgb_files.is_empty() {
        return Err("Nessun frame video generato in output.".into());
    }

    let (width, height, fps) = if let Some(first_json) = json_files.first() {
        let raw = tokio::fs::read_to_string(first_json)
            .await
            .map_err(|e| format!("Lettura primo artifact JSON fallita: {e}"))?;
        let parsed: VideoArtifactFile = serde_json::from_str(&raw)
            .map_err(|e| format!("Parsing artifact JSON DITTO fallito: {e}"))?;
        if parsed.meta.format != "rgb24" {
            return Err(format!("Formato artifact non supportato: {}", parsed.meta.format));
        }
        let w = parse_json_u32(&parsed.meta.width)
            .ok_or_else(|| "Larghezza frame mancante nel JSON.".to_string())?;
        let h = parse_json_u32(&parsed.meta.height)
            .ok_or_else(|| "Altezza frame mancante nel JSON.".to_string())?;
        let f = parse_json_u32(&parsed.meta.fps).unwrap_or(25).max(1);
        (w, h, f)
    } else {
        if logged_w == 0 || logged_h == 0 {
            return Err("Dimensioni output RGB24 non rilevate nei log di TalkingHead.".into());
        }
        (logged_w, logged_h, logged_fps.max(1))
    };

    let video_size = format!("{width}x{height}");
    let fps_str = fps.to_string();
    let mut child = Command::new(ffmpeg_bin)
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            &video_size,
            "-framerate",
            &fps_str,
            "-i",
            "pipe:0",
            "-i",
            &audio_wav.to_string_lossy(),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            &out_mp4.to_string_lossy(),
        ])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Avvio ffmpeg encoding Talking Head fallito: {e}"))?;

    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "Impossibile aprire stdin di ffmpeg.".to_string())?;

    let stream_res: Result<(), String> = if !json_files.is_empty() {
        async {
            for file in &json_files {
                let raw = tokio::fs::read_to_string(file)
                    .await
                    .map_err(|e| format!("Lettura artifact {:?} fallita: {e}", file))?;
                let parsed: VideoArtifactFile = serde_json::from_str(&raw)
                    .map_err(|e| format!("Parsing JSON {:?} fallito: {e}", file))?;
                let frame_count = parse_json_u32(&parsed.meta.frames).unwrap_or(1) as usize;
                let payload = decode_hex(&parsed.payload_hex)?;
                let expected = (width as usize) * (height as usize) * frame_count * 3;
                if payload.len() != expected {
                    return Err(format!(
                        "Dimensione frame JSON incoerente ({} byte vs {expected} attesi).",
                        payload.len()
                    ));
                }
                stdin
                    .write_all(&payload)
                    .await
                    .map_err(|e| format!("Scrittura frame su ffmpeg stdin fallita: {e}"))?;
            }
            Ok(())
        }
        .await
    } else {
        let expected = (width as usize) * (height as usize) * 3;
        async {
            for file in &rgb_files {
                let payload = tokio::fs::read(file)
                    .await
                    .map_err(|e| format!("Lettura frame RGB {:?} fallita: {e}", file))?;
                if payload.len() != expected {
                    return Err(format!(
                        "Dimensione frame RGB incoerente ({} byte vs {expected} attesi).",
                        payload.len()
                    ));
                }
                stdin
                    .write_all(&payload)
                    .await
                    .map_err(|e| format!("Scrittura frame su ffmpeg stdin fallita: {e}"))?;
            }
            Ok(())
        }
        .await
    };

    drop(stdin);
    let out = child
        .wait_with_output()
        .await
        .map_err(|e| format!("Attesa termine ffmpeg fallita: {e}"))?;

    stream_res?;
    if !out.status.success() || !out_mp4.is_file() {
        return Err(format!(
            "Codifica MP4 Talking Head fallita: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok((width, height, fps))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_img_req(w: u32, h: u32, cfg: f32) -> JobRequest {
        JobRequest {
            mode: JobMode::Image,
            prompt: "a portrait".into(),
            negative_prompt: "".into(),
            style_id: "photoreal".into(),
            width: Some(w),
            height: Some(h),
            steps: Some(6),
            cfg_scale: Some(cfg),
            seed: Some(42),
            video_frames: None,
            fps: None,
            duration_secs: None,
            init_job_id: None,
            checkpoint: None,
            loras: Vec::new(),
            init_upload_id: None,
            strength: None,
            video_engine: None,
            audio_engine: None,
            lyrics: None,
            tts_voice: None,
            tts_language: None,
            tts_pause_ms: None,
            audio_job_id: None,
            audio_upload_id: None,
        }
    }

    #[test]
    fn computes_multi_segment_video_plans() {
        assert_eq!(compute_video_plan(Some(2), None).unwrap(), (1, 33, 33));
        assert_eq!(compute_video_plan(Some(2), Some(25)).unwrap(), (1, 25, 25));
        assert_eq!(compute_video_plan(Some(6), None).unwrap(), (3, 33, 97));
        assert_eq!(compute_video_plan(Some(10), None).unwrap(), (5, 33, 161));
        assert_eq!(compute_video_plan(Some(20), None).unwrap(), (10, 33, 321));
        assert_eq!(compute_video_plan(None, None).unwrap(), (3, 33, 97));
        assert_eq!(compute_video_plan(None, Some(17)).unwrap(), (1, 17, 17));
        assert!(compute_video_plan(Some(1), None).is_err());
        assert!(compute_video_plan(Some(25), None).is_err());
    }

    #[test]
    fn wraps_command_with_gpu_broker_only_when_present() {
        let sd = Path::new("/usr/local/bin/sd-cli");
        let args = vec!["-p".into(), "cat".into()];

        let (bin, wrapped) = build_broker_command(Some(Path::new("/nonexistent/gpu")), sd, &args, 6000);
        assert_eq!(bin, sd);
        assert_eq!(wrapped, args);

        let existing = std::env::current_exe().unwrap();
        let (bin, wrapped) = build_broker_command(Some(&existing), sd, &args, 6000);
        assert_eq!(bin, existing);
        assert_eq!(
            wrapped,
            vec![
                "run",
                "--name",
                "fooocus-studio",
                "--need",
                "6000",
                "--ttl",
                "1800",
                "--",
                "/usr/local/bin/sd-cli",
                "-p",
                "cat"
            ]
        );
    }

    #[test]
    fn validates_image_and_video_bounds() {
        let ok_img = validate_request(JobRequest {
            style_id: "italian_coast".into(),
            cfg_scale: Some(1.0),
            steps: Some(4),
            ..sample_img_req(1024, 1024, 1.0)
        });
        assert!(ok_img.is_ok());

        let portrait_ok = validate_request(sample_img_req(832, 1216, 2.0)).unwrap();
        assert_eq!(portrait_ok.width, 832);
        assert_eq!(portrait_ok.height, 1216);
        assert!(portrait_ok.styled_negative.contains("extra limbs"));

        let turbo_cfg1 = validate_request(sample_img_req(512, 512, 1.0)).unwrap();
        assert!(!turbo_cfg1.styled_negative.contains("extra limbs"));

        let bad_empty = validate_request(JobRequest {
            prompt: "   ".into(),
            ..sample_img_req(832, 1216, 2.0)
        });
        assert!(bad_empty.is_err());

        for (w, h) in [(512, 320), (640, 384), (832, 480)] {
            let ok_vid = validate_request(JobRequest {
                mode: JobMode::Video,
                prompt: "an orange cat".into(),
                negative_prompt: "".into(),
                style_id: "cinematic".into(),
                width: Some(w),
                height: Some(h),
                steps: Some(15),
                cfg_scale: Some(6.0),
                seed: Some(-1),
                video_frames: None,
                fps: Some(16),
                duration_secs: Some(6),
                init_job_id: None,
                checkpoint: None,
                loras: Vec::new(),
                init_upload_id: None,
                strength: None,
                video_engine: None,
                audio_engine: None,
                lyrics: None,
                tts_voice: None,
                tts_language: None,
                tts_pause_ms: None,
                audio_job_id: None,
                audio_upload_id: None,
            });
            let v = ok_vid.unwrap_or_else(|e| panic!("failed for {w}x{h}: {e}"));
            assert_eq!(v.num_segments, Some(3));
        }

        let ok_wan22 = validate_request(JobRequest {
            mode: JobMode::Video,
            prompt: "a ginger cat walking".into(),
            negative_prompt: "".into(),
            style_id: "cinematic".into(),
            width: Some(480),
            height: Some(832),
            steps: None,
            cfg_scale: None,
            seed: Some(42),
            video_frames: None,
            fps: None,
            duration_secs: Some(2),
            init_job_id: None,
            checkpoint: None,
            loras: Vec::new(),
            init_upload_id: None,
            strength: None,
            video_engine: Some(VIDEO_ENGINE_WAN22_5B.into()),
            audio_engine: None,
            lyrics: None,
            tts_voice: None,
            tts_language: None,
            tts_pause_ms: None,
            audio_job_id: None,
            audio_upload_id: None,
        })
        .unwrap();
        assert_eq!(ok_wan22.video_engine.as_deref(), Some(VIDEO_ENGINE_WAN22_5B));
        assert_eq!(ok_wan22.steps, 20);
        assert_eq!(ok_wan22.width, 480);
        assert_eq!(ok_wan22.height, 832);

        let too_small_wan22 = validate_request(JobRequest {
            mode: JobMode::Video,
            prompt: "a ginger cat".into(),
            negative_prompt: "".into(),
            style_id: "none".into(),
            width: Some(512),
            height: Some(320),
            steps: Some(20),
            cfg_scale: Some(6.0),
            seed: Some(42),
            video_frames: Some(33),
            fps: Some(16),
            duration_secs: Some(2),
            init_job_id: None,
            checkpoint: None,
            loras: Vec::new(),
            init_upload_id: None,
            strength: None,
            video_engine: Some(VIDEO_ENGINE_WAN22_5B.into()),
            audio_engine: None,
            lyrics: None,
            tts_voice: None,
            tts_language: None,
            tts_pause_ms: None,
            audio_job_id: None,
            audio_upload_id: None,
        });
        assert!(too_small_wan22.is_err());

        let bad_frames = validate_request(JobRequest {
            mode: JobMode::Video,
            prompt: "an orange cat".into(),
            negative_prompt: "".into(),
            style_id: "none".into(),
            width: Some(640),
            height: Some(384),
            steps: Some(20),
            cfg_scale: Some(6.0),
            seed: Some(42),
            video_frames: Some(20),
            fps: Some(16),
            duration_secs: Some(2),
            init_job_id: None,
            checkpoint: None,
            loras: Vec::new(),
            init_upload_id: None,
            strength: None,
            video_engine: Some("unknown_engine".into()),
            audio_engine: None,
            lyrics: None,
            tts_voice: None,
            tts_language: None,
            tts_pause_ms: None,
            audio_job_id: None,
            audio_upload_id: None,
        });
        assert!(bad_frames.is_err());
    }

    #[test]
    fn validates_loras_checkpoints_and_uploads() {
        let ok = validate_request(JobRequest {
            checkpoint: Some("RealVisXL_V5.0_Lightning_fp16.safetensors".into()),
            loras: vec![
                LoraSelection {
                    name: "add-detail-xl".into(),
                    weight: 0.6,
                },
                LoraSelection {
                    name: "sd_xl_offset_example-lora_1.0.safetensors".into(),
                    weight: 0.3,
                },
            ],
            strength: Some(0.65),
            ..sample_img_req(832, 1216, 2.0)
        })
        .unwrap();
        assert_eq!(ok.loras[0].name, "add-detail-xl.safetensors");
        assert_eq!(ok.loras[1].name, "sd_xl_offset_example-lora_1.0.safetensors");

        assert!(validate_request(JobRequest {
            checkpoint: Some("../evil.safetensors".into()),
            ..sample_img_req(832, 1216, 2.0)
        })
        .is_err());

        assert!(validate_request(JobRequest {
            loras: vec![LoraSelection {
                name: "bad<lora:1>".into(),
                weight: 0.5,
            }],
            ..sample_img_req(832, 1216, 2.0)
        })
        .is_err());

        assert!(validate_request(JobRequest {
            init_job_id: Some(Uuid::new_v4()),
            init_upload_id: Some(Uuid::new_v4()),
            ..sample_img_req(832, 1216, 2.0)
        })
        .is_err());

        assert_eq!(detect_image_ext(b"\x89PNG\r\n\x1a\nxxxx"), Some(("png", "image/png")));
        assert_eq!(detect_image_ext(&[0xFF, 0xD8, 0xFF, 0xE0]), Some(("jpg", "image/jpeg")));
        assert_eq!(detect_image_ext(b"RIFF\x00\x00\x00\x00WEBP"), Some(("webp", "image/webp")));
        assert_eq!(detect_image_ext(b"<!DOCTYPE html>"), None);
    }

    #[test]
    fn parses_sd_cli_progress_lines() {
        let (st, pct, ph) = parse_sd_cli_progress(
            "[I] sampling started: method=euler, steps=20 --- sampling.cpp:60",
            ProgressStage::Conditioning,
        );
        assert_eq!(st, ProgressStage::Sampling);
        assert_eq!(pct, Some(20));
        assert!(ph.unwrap().contains("Sampling"));

        let (st, pct, ph) = parse_sd_cli_progress(
            "|=========================>                        | 10/20 -   6.69s/it - ETA 01:09",
            st,
        );
        assert_eq!(st, ProgressStage::Sampling);
        assert_eq!(pct, Some(52));
        assert_eq!(ph.as_deref(), Some("Sampling step 10/20 (ETA 01:09)"));

        let (st, pct, _) = parse_sd_cli_progress(
            "[V] processing 8 tiles --- tiling.cpp:179",
            st,
        );
        assert_eq!(st, ProgressStage::VaeDecode);
        assert_eq!(pct, Some(87));

        let (_, pct, ph) = parse_sd_cli_progress(
            "|=========================>                        |  4/8 -   4.64s/it - ETA 00:18",
            st,
        );
        assert_eq!(pct, Some(90));
        assert_eq!(ph.as_deref(), Some("Decodifica VAE 4/8"));
    }

    #[test]
    fn rejects_invalid_uuid_strings() {
        assert!(Uuid::parse_str("../../etc/passwd").is_err());
        assert!(Uuid::parse_str("not-a-uuid").is_err());
        assert!(Uuid::parse_str("550e8400-e29b-41d4-a716-446655440000").is_ok());
    }

    #[test]
    fn checks_vram_headroom() {
        assert!(check_vram_headroom(8192, 6500).is_ok());
        assert!(check_vram_headroom(0, 0).is_ok());
        assert!(check_vram_headroom(8192, 3500).is_err());
        let err = check_vram_headroom(8192, 122).unwrap_err();
        assert!(err.contains("GPU occupata da un altro processo"));
        assert!(err.contains("122 MiB su 8192 MiB"));
    }

    #[test]
    fn renders_valid_vace_i2v_dgl_script() {
        let job = JobRecord {
            id: Uuid::new_v4(),
            mode: JobMode::Video,
            status: JobStatus::Queued,
            prompt: "harbor \"boats\"\nline2".into(),
            negative_prompt: "".into(),
            styled_prompt: "harbor \"boats\" line2".into(),
            styled_negative: "blurry".into(),
            style_id: "italian_coast".into(),
            width: 512,
            height: 320,
            steps: 15,
            cfg_scale: 6.0,
            seed: 42,
            video_frames: Some(33),
            fps: Some(16),
            duration_secs: Some(6),
            num_segments: Some(3),
            init_job_id: Some(Uuid::new_v4()),
            checkpoint: None,
            loras: Vec::new(),
            init_upload_id: None,
            strength: None,
            video_engine: Some(VIDEO_ENGINE_WAN21.into()),
            audio_engine: None,
            lyrics: None,
            tts_voice: None,
            tts_language: None,
            tts_pause_ms: None,
            audio_job_id: None,
            audio_upload_id: None,
            model_used: "pending".into(),
            applied_flags: vec![],
            progress_pct: 0,
            phase: "In coda".into(),
            last_log: String::new(),
            error: None,
            output_file: None,
            thumb_file: None,
            created_at: Utc::now(),
            started_at: None,
            finished_at: None,
            elapsed_secs: None,
        };
        let extra = vec![
            "--offload-to-cpu".into(),
            "--params-backend".into(),
            "te=disk".into(),
            "--vae-tiling".into(),
            "--flash-attn".into(),
            "off".into(),
            "--conv-direct".into(),
            "off".into(),
            "--flow-shift".into(),
            "8.0".into(),
            "--rng".into(),
            "cpu".into(),
        ];
        let dgl = render_vace_i2v_dgl(
            Path::new("/m/vace.gguf"),
            Path::new("/m/t5.gguf"),
            Path::new("/m/vae.safetensors"),
            Path::new("/o/init.png"),
            &job,
            33,
            16,
            42,
            &extra,
            Path::new("/o/seg0.avi"),
        );
        assert!(dgl.contains("family = \"wan2\""));
        assert!(dgl.contains("params_backend = \"disk\""));
        assert!(dgl.contains("inactive_pixels = tensor::replace_slice(control_blank, first_frame_pixels, axis = 2, start = 0)"));
        assert!(dgl.contains("mask_keep = tensor::zeros([vace_shape[0], vace_shape[1], 1, vace_channels, 1])"));
        assert!(dgl.contains("vace_context = tensor::concat([inactive, reactive, vace_mask], axis = 3)"));
        assert!(dgl.contains("harbor \\\"boats\\\" line2"));
        assert!(dgl.contains("flow_shift = 8.00"));

        let args = build_video_dgl_args(Path::new("/o/seg0.dgl"), &extra);
        assert_eq!(
            args,
            vec!["-M", "dgl", "--offload-to-cpu", "--max-ram", "8", "--script", "/o/seg0.dgl"]
        );

        let w22_extra = build_wan22_extra_args(&extra);
        assert!(w22_extra.contains(&"--temporal-tiling".into()));
        assert!(w22_extra.contains(&"256x256".into()));
        assert!(w22_extra.contains(&"3.0".into()));
        assert!(!w22_extra.contains(&"8.0".into()));
        assert!(!w22_extra.contains(&"--rng".into()));

        let w22_args = build_video_sd_args(
            Path::new("/m/wan22.gguf"),
            Path::new("/m/t5.gguf"),
            Path::new("/m/vae22.safetensors"),
            Some(Path::new("/o/init.png")),
            &job,
            33,
            16,
            42,
            &w22_extra,
            Path::new("/o/seg0.avi"),
        );
        assert!(w22_args.windows(2).any(|w| w == ["-i", "/o/init.png"]));
    }

    #[test]
    fn validates_and_builds_flux3_klein_t2i_and_edit() {
        let val = validate_request(JobRequest {
            checkpoint: Some("flux3-image-klein-Q4_K.gguf".into()),
            prompt: "a studio portrait in golden hour light".into(),
            negative_prompt: String::new(),
            steps: None,
            cfg_scale: None,
            ..sample_img_req(832, 1216, 2.0)
        })
        .expect("FLUX.3 Klein request should validate");

        assert_eq!(val.steps, 16);
        assert!((val.cfg_scale - 1.0).abs() < 1e-5);
        assert!(!val.styled_negative.contains("fused fingers"));

        let val_high_cfg = validate_request(JobRequest {
            checkpoint: Some("flux3-image-klein-Q4_K.gguf".into()),
            prompt: "a studio portrait in golden hour light".into(),
            negative_prompt: String::new(),
            style_id: "none".into(),
            steps: None,
            cfg_scale: Some(2.5),
            ..sample_img_req(832, 1216, 2.5)
        })
        .expect("FLUX.3 Klein request with custom CFG should validate");
        assert!(val_high_cfg.styled_negative.is_empty());

        let job = JobRecord {
            id: Uuid::new_v4(),
            mode: JobMode::Image,
            status: JobStatus::Queued,
            prompt: val.prompt.clone(),
            negative_prompt: val.negative_prompt.clone(),
            styled_prompt: val.styled_prompt.clone(),
            styled_negative: val.styled_negative.clone(),
            style_id: val.style_id.clone(),
            width: val.width,
            height: val.height,
            steps: val.steps,
            cfg_scale: val.cfg_scale,
            seed: val.seed,
            video_frames: None,
            fps: None,
            duration_secs: None,
            num_segments: None,
            init_job_id: None,
            checkpoint: val.checkpoint.clone(),
            loras: Vec::new(),
            init_upload_id: None,
            strength: None,
            video_engine: None,
            audio_engine: None,
            lyrics: None,
            tts_voice: None,
            tts_language: None,
            tts_pause_ms: None,
            audio_job_id: None,
            audio_upload_id: None,
            model_used: "pending".into(),
            applied_flags: vec![],
            progress_pct: 0,
            phase: "In coda".into(),
            last_log: String::new(),
            error: None,
            output_file: None,
            thumb_file: None,
            created_at: Utc::now(),
            started_at: None,
            finished_at: None,
            elapsed_secs: None,
        };
        let extra = vec![
            "--flash-attn".into(),
            "off,diffusion=on".into(),
            "--vae-tiling".into(),
        ];
        let (t2i_args, t2i_flags) = build_flux3_args(
            Path::new("/m/flux3-image-klein-Q4_K.gguf"),
            Path::new("/m/Qwen3VL-4B-Instruct-Q4_K_M.gguf"),
            Path::new("/m/flux2-vae.safetensors"),
            &job,
            None,
            &extra,
            Path::new("/o/out.png"),
        );
        assert!(t2i_args.windows(2).any(|w| w == ["--diffusion-model", "/m/flux3-image-klein-Q4_K.gguf"]));
        assert!(t2i_args.windows(2).any(|w| w == ["--llm", "/m/Qwen3VL-4B-Instruct-Q4_K_M.gguf"]));
        assert!(t2i_args.windows(2).any(|w| w == ["--vae", "/m/flux2-vae.safetensors"]));
        assert!(t2i_args.windows(2).any(|w| w == ["--sampling-method", "euler"]));
        assert!(t2i_args.contains(&"--offload-to-cpu".into()));
        assert!(!t2i_args.contains(&"-r".into()));
        assert!(!t2i_flags.iter().any(|f| f.contains("FLUX.3 Edit")));

        let (edit_args, edit_flags) = build_flux3_args(
            Path::new("/m/flux3-image-klein-Q4_K.gguf"),
            Path::new("/m/Qwen3VL-4B-Instruct-Q4_K_M.gguf"),
            Path::new("/m/flux2-vae.safetensors"),
            &job,
            Some(Path::new("/o/ref.png")),
            &extra,
            Path::new("/o/out_edit.png"),
        );
        assert!(edit_args.windows(2).any(|w| w == ["-r", "/o/ref.png"]));
        assert!(!edit_args.contains(&"-i".into()));
        assert!(!edit_args.contains(&"--strength".into()));
        assert!(edit_flags.iter().any(|f| f.contains("FLUX.3 Edit")));
    }

    #[test]
    fn validates_and_builds_audio_jobs() {
        let sa3 = validate_request(JobRequest {
            mode: JobMode::Audio,
            prompt: "warm cinematic acoustic guitar".into(),
            negative_prompt: "".into(),
            style_id: "photoreal".into(),
            width: None,
            height: None,
            steps: None,
            cfg_scale: None,
            seed: Some(42),
            video_frames: None,
            fps: None,
            duration_secs: None,
            init_job_id: None,
            checkpoint: None,
            loras: Vec::new(),
            init_upload_id: None,
            strength: None,
            video_engine: None,
            audio_engine: None,
            lyrics: Some("   ".into()),
            tts_voice: None,
            tts_language: None,
            tts_pause_ms: None,
            audio_job_id: None,
            audio_upload_id: None,
        })
        .expect("SA3 default audio request should validate");
        assert_eq!(sa3.audio_engine.as_deref(), Some(AUDIO_ENGINE_SA3_MUSIC));
        assert_eq!(sa3.duration_secs, Some(15));
        assert!(sa3.lyrics.is_none());
        assert_eq!(sa3.styled_prompt, "warm cinematic acoustic guitar");
        assert!(sa3.styled_negative.is_empty());

        let ace = validate_request(JobRequest {
            mode: JobMode::Audio,
            prompt: "Italian acoustic pop".into(),
            negative_prompt: "".into(),
            style_id: "none".into(),
            width: None,
            height: None,
            steps: None,
            cfg_scale: None,
            seed: Some(7),
            video_frames: None,
            fps: None,
            duration_secs: Some(25),
            init_job_id: None,
            checkpoint: None,
            loras: Vec::new(),
            init_upload_id: None,
            strength: None,
            video_engine: None,
            audio_engine: Some(AUDIO_ENGINE_ACESTEP.into()),
            lyrics: Some("[verse]\nCanta con me".into()),
            tts_voice: None,
            tts_language: None,
            tts_pause_ms: None,
            audio_job_id: None,
            audio_upload_id: None,
        })
        .expect("ACE-Step audio request should validate");
        assert_eq!(ace.audio_engine.as_deref(), Some(AUDIO_ENGINE_ACESTEP));
        assert_eq!(ace.duration_secs, Some(25));
        assert_eq!(ace.lyrics.as_deref(), Some("[verse]\nCanta con me"));

        assert!(validate_request(JobRequest {
            mode: JobMode::Audio,
            prompt: "bad duration".into(),
            duration_secs: Some(2),
            audio_engine: Some(AUDIO_ENGINE_SA3_SFX.into()),
            ..sample_img_req(832, 1216, 2.0)
        })
        .is_err());

        assert!(validate_request(JobRequest {
            mode: JobMode::Audio,
            prompt: "bad engine".into(),
            duration_secs: Some(15),
            audio_engine: Some("unknown_audio".into()),
            ..sample_img_req(832, 1216, 2.0)
        })
        .is_err());

        let ace_job = JobRecord {
            id: Uuid::new_v4(),
            mode: JobMode::Audio,
            status: JobStatus::Queued,
            prompt: ace.prompt.clone(),
            negative_prompt: String::new(),
            styled_prompt: ace.styled_prompt.clone(),
            styled_negative: String::new(),
            style_id: "none".into(),
            width: 0,
            height: 0,
            steps: 0,
            cfg_scale: 0.0,
            seed: 7,
            video_frames: None,
            fps: None,
            duration_secs: ace.duration_secs,
            num_segments: None,
            init_job_id: None,
            checkpoint: None,
            loras: Vec::new(),
            init_upload_id: None,
            strength: None,
            video_engine: None,
            audio_engine: ace.audio_engine.clone(),
            lyrics: ace.lyrics.clone(),
            tts_voice: None,
            tts_language: None,
            tts_pause_ms: None,
            audio_job_id: None,
            audio_upload_id: None,
            model_used: "pending".into(),
            applied_flags: vec![],
            progress_pct: 0,
            phase: "In coda".into(),
            last_log: String::new(),
            error: None,
            output_file: None,
            thumb_file: None,
            created_at: Utc::now(),
            started_at: None,
            finished_at: None,
            elapsed_secs: None,
        };
        let (ace_args, _) = build_audio_cli_args(
            Path::new("/m/ace-step-1.5-turbo-q8_0.gguf"),
            AUDIO_ENGINE_ACESTEP,
            &ace_job,
            true,
            true,
            Path::new("/o/song.wav"),
        );
        assert!(ace_args.windows(2).any(|w| w == ["--family", "ace_step"]));
        assert!(ace_args.windows(2).any(|w| w == ["--task-route", "text2music"]));
        assert!(ace_args.contains(&"ace_step.mem_saver=true".into()));
        assert!(ace_args.contains(&"ace_step.vae_tile_frames=128".into()));
        assert!(ace_args.windows(2).any(|w| w == ["--lyrics", "[verse]\nCanta con me"]));

        let (sa_args, _) = build_audio_cli_args(
            Path::new("/m/sa3.gguf"),
            AUDIO_ENGINE_SA3_MUSIC,
            &ace_job,
            true,
            true,
            Path::new("/o/music.wav"),
        );
        assert!(sa_args.windows(2).any(|w| w == ["--family", "stable_audio"]));
        assert!(!sa_args.contains(&"--lyrics".into()));
    }

    #[test]
    fn validates_and_builds_tts_dialogue_jobs() {
        let script = "[Marco | ryan | entusiasta]: Ciao Sara, funziona davvero!\n[Sara | serena | sorpresa]: Incredibile sulla 2070!\nMarco: Sì, zero Python.";
        let turns = parse_dialogue_turns(script, AUDIO_ENGINE_QWEN3_TTS, "it", Some("Serena")).unwrap();
        assert_eq!(turns.len(), 3);
        assert_eq!(turns[0].speaker, "Ryan");
        assert_eq!(turns[0].instruct.as_deref(), Some("entusiasta"));
        assert_eq!(turns[1].speaker, "Serena");
        assert_eq!(turns[1].instruct.as_deref(), Some("sorpresa"));
        assert_eq!(turns[2].speaker, "Ryan");
        assert!(turns[2].instruct.is_none());

        let seq = build_tts_request_sequence_json(AUDIO_ENGINE_QWEN3_TTS, &turns, "it", -1);
        let arr = seq["requests"].as_array().unwrap();
        assert_eq!(arr.len(), 3);
        assert_eq!(arr[0]["id"], "turn_000");
        assert_eq!(arr[0]["language"], "Italian");
        assert_eq!(arr[0]["speaker"], "Ryan");
        assert_eq!(arr[0]["instruct"], "entusiasta");
        assert_eq!(arr[0]["seed"], 1000);

        let auto_turns = parse_dialogue_turns(
            "Luca: Buongiorno!\nGiulia: Ciao Luca, come stai?\nLuca: Alla grande!",
            AUDIO_ENGINE_KOKORO_TTS,
            "it",
            None,
        )
        .unwrap();
        assert_eq!(auto_turns.len(), 3);
        assert_eq!(auto_turns[0].speaker, "im_nicola");
        assert_eq!(auto_turns[1].speaker, "if_sara");
        assert_eq!(auto_turns[2].speaker, "im_nicola");

        let ko_seq = build_tts_request_sequence_json(AUDIO_ENGINE_KOKORO_TTS, &auto_turns, "it", 50);
        assert_eq!(ko_seq["requests"][0]["voice_id"], "im_nicola");
        assert_eq!(ko_seq["requests"][0]["language"], "it");
        assert_eq!(ko_seq["requests"][1]["seed"], 51);

        let plain = parse_dialogue_turns(
            "Una prima riga.\nUna seconda riga continua.",
            AUDIO_ENGINE_QWEN3_TTS,
            "it",
            Some("vivian"),
        )
        .unwrap();
        assert_eq!(plain.len(), 1);
        assert_eq!(plain[0].speaker, "Vivian");

        let validated = validate_request(JobRequest {
            mode: JobMode::Audio,
            prompt: script.into(),
            audio_engine: Some(AUDIO_ENGINE_QWEN3_TTS.into()),
            tts_voice: Some("ryan".into()),
            tts_language: Some("italiano".into()),
            tts_pause_ms: Some(350),
            ..sample_img_req(832, 1216, 2.0)
        })
        .unwrap();
        assert!(validated.duration_secs.is_none());
        assert_eq!(validated.tts_voice.as_deref(), Some("Ryan"));
        assert_eq!(validated.tts_language.as_deref(), Some("it"));
        assert_eq!(validated.tts_pause_ms, Some(350));

        let too_many = (0..41).map(|i| format!("A: riga {i}")).collect::<Vec<_>>().join("\n");
        assert!(parse_dialogue_turns(&too_many, AUDIO_ENGINE_KOKORO_TTS, "it", None).is_err());
    }

    #[test]
    fn validate_talkinghead_and_ditto_requests() {
        let portrait_id = Uuid::new_v4();
        let audio_id = Uuid::new_v4();
        let upload_audio_id = Uuid::new_v4();

        assert!(validate_request(JobRequest {
            mode: JobMode::Video,
            prompt: "".into(),
            video_engine: Some(VIDEO_ENGINE_TALKINGHEAD.into()),
            audio_job_id: Some(audio_id),
            ..sample_img_req(832, 1216, 2.0)
        })
        .is_err());

        assert!(validate_request(JobRequest {
            mode: JobMode::Video,
            prompt: "".into(),
            video_engine: Some(VIDEO_ENGINE_DITTO.into()),
            init_job_id: Some(portrait_id),
            ..sample_img_req(832, 1216, 2.0)
        })
        .is_err());

        assert!(validate_request(JobRequest {
            mode: JobMode::Video,
            prompt: "".into(),
            video_engine: Some(VIDEO_ENGINE_DITTO.into()),
            init_job_id: Some(portrait_id),
            audio_job_id: Some(audio_id),
            audio_upload_id: Some(upload_audio_id),
            ..sample_img_req(832, 1216, 2.0)
        })
        .is_err());

        let th = validate_request(JobRequest {
            mode: JobMode::Video,
            prompt: "   ".into(),
            video_engine: Some(VIDEO_ENGINE_TALKINGHEAD.into()),
            init_job_id: Some(portrait_id),
            audio_upload_id: Some(upload_audio_id),
            ..sample_img_req(832, 1216, 2.0)
        })
        .unwrap();
        assert_eq!(th.prompt, "Talking Head (Ampixa)");
        assert_eq!(th.video_engine.as_deref(), Some(VIDEO_ENGINE_TALKINGHEAD));
        assert_eq!(th.audio_upload_id, Some(upload_audio_id));
        assert_eq!(th.fps, Some(25));

        let ditto = validate_request(JobRequest {
            mode: JobMode::Video,
            prompt: "Presentazione Serena".into(),
            video_engine: Some(VIDEO_ENGINE_DITTO.into()),
            init_upload_id: Some(portrait_id),
            audio_job_id: Some(audio_id),
            ..sample_img_req(832, 1216, 2.0)
        })
        .unwrap();
        assert_eq!(ditto.prompt, "Presentazione Serena");
        assert_eq!(ditto.video_engine.as_deref(), Some(VIDEO_ENGINE_DITTO));
        assert_eq!(ditto.init_upload_id, Some(portrait_id));
        assert_eq!(ditto.audio_job_id, Some(audio_id));
    }

    #[test]
    fn build_talkinghead_cli_args_for_both_engines() {
        let th_args = build_talkinghead_cli_args(
            VIDEO_ENGINE_TALKINGHEAD,
            Path::new("/m/talkinghead-realtime-f16.gguf"),
            Path::new("/tmp/a.wav"),
            Path::new("/tmp/p.png"),
            Path::new("/tmp/frames"),
            4,
            "cuda",
        );
        assert!(th_args.windows(2).any(|w| w == ["--family", "talkinghead"]));
        assert!(!th_args.iter().any(|a| a.contains("ditto.exec_plan")));
        assert!(th_args
            .windows(2)
            .any(|w| w == ["--request-option", "reference_image_file=/tmp/p.png"]));

        let ditto_args = build_talkinghead_cli_args(
            VIDEO_ENGINE_DITTO,
            Path::new("/m/ditto-f16.gguf"),
            Path::new("/tmp/a.wav"),
            Path::new("/tmp/p.png"),
            Path::new("/tmp/frames"),
            4,
            "cuda",
        );
        assert!(ditto_args.windows(2).any(|w| w == ["--family", "ditto"]));
        assert!(ditto_args
            .windows(2)
            .any(|w| w == ["--session-option", "ditto.exec_plan={\"renderer\":{\"impl\":\"cudnn\"}}"]));
    }

    #[test]
    fn parse_talkinghead_rgb_output_extracts_dims_and_fps() {
        assert_eq!(
            parse_talkinghead_rgb_output("[info][talkinghead] RGB output: 832x1216, 25 fps"),
            Some((832, 1216, 25))
        );
        assert_eq!(parse_talkinghead_rgb_output("unrelated log line"), None);
        assert_eq!(parse_talkinghead_rgb_output("RGB output: 0x1216, 25 fps"), None);
    }

    #[test]
    fn decode_hex_valid_and_invalid() {
        assert_eq!(decode_hex("00ff7a").unwrap(), vec![0x00, 0xff, 0x7a]);
        assert!(decode_hex("abc").is_err());
        assert!(decode_hex("zz").is_err());
    }
}
