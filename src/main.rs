mod catalog;
mod hardware;
mod prompt_opt;
mod queue;
mod styles;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Multipart, Path as AxumPath, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio_util::io::ReaderStream;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

use crate::catalog::{InstallModelRequest, ModelManager};
use crate::hardware::detect_hardware;
use crate::prompt_opt::{optimize_prompt, OptimizeRequest, OptimizerConfig};
use crate::queue::{AppConfig, JobQueue, JobRequest};

const INDEX_HTML: &str = include_str!("../assets/index.html");

#[derive(Parser, Debug)]
#[command(
    name = "fooocus-studio",
    version,
    about = "Lightweight Fooocus-style image & video studio in pure Rust over stable-diffusion.cpp"
)]
struct Cli {
    /// Address and port to bind the HTTP server to
    #[arg(long, default_value = "127.0.0.1:7865")]
    listen: SocketAddr,

    /// Path to stable-diffusion.cpp sd-cli binary
    #[arg(long, default_value = "sd-cli")]
    sd_cli: PathBuf,

    /// Optional path to audio.cpp audiocpp_cli binary for music & audio generation
    #[arg(long)]
    audio_cli: Option<PathBuf>,

    /// Directory containing SDXL and Wan model files
    #[arg(long, default_value = "./models")]
    models_dir: PathBuf,

    /// Directory where generated images, videos, thumbnails, and history.json are stored
    #[arg(long, default_value = "./outputs")]
    output_dir: PathBuf,

    /// Path or name of ffmpeg binary
    #[arg(long, default_value = "ffmpeg")]
    ffmpeg_bin: String,

    /// Optional path to gpu-broker binary (if present, wraps sd-cli runs with exclusive GPU lock)
    #[arg(long)]
    gpu_broker: Option<PathBuf>,

    /// Optional OpenAI-compatible chat completions endpoint for prompt optimization
    #[arg(long, default_value = "")]
    llm_url: String,

    /// Model name sent to the prompt optimizer LLM endpoint
    #[arg(long, default_value = "Qwen3.5-4B-Instruct-SingleTurn.Q4_K_M.gguf")]
    llm_model: String,

    /// Optional path to llama-cli binary for on-demand CPU prompt optimization (0 MiB VRAM)
    #[arg(long)]
    llama_cli: Option<PathBuf>,

    /// Optional path to fast GGUF model for on-demand CPU prompt optimization
    #[arg(long)]
    llama_model: Option<PathBuf>,
}

#[derive(Clone)]
struct AppState {
    cfg: AppConfig,
    queue: Arc<JobQueue>,
    models: Arc<ModelManager>,
    optimizer: OptimizerConfig,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
    sd_cli_exists: bool,
    audio_cli_exists: bool,
    image_ready: bool,
    realvis_ready: bool,
    flux3_ready: bool,
    video_ready: bool,
    vace_ready: bool,
    wan22_ready: bool,
    sa3_music_ready: bool,
    sa3_sfx_ready: bool,
    acestep_ready: bool,
    qwen3_tts_ready: bool,
    kokoro_tts_ready: bool,
    audio_ready: bool,
    talkinghead_ready: bool,
    ditto_ready: bool,
    gpu_broker_available: bool,
    llm_optimizer_configured: bool,
    models_ready: bool,
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

#[derive(Deserialize)]
struct BatchJobRequest {
    #[serde(flatten)]
    job: JobRequest,
    count: u32,
}

#[derive(Deserialize)]
struct MuxAudioRequest {
    audio_job_id: Uuid,
}

#[derive(Serialize)]
struct UploadResponse {
    id: Uuid,
    mime: &'static str,
    preview_url: String,
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let gpu_broker = cli.gpu_broker.filter(|p| !p.as_os_str().is_empty());
    let audio_cli = cli.audio_cli.filter(|p| !p.as_os_str().is_empty());
    let cfg = AppConfig {
        sd_cli: cli.sd_cli,
        audio_cli,
        models_dir: cli.models_dir,
        output_dir: cli.output_dir,
        ffmpeg_bin: cli.ffmpeg_bin,
        gpu_broker,
    };

    let models = ModelManager::new(cfg.models_dir.clone());
    let queue = JobQueue::new(cfg.clone())
        .await
        .expect("Failed to initialize job queue");

    let optimizer = OptimizerConfig {
        llm_url: cli.llm_url,
        llm_model: cli.llm_model,
        llama_cli: cli.llama_cli.filter(|p| !p.as_os_str().is_empty()),
        llama_model: cli.llama_model.filter(|p| !p.as_os_str().is_empty()),
    };

    let state = AppState {
        cfg,
        queue,
        models,
        optimizer,
    };

    let app = Router::new()
        .route("/", get(serve_index))
        .route("/api/health", get(api_health))
        .route("/api/hardware", get(api_hardware))
        .route("/api/styles", get(api_styles))
        .route("/api/models", get(api_list_models))
        .route("/api/models/install", post(api_install_model))
        .route("/api/prompt/optimize", post(api_optimize_prompt))
        .route(
            "/api/uploads",
            post(api_upload_image).layer(DefaultBodyLimit::max(16 * 1024 * 1024)),
        )
        .route("/api/uploads/:id", get(api_get_upload))
        .route(
            "/api/uploads/audio",
            post(api_upload_audio).layer(DefaultBodyLimit::max(26 * 1024 * 1024)),
        )
        .route("/api/uploads/audio/:id", get(api_get_audio_upload))
        .route("/api/jobs", get(api_list_jobs).post(api_create_job))
        .route("/api/jobs/batch", post(api_create_batch))
        .route("/api/jobs/:id", get(api_get_job).delete(api_delete_job))
        .route("/api/jobs/:id/cancel", post(api_cancel_job))
        .route("/api/jobs/:id/mux-audio", post(api_mux_audio))
        .route("/api/outputs/:id/media", get(api_output_media))
        .route("/api/outputs/:id/thumb", get(api_output_thumb))
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(cli.listen)
        .await
        .expect("Failed to bind listen address");
    println!(
        "Fooocus Studio v{} listening on http://{}",
        env!("CARGO_PKG_VERSION"),
        cli.listen
    );
    axum::serve(listener, app)
        .await
        .expect("HTTP server failed");
}

async fn serve_index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn api_health(State(state): State<AppState>) -> Json<HealthResponse> {
    let sd_cli_exists = state.cfg.sd_cli.is_file();
    let realvis_ready = state
        .cfg
        .models_dir
        .join("RealVisXL_V5.0_Lightning_fp16.safetensors")
        .is_file();
    let sdxl_vae_ready = state.cfg.models_dir.join("sdxl_vae.safetensors").is_file();
    let sdxl_ready =
        catalog::resolve_default_image_checkpoint(&state.cfg.models_dir).is_some()
            && sdxl_vae_ready;
    let flux3_ready = state
        .cfg
        .models_dir
        .join("flux3-image-klein-Q4_K.gguf")
        .is_file()
        && state
            .cfg
            .models_dir
            .join("Qwen3VL-4B-Instruct-Q4_K_M.gguf")
            .is_file()
        && state
            .cfg
            .models_dir
            .join("flux2-vae.safetensors")
            .is_file();
    let image_ready = sdxl_ready || flux3_ready;

    let vace_ready = state
        .cfg
        .models_dir
        .join("wan2.1-vace-1.3b-q8_0.gguf")
        .is_file();
    let has_wan_dit = vace_ready
        || state
            .cfg
            .models_dir
            .join("Wan2.1-T2V-1.3B-Q8_0.gguf")
            .is_file()
        || state
            .cfg
            .models_dir
            .join("Wan2.1-T2V-1.3B-Q4_K_S.gguf")
            .is_file();
    let video_ready = has_wan_dit
        && state
            .cfg
            .models_dir
            .join("umt5-xxl-encoder-Q4_K_M.gguf")
            .is_file()
        && state
            .cfg
            .models_dir
            .join("wan_2.1_vae.safetensors")
            .is_file();
    let wan22_ready = state
        .cfg
        .models_dir
        .join("Wan2.2-TI2V-5B-Q4_K_M.gguf")
        .is_file()
        && state
            .cfg
            .models_dir
            .join("wan2.2_vae.safetensors")
            .is_file()
        && state
            .cfg
            .models_dir
            .join("umt5-xxl-encoder-Q4_K_M.gguf")
            .is_file();
    let audio_cli_exists = state.cfg.audio_cli.as_ref().is_some_and(|p| p.is_file());
    let sa3_music_ready = state
        .cfg
        .models_dir
        .join("stable-audio-3-small-music-q8_0.gguf")
        .is_file();
    let sa3_sfx_ready = state
        .cfg
        .models_dir
        .join("stable-audio-3-small-sfx-q8_0.gguf")
        .is_file();
    let acestep_ready = state
        .cfg
        .models_dir
        .join("ace-step-1.5-turbo-q8_0.gguf")
        .is_file();
    let qwen3_tts_ready = state
        .cfg
        .models_dir
        .join("qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf")
        .is_file();
    let kokoro_tts_ready = state
        .cfg
        .models_dir
        .join("kokoro-82m-multilingual-q8_0.gguf")
        .is_file();
    let audio_ready = audio_cli_exists
        && (sa3_music_ready || sa3_sfx_ready || acestep_ready || qwen3_tts_ready || kokoro_tts_ready);
    let talkinghead_ready = audio_cli_exists
        && state
            .cfg
            .models_dir
            .join("talkinghead-realtime-f16.gguf")
            .is_file();
    let ditto_ready = audio_cli_exists
        && state.cfg.models_dir.join("ditto-f16.gguf").is_file();
    let gpu_broker_available = state.cfg.gpu_broker.as_ref().is_some_and(|p| p.is_file());
    let llm_optimizer_configured = state.optimizer.is_configured();

    Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
        sd_cli_exists,
        audio_cli_exists,
        image_ready,
        realvis_ready,
        flux3_ready,
        video_ready,
        vace_ready,
        wan22_ready,
        sa3_music_ready,
        sa3_sfx_ready,
        acestep_ready,
        qwen3_tts_ready,
        kokoro_tts_ready,
        audio_ready,
        talkinghead_ready,
        ditto_ready,
        gpu_broker_available,
        llm_optimizer_configured,
        models_ready: image_ready && (video_ready || wan22_ready),
    })
}

async fn api_hardware() -> Json<hardware::HardwareSnapshot> {
    Json(detect_hardware().await)
}

async fn api_styles() -> Json<&'static [styles::StylePreset]> {
    Json(styles::all_styles())
}

async fn api_list_jobs(State(state): State<AppState>) -> Json<Vec<queue::JobRecord>> {
    Json(state.queue.list_jobs().await)
}

fn invalid_id_response(msg: &str) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(ErrorBody {
            error: msg.to_string(),
        }),
    )
        .into_response()
}

async fn api_list_models(State(state): State<AppState>) -> Json<catalog::ModelsListResponse> {
    Json(state.models.list_models().await)
}

async fn api_install_model(
    State(state): State<AppState>,
    Json(req): Json<InstallModelRequest>,
) -> Response {
    match state.models.start_install(&req.id).await {
        Ok(res) => (StatusCode::ACCEPTED, Json(res)).into_response(),
        Err(err) => (StatusCode::BAD_REQUEST, Json(ErrorBody { error: err })).into_response(),
    }
}

async fn api_optimize_prompt(
    State(state): State<AppState>,
    Json(req): Json<OptimizeRequest>,
) -> Json<prompt_opt::OptimizeResponse> {
    Json(optimize_prompt(&state.optimizer, &req).await)
}

async fn api_upload_image(State(state): State<AppState>, mut multipart: Multipart) -> Response {
    loop {
        match multipart.next_field().await {
            Ok(Some(field)) => {
                if field.name() == Some("file") || field.name().is_some() {
                    let bytes = match field.bytes().await {
                        Ok(b) => b,
                        Err(e) => {
                            return (
                                StatusCode::BAD_REQUEST,
                                Json(ErrorBody {
                                    error: format!("Lettura file fallita: {e}"),
                                }),
                            )
                                .into_response();
                        }
                    };
                    return match state.queue.save_upload(&bytes).await {
                        Ok((id, mime)) => (
                            StatusCode::CREATED,
                            Json(UploadResponse {
                                id,
                                mime,
                                preview_url: format!("/api/uploads/{id}"),
                            }),
                        )
                            .into_response(),
                        Err(err) => {
                            (StatusCode::BAD_REQUEST, Json(ErrorBody { error: err }))
                                .into_response()
                        }
                    };
                }
            }
            Ok(None) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorBody {
                        error: "Nessun file immagine ricevuto nel form multipart.".to_string(),
                    }),
                )
                    .into_response();
            }
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorBody {
                        error: format!("Errore multipart: {e}"),
                    }),
                )
                    .into_response();
            }
        }
    }
}

async fn api_get_upload(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let Ok(id) = Uuid::parse_str(&raw_id) else {
        return invalid_id_response("ID upload non valido.");
    };
    let Some((path, mime)) = state.queue.resolve_upload_path(id) else {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorBody {
                error: "Immagine caricata non trovata.".to_string(),
            }),
        )
            .into_response();
    };
    serve_file_with_ranges(&path, mime, &headers).await
}

async fn api_upload_audio(State(state): State<AppState>, mut multipart: Multipart) -> Response {
    loop {
        match multipart.next_field().await {
            Ok(Some(field)) => {
                if field.name() == Some("file") || field.name().is_some() {
                    let filename_hint = field.file_name().map(str::to_string);
                    let bytes = match field.bytes().await {
                        Ok(b) => b,
                        Err(e) => {
                            return (
                                StatusCode::BAD_REQUEST,
                                Json(ErrorBody {
                                    error: format!("Lettura file audio fallita: {e}"),
                                }),
                            )
                                .into_response();
                        }
                    };
                    return match state
                        .queue
                        .save_audio_upload(&bytes, filename_hint.as_deref())
                        .await
                    {
                        Ok((id, mime)) => (
                            StatusCode::CREATED,
                            Json(UploadResponse {
                                id,
                                mime,
                                preview_url: format!("/api/uploads/audio/{id}"),
                            }),
                        )
                            .into_response(),
                        Err(err) => {
                            (StatusCode::BAD_REQUEST, Json(ErrorBody { error: err }))
                                .into_response()
                        }
                    };
                }
            }
            Ok(None) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorBody {
                        error: "Nessun file audio ricevuto nel form multipart.".to_string(),
                    }),
                )
                    .into_response();
            }
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorBody {
                        error: format!("Errore multipart: {e}"),
                    }),
                )
                    .into_response();
            }
        }
    }
}

async fn api_get_audio_upload(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let Ok(id) = Uuid::parse_str(&raw_id) else {
        return invalid_id_response("ID upload audio non valido.");
    };
    let Some((path, mime)) = state.queue.resolve_audio_upload_path(id) else {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorBody {
                error: "File audio caricato non trovato.".to_string(),
            }),
        )
            .into_response();
    };
    serve_file_with_ranges(&path, mime, &headers).await
}

async fn api_create_job(
    State(state): State<AppState>,
    Json(req): Json<JobRequest>,
) -> Response {
    match state.queue.enqueue(req).await {
        Ok(record) => (StatusCode::ACCEPTED, Json(record)).into_response(),
        Err(err) => (StatusCode::BAD_REQUEST, Json(ErrorBody { error: err })).into_response(),
    }
}

async fn api_create_batch(
    State(state): State<AppState>,
    Json(req): Json<BatchJobRequest>,
) -> Response {
    match state.queue.enqueue_batch(req.job, req.count).await {
        Ok(records) => (StatusCode::ACCEPTED, Json(records)).into_response(),
        Err(err) => (StatusCode::BAD_REQUEST, Json(ErrorBody { error: err })).into_response(),
    }
}

async fn api_get_job(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
) -> Response {
    let Ok(id) = Uuid::parse_str(&raw_id) else {
        return invalid_id_response("ID job non valido.");
    };
    match state.queue.get_job(id).await {
        Some(job) => (StatusCode::OK, Json(job)).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(ErrorBody {
                error: "Job non trovato.".to_string(),
            }),
        )
            .into_response(),
    }
}

async fn api_delete_job(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
) -> Response {
    let Ok(id) = Uuid::parse_str(&raw_id) else {
        return invalid_id_response("ID job non valido.");
    };
    match state.queue.delete_job(id).await {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err((status, error)) => (status, Json(ErrorBody { error })).into_response(),
    }
}

async fn api_cancel_job(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
) -> Response {
    let Ok(id) = Uuid::parse_str(&raw_id) else {
        return invalid_id_response("ID job non valido.");
    };
    match state.queue.cancel_job(id).await {
        Ok(job) => (StatusCode::OK, Json(job)).into_response(),
        Err(err) => (StatusCode::BAD_REQUEST, Json(ErrorBody { error: err })).into_response(),
    }
}

async fn api_mux_audio(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
    Json(req): Json<MuxAudioRequest>,
) -> Response {
    let Ok(video_id) = Uuid::parse_str(&raw_id) else {
        return invalid_id_response("ID video non valido.");
    };
    match state.queue.mux_audio_into_video(video_id, req.audio_job_id).await {
        Ok(record) => (StatusCode::CREATED, Json(record)).into_response(),
        Err((status, error)) => (status, Json(ErrorBody { error })).into_response(),
    }
}

async fn api_output_media(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let Ok(id) = Uuid::parse_str(&raw_id) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: "ID output non valido.".to_string(),
            }),
        )
            .into_response();
    };
    let Some((path, mime)) = state.queue.resolve_media_path(id).await else {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorBody {
                error: "Media non disponibile.".to_string(),
            }),
        )
            .into_response();
    };
    serve_file_with_ranges(&path, mime, &headers).await
}

async fn api_output_thumb(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let Ok(id) = Uuid::parse_str(&raw_id) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: "ID output non valido.".to_string(),
            }),
        )
            .into_response();
    };
    let Some((path, mime)) = state.queue.resolve_thumb_path(id).await else {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorBody {
                error: "Miniatura non disponibile.".to_string(),
            }),
        )
            .into_response();
    };
    serve_file_with_ranges(&path, mime, &headers).await
}

async fn serve_file_with_ranges(path: &Path, mime: &'static str, req_headers: &HeaderMap) -> Response {
    let Ok(mut file) = tokio::fs::File::open(path).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(meta) = file.metadata().await else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let total = meta.len();
    if total == 0 {
        return StatusCode::NO_CONTENT.into_response();
    }

    if let Some(range_val) = req_headers.get(header::RANGE).and_then(|v| v.to_str().ok()) {
        if let Some((start, end)) = parse_byte_range(range_val, total) {
            let len = end - start + 1;
            if file.seek(std::io::SeekFrom::Start(start)).await.is_err() {
                return StatusCode::INTERNAL_SERVER_ERROR.into_response();
            }
            let stream = ReaderStream::new(file.take(len));
            let mut resp = Response::new(Body::from_stream(stream));
            *resp.status_mut() = StatusCode::PARTIAL_CONTENT;
            let h = resp.headers_mut();
            h.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
            h.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
            h.insert(
                header::CONTENT_LENGTH,
                HeaderValue::from_str(&len.to_string()).unwrap(),
            );
            h.insert(
                header::CONTENT_RANGE,
                HeaderValue::from_str(&format!("bytes {start}-{end}/{total}")).unwrap(),
            );
            return resp;
        }
        return StatusCode::RANGE_NOT_SATISFIABLE.into_response();
    }

    let stream = ReaderStream::new(file);
    let mut resp = Response::new(Body::from_stream(stream));
    *resp.status_mut() = StatusCode::OK;
    let h = resp.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
    h.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    h.insert(
        header::CONTENT_LENGTH,
        HeaderValue::from_str(&total.to_string()).unwrap(),
    );
    resp
}

fn parse_byte_range(header_val: &str, total: u64) -> Option<(u64, u64)> {
    let spec = header_val.strip_prefix("bytes=")?;
    let first = spec.split(',').next()?.trim();
    let (start_s, end_s) = first.split_once('-')?;
    if start_s.is_empty() {
        let suffix: u64 = end_s.parse().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = total.saturating_sub(suffix);
        return Some((start, total - 1));
    }
    let start: u64 = start_s.parse().ok()?;
    if start >= total {
        return None;
    }
    let end = if end_s.is_empty() {
        total - 1
    } else {
        let parsed_end: u64 = end_s.parse().ok()?;
        parsed_end.min(total - 1)
    };
    (start <= end).then_some((start, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_http_byte_ranges() {
        assert_eq!(parse_byte_range("bytes=0-99", 1000), Some((0, 99)));
        assert_eq!(parse_byte_range("bytes=500-", 1000), Some((500, 999)));
        assert_eq!(parse_byte_range("bytes=-100", 1000), Some((900, 999)));
        assert_eq!(parse_byte_range("bytes=1000-", 1000), None);
        assert_eq!(parse_byte_range("bytes=500-200", 1000), None);
    }

    #[test]
    fn parses_zero_arg_cli() {
        let cli = Cli::try_parse_from(["fooocus-studio"]).expect("zero-arg CLI should parse");
        assert!(cli.audio_cli.is_none());
        assert!(cli.gpu_broker.is_none());
        assert!(cli.llama_cli.is_none());
        assert!(cli.llama_model.is_none());
        assert!(cli.llm_url.is_empty());
    }

    #[test]
    fn parses_colab_cli_without_optional_flags() {
        let cli = Cli::try_parse_from([
            "fooocus-studio",
            "--listen",
            "127.0.0.1:7865",
            "--sd-cli",
            "/content/fooocus-workspace/bin/sd-cli",
            "--models-dir",
            "/content/fooocus-workspace/models",
            "--output-dir",
            "/content/fooocus-workspace/outputs",
        ])
        .expect("Colab CLI args should parse without --gpu-broker");
        assert!(cli.gpu_broker.is_none());
        assert!(cli.llama_cli.is_none());
        assert!(cli.llama_model.is_none());
        assert_eq!(
            cli.sd_cli,
            PathBuf::from("/content/fooocus-workspace/bin/sd-cli")
        );
    }
}
