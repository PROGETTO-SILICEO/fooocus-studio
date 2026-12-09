use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;
use tokio::sync::Mutex;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Checkpoint,
    Lora,
    VideoEngine,
    AudioEngine,
    Companion,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InstallStatus {
    Available,
    Downloading,
    Installed,
    Failed,
}

#[derive(Debug, Clone)]
pub struct CatalogSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
    pub size_bytes: u64,
    pub kind: ModelKind,
    pub subdir: &'static str,
    pub description: &'static str,
    pub recommended_steps: Option<u32>,
    pub recommended_cfg: Option<f32>,
    pub default_weight: Option<f32>,
}

const CURATED_MODELS: &[CatalogSpec] = &[
    CatalogSpec {
        id: "realvisxl_v5_lightning",
        name: "RealVisXL V5.0 Lightning (FP16)",
        filename: "RealVisXL_V5.0_Lightning_fp16.safetensors",
        url: "https://huggingface.co/SG161222/RealVisXL_V5.0_Lightning/resolve/main/RealVisXL_V5.0_Lightning_fp16.safetensors",
        size_bytes: 6_938_065_512,
        kind: ModelKind::Checkpoint,
        subdir: "",
        description: "Checkpoint fotografico SDXL nativo 1024x1024 / 832x1216. Corregge volti, pelle, mani e anatomia umana in 6 step (CFG 2.0).",
        recommended_steps: Some(6),
        recommended_cfg: Some(2.0),
        default_weight: None,
    },
    CatalogSpec {
        id: "sdxl_turbo",
        name: "SDXL Turbo 1.0 (Bozze 512px)",
        filename: "sd_xl_turbo_1.0_fp16.safetensors",
        url: "https://huggingface.co/stabilityai/sdxl-turbo/resolve/main/sd_xl_turbo_1.0_fp16.safetensors",
        size_bytes: 6_938_065_512,
        kind: ModelKind::Checkpoint,
        subdir: "",
        description: "Checkpoint ultra-rapido a 4 step (CFG 1.0) per bozze veloci 512x512 e paesaggi.",
        recommended_steps: Some(4),
        recommended_cfg: Some(1.0),
        default_weight: None,
    },
    CatalogSpec {
        id: "lora_sdxl_offset",
        name: "SDXL Offset Noise LoRA (Contrasto)",
        filename: "sd_xl_offset_example-lora_1.0.safetensors",
        url: "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_offset_example-lora_1.0.safetensors",
        size_bytes: 49_553_604,
        kind: ModelKind::Lora,
        subdir: "loras",
        description: "LoRA ufficiale Stability AI per neri profondi, contrasto e luce fotografica naturale (peso consigliato 0.3).",
        recommended_steps: None,
        recommended_cfg: None,
        default_weight: Some(0.3),
    },
    CatalogSpec {
        id: "lora_add_detail_xl",
        name: "Detail Tweaker XL (Micro-dettagli)",
        filename: "add-detail-xl.safetensors",
        url: "https://huggingface.co/LyliaEngine/add-detail-xl/resolve/main/add-detail-xl.safetensors",
        size_bytes: 228_452_344,
        kind: ModelKind::Lora,
        subdir: "loras",
        description: "Rifinisce pori della pelle, iridi, capelli e tessuti su SDXL senza appesantire la VRAM (peso consigliato 0.6).",
        recommended_steps: None,
        recommended_cfg: None,
        default_weight: Some(0.6),
    },
    CatalogSpec {
        id: "sdxl_vae",
        name: "SDXL VAE FP16 Fix (Obbligatoria per SDXL)",
        filename: "sdxl_vae.safetensors",
        url: "https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/resolve/main/sdxl_vae.safetensors",
        size_bytes: 334_641_162,
        kind: ModelKind::Companion,
        subdir: "",
        description: "VAE SDXL ufficiale con fix anti-NaN in FP16, necessaria per tutte le generazioni immagine SDXL/RealVisXL.",
        recommended_steps: None,
        recommended_cfg: None,
        default_weight: None,
    },
    CatalogSpec {
        id: "wan21_vace_1_3b",
        name: "Wan 2.1 VACE 1.3B (T2V + I2V 2-20s · Q8_0)",
        filename: "wan2.1-vace-1.3b-q8_0.gguf",
        url: "https://huggingface.co/moonbox-dev/Wan2.1-VACE-1.3B-GGUF/resolve/main/wan2-1-vace-Q8_0.gguf",
        size_bytes: 2_320_334_624,
        kind: ModelKind::VideoEngine,
        subdir: "",
        description: "Motore video Wan 2.1 VACE completo (1264 tensori) per Text-to-Video, Image-to-Video e video continui 2-20s su 6-8 GB VRAM.",
        recommended_steps: Some(15),
        recommended_cfg: Some(6.0),
        default_weight: None,
    },
    CatalogSpec {
        id: "wan22_ti2v_5b",
        name: "Wan 2.2 TI2V 5B (Motore Video 5B · Q4_K_M)",
        filename: "Wan2.2-TI2V-5B-Q4_K_M.gguf",
        url: "https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF/resolve/main/Wan2.2-TI2V-5B-Q4_K_M.gguf",
        size_bytes: 3_433_116_000,
        kind: ModelKind::VideoEngine,
        subdir: "",
        description: "Motore video Wan 2.2 da 5B parametri (T2V + I2V nativo ad alta fedeltà). Richiede wan2.2_vae e risoluzioni >= 480p (es. 480x832 / 832x480, 20 step, CFG 6.0).",
        recommended_steps: Some(20),
        recommended_cfg: Some(6.0),
        default_weight: None,
    },
    CatalogSpec {
        id: "umt5_xxl",
        name: "UMT5-XXL Text Encoder (Q4_K_M · per Wan 2.1/2.2)",
        filename: "umt5-xxl-encoder-Q4_K_M.gguf",
        url: "https://huggingface.co/city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-Q4_K_M.gguf",
        size_bytes: 3_655_145_312,
        kind: ModelKind::Companion,
        subdir: "",
        description: "Encoder testuale condiviso richiesto sia da Wan 2.1 sia da Wan 2.2 TI2V 5B.",
        recommended_steps: None,
        recommended_cfg: None,
        default_weight: None,
    },
    CatalogSpec {
        id: "wan21_vae",
        name: "Wan 2.1 VAE (Obbligatoria per Wan 2.1)",
        filename: "wan_2.1_vae.safetensors",
        url: "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors",
        size_bytes: 253_815_318,
        kind: ModelKind::Companion,
        subdir: "",
        description: "VAE video richiesta dai motori Wan 2.1 T2V / VACE 1.3B.",
        recommended_steps: None,
        recommended_cfg: None,
        default_weight: None,
    },
    CatalogSpec {
        id: "wan22_vae",
        name: "Wan 2.2 VAE 16x16x4 (Obbligatoria per TI2V 5B)",
        filename: "wan2.2_vae.safetensors",
        url: "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors",
        size_bytes: 1_409_400_960,
        kind: ModelKind::Companion,
        subdir: "",
        description: "VAE ad alta compressione 16x16x4 dedicata esclusivamente a Wan 2.2 TI2V 5B.",
        recommended_steps: None,
        recommended_cfg: None,
        default_weight: None,
    },
    CatalogSpec {
        id: "flux3_klein_q4",
        name: "FLUX.3 Image Klein (T2I + Editing · Q4_K)",
        filename: "flux3-image-klein-Q4_K.gguf",
        url: "https://huggingface.co/leejet/flux-3-image-klein-GGUF/resolve/main/flux3-image-klein-Q4_K.gguf",
        size_bytes: 3_514_023_104,
        kind: ModelKind::Checkpoint,
        subdir: "",
        description: "Modello moderno Black Forest Labs per generazione Text-to-Image ed Editing guidato da prompt (16 step, CFG 1.0). Richiede Qwen3-VL 4B e FLUX.2 VAE.",
        recommended_steps: Some(16),
        recommended_cfg: Some(1.0),
        default_weight: None,
    },
    CatalogSpec {
        id: "qwen3_vl_4b_q4",
        name: "Qwen3-VL 4B Text Encoder (Q4_K_M · per FLUX.3)",
        filename: "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        size_bytes: 2_497_281_664,
        kind: ModelKind::Companion,
        subdir: "",
        description: "Text encoder multimodale Qwen3-VL 4B richiesto da FLUX.3 Image Klein.",
        recommended_steps: None,
        recommended_cfg: None,
        default_weight: None,
    },
    CatalogSpec {
        id: "flux2_vae",
        name: "FLUX.2 VAE (Obbligatoria per FLUX.3)",
        filename: "flux2-vae.safetensors",
        url: "https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors",
        size_bytes: 336_213_556,
        kind: ModelKind::Companion,
        subdir: "",
        description: "VAE ufficiale FLUX.2 richiesta per la generazione e l'editing con FLUX.3 Image Klein.",
        recommended_steps: None,
        recommended_cfg: None,
        default_weight: None,
    },
    CatalogSpec {
        id: "sa3_small_music_q8",
        name: "Stable Audio 3 Small Music (Strumentale · Q8_0)",
        filename: "stable-audio-3-small-music-q8_0.gguf",
        url: "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-q8_0.gguf",
        size_bytes: 1_683_576_608,
        kind: ModelKind::AudioEngine,
        subdir: "",
        description: "Generazione musica strumentale stereo 44.1kHz in ~10s su 8 GB VRAM (~1.3 GB VRAM). File GGUF tutto-in-uno.",
        recommended_steps: None,
        recommended_cfg: None,
        default_weight: None,
    },
    CatalogSpec {
        id: "sa3_small_sfx_q8",
        name: "Stable Audio 3 Small SFX (Effetti Sonori · Q8_0)",
        filename: "stable-audio-3-small-sfx-q8_0.gguf",
        url: "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-q8_0.gguf",
        size_bytes: 1_683_576_512,
        kind: ModelKind::AudioEngine,
        subdir: "",
        description: "Effetti sonori, foley e ambienti audio stereo 44.1kHz (~1.3 GB VRAM). File GGUF tutto-in-uno.",
        recommended_steps: None,
        recommended_cfg: None,
        default_weight: None,
    },
    CatalogSpec {
        id: "acestep_15_turbo_q8",
        name: "ACE-Step 1.5 Turbo (Canzoni con Testo 50+ lingue · Q8_0)",
        filename: "ace-step-1.5-turbo-q8_0.gguf",
        url: "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-q8_0.gguf",
        size_bytes: 6_185_468_096,
        kind: ModelKind::AudioEngine,
        subdir: "",
        description: "Canzoni complete stereo 48kHz con voce e testo cantato (italiano incluso, 1.7x real-time su 8 GB VRAM).",
        recommended_steps: None,
        recommended_cfg: None,
        default_weight: None,
    },
    CatalogSpec {
        id: "qwen3_tts_17b_customvoice_q8",
        name: "Qwen3-TTS 1.7B CustomVoice (Parlato & Dialoghi 9 Voci · Q8_0)",
        filename: "qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf",
        url: "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf",
        size_bytes: 2_817_055_200,
        kind: ModelKind::AudioEngine,
        subdir: "",
        description: "Parlato espressivo e conversazioni multi-voce in italiano/10 lingue con regia emotiva (--instruct), ~4x real-time su 8 GB VRAM.",
        recommended_steps: None,
        recommended_cfg: None,
        default_weight: None,
    },
    CatalogSpec {
        id: "kokoro_82m_multilingual_q8",
        name: "Kokoro 82M Multilingual (TTS Leggero & Dialogo · Q8_0)",
        filename: "kokoro-82m-multilingual-q8_0.gguf",
        url: "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Kokoro-82M-GGUF/kokoro-82m-multilingual-q8_0.gguf",
        size_bytes: 932_617_696,
        kind: ModelKind::AudioEngine,
        subdir: "",
        description: "Parlato veloce e ultra-leggero (<1.5 GB VRAM, 7-17x real-time) con voci IT if_sara/im_nicola (richiede libespeak-ng1 di sistema).",
        recommended_steps: None,
        recommended_cfg: None,
        default_weight: None,
    },
    CatalogSpec {
        id: "talkinghead_realtime_f16",
        name: "Ampixa TalkingHead Realtime (Ritratto Parlante · F16)",
        filename: "talkinghead-realtime-f16.gguf",
        url: "https://huggingface.co/audio-cpp/TalkingHead-GGUF/resolve/main/talkinghead-realtime-f16.gguf",
        size_bytes: 195_399_872,
        kind: ModelKind::VideoEngine,
        subdir: "",
        description: "Anima un ritratto con parlato audio in 25 fps (~1.1 GB VRAM). Veloce e leggero, compatibile con GPU CUDA.",
        recommended_steps: None,
        recommended_cfg: None,
        default_weight: None,
    },
    CatalogSpec {
        id: "ditto_f16",
        name: "DITTO TalkingHead (Ritratto Parlante Alta Fedeltà · F16)",
        filename: "ditto-f16.gguf",
        url: "https://huggingface.co/audio-cpp/DITTO-GGUF/resolve/main/ditto-f16.gguf",
        size_bytes: 1_293_186_816,
        kind: ModelKind::VideoEngine,
        subdir: "",
        description: "Animazione facciale e labiale ad alta fedeltà (50 step DDIM, 25 fps, ~2.5 GB VRAM con cuDNN). Richiede audio.cpp compilato con cuDNN.",
        recommended_steps: None,
        recommended_cfg: None,
        default_weight: None,
    },
];

/// Companion weights stored in `models_dir` that must not appear as image checkpoints.
const NON_CHECKPOINT_SAFETENSORS: &[&str] = &[
    "sdxl_vae.safetensors",
    "wan_2.1_vae.safetensors",
    "wan2.2_vae.safetensors",
    "flux2-vae.safetensors",
];

#[derive(Debug, Clone, Default)]
struct DownloadState {
    status: Option<InstallStatus>,
    downloaded_bytes: u64,
    total_bytes: u64,
    error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub filename: String,
    pub stem: String,
    pub kind: ModelKind,
    pub description: String,
    pub size_bytes: u64,
    pub downloaded_bytes: u64,
    pub progress_pct: u8,
    pub status: InstallStatus,
    pub installed: bool,
    pub custom: bool,
    pub recommended_steps: Option<u32>,
    pub recommended_cfg: Option<f32>,
    pub default_weight: Option<f32>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelsListResponse {
    pub models: Vec<ModelInfo>,
    pub default_checkpoint: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InstallModelRequest {
    pub id: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct InstallModelResponse {
    pub id: String,
    pub status: InstallStatus,
    pub message: String,
}

/// Validates a model or LoRA `.safetensors` filename to block traversal and SD-CLI prompt-tag injection.
pub fn is_safe_safetensors_name(name: &str) -> bool {
    has_safe_weight_chars(name) && name.ends_with(".safetensors")
}

/// Validates an image checkpoint filename (`.safetensors` or `.gguf`) against traversal and tag injection.
pub fn is_safe_checkpoint_name(name: &str) -> bool {
    has_safe_weight_chars(name) && (name.ends_with(".safetensors") || name.ends_with(".gguf"))
}

fn has_safe_weight_chars(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && !name.starts_with('.')
        && !name.contains("..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Returns true when the checkpoint filename targets Black Forest Labs' FLUX.3 architecture.
pub fn is_flux3_checkpoint(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.starts_with("flux3") || low.starts_with("flux-3")
}

pub fn safetensors_stem(filename: &str) -> &str {
    filename
        .strip_suffix(".safetensors")
        .or_else(|| filename.strip_suffix(".gguf"))
        .unwrap_or(filename)
}

pub fn target_path_for_spec(models_dir: &Path, spec: &CatalogSpec) -> PathBuf {
    if spec.subdir.is_empty() {
        models_dir.join(spec.filename)
    } else {
        models_dir.join(spec.subdir).join(spec.filename)
    }
}

pub fn resolve_default_image_checkpoint(models_dir: &Path) -> Option<String> {
    let realvis = "RealVisXL_V5.0_Lightning_fp16.safetensors";
    if models_dir.join(realvis).is_file() {
        return Some(realvis.to_string());
    }
    let turbo = "sd_xl_turbo_1.0_fp16.safetensors";
    if models_dir.join(turbo).is_file() {
        return Some(turbo.to_string());
    }
    let flux3 = "flux3-image-klein-Q4_K.gguf";
    if models_dir.join(flux3).is_file() {
        return Some(flux3.to_string());
    }
    discover_custom_safetensors(models_dir, true).into_iter().next().map(|(f, _)| f)
}

fn discover_custom_safetensors(dir: &Path, skip_companions: bool) -> Vec<(String, u64)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !is_safe_safetensors_name(fname) {
            continue;
        }
        if skip_companions && NON_CHECKPOINT_SAFETENSORS.contains(&fname) {
            continue;
        }
        let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
        found.push((fname.to_string(), size));
    }
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

pub struct ModelManager {
    models_dir: PathBuf,
    client: reqwest::Client,
    downloads: Mutex<HashMap<String, DownloadState>>,
}

impl ModelManager {
    pub fn new(models_dir: PathBuf) -> Arc<Self> {
        let client = reqwest::Client::builder()
            .user_agent(concat!("fooocus-studio/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(std::time::Duration::from_secs(30))
            .read_timeout(std::time::Duration::from_secs(120))
            .build()
            .expect("reqwest client build");
        Arc::new(Self {
            models_dir,
            client,
            downloads: Mutex::new(HashMap::new()),
        })
    }

    pub async fn list_models(&self) -> ModelsListResponse {
        let dl_map = self.downloads.lock().await.clone();
        let mut models = Vec::new();
        let mut known_ckpts = HashSet::new();
        let mut known_loras = HashSet::new();

        for spec in CURATED_MODELS {
            match spec.kind {
                ModelKind::Checkpoint => {
                    known_ckpts.insert(spec.filename);
                }
                ModelKind::Lora => {
                    known_loras.insert(spec.filename);
                }
                ModelKind::VideoEngine | ModelKind::AudioEngine | ModelKind::Companion => {}
            }

            let path = target_path_for_spec(&self.models_dir, spec);
            let on_disk_bytes = tokio::fs::metadata(&path)
                .await
                .ok()
                .filter(|m| m.is_file())
                .map(|m| m.len());
            let installed = on_disk_bytes.is_some();

            let ds = dl_map.get(spec.id);
            let (status, downloaded_bytes, total_bytes, progress_pct, error) = match ds {
                Some(state) if state.status == Some(InstallStatus::Downloading) => {
                    let tot = if state.total_bytes > 0 {
                        state.total_bytes
                    } else {
                        spec.size_bytes
                    };
                    let pct = state
                        .downloaded_bytes
                        .saturating_mul(100)
                        .checked_div(tot)
                        .unwrap_or(0)
                        .min(99) as u8;
                    (
                        InstallStatus::Downloading,
                        state.downloaded_bytes,
                        tot,
                        pct,
                        None,
                    )
                }
                Some(state) if state.status == Some(InstallStatus::Failed) && !installed => (
                    InstallStatus::Failed,
                    0,
                    spec.size_bytes,
                    0,
                    state.error.clone(),
                ),
                _ if installed => {
                    let sz = on_disk_bytes.unwrap_or(spec.size_bytes);
                    (InstallStatus::Installed, sz, sz, 100, None)
                }
                _ => (InstallStatus::Available, 0, spec.size_bytes, 0, None),
            };

            models.push(ModelInfo {
                id: spec.id.to_string(),
                name: spec.name.to_string(),
                filename: spec.filename.to_string(),
                stem: safetensors_stem(spec.filename).to_string(),
                kind: spec.kind,
                description: spec.description.to_string(),
                size_bytes: total_bytes,
                downloaded_bytes,
                progress_pct,
                status,
                installed,
                custom: false,
                recommended_steps: spec.recommended_steps,
                recommended_cfg: spec.recommended_cfg,
                default_weight: spec.default_weight,
                error,
            });
        }

        for (fname, sz) in discover_custom_safetensors(&self.models_dir, true) {
            if !known_ckpts.contains(fname.as_str()) {
                let stem = safetensors_stem(&fname).to_string();
                models.push(ModelInfo {
                    id: format!("custom_ckpt_{stem}"),
                    name: stem.clone(),
                    filename: fname,
                    stem,
                    kind: ModelKind::Checkpoint,
                    description: "Checkpoint locale personalizzato.".to_string(),
                    size_bytes: sz,
                    downloaded_bytes: sz,
                    progress_pct: 100,
                    status: InstallStatus::Installed,
                    installed: true,
                    custom: true,
                    recommended_steps: Some(6),
                    recommended_cfg: Some(2.0),
                    default_weight: None,
                    error: None,
                });
            }
        }

        for (fname, sz) in discover_custom_safetensors(&self.models_dir.join("loras"), false) {
            if !known_loras.contains(fname.as_str()) {
                let stem = safetensors_stem(&fname).to_string();
                models.push(ModelInfo {
                    id: format!("custom_lora_{stem}"),
                    name: stem.clone(),
                    filename: fname,
                    stem,
                    kind: ModelKind::Lora,
                    description: "LoRA locale personalizzato.".to_string(),
                    size_bytes: sz,
                    downloaded_bytes: sz,
                    progress_pct: 100,
                    status: InstallStatus::Installed,
                    installed: true,
                    custom: true,
                    recommended_steps: None,
                    recommended_cfg: None,
                    default_weight: Some(0.6),
                    error: None,
                });
            }
        }

        ModelsListResponse {
            models,
            default_checkpoint: resolve_default_image_checkpoint(&self.models_dir),
        }
    }

    pub async fn start_install(self: &Arc<Self>, id: &str) -> Result<InstallModelResponse, String> {
        let spec = CURATED_MODELS
            .iter()
            .find(|s| s.id == id)
            .ok_or_else(|| format!("Modello sconosciuto nel catalogo: {id}"))?;

        let dest = target_path_for_spec(&self.models_dir, spec);
        if tokio::fs::metadata(&dest)
            .await
            .ok()
            .is_some_and(|m| m.is_file())
        {
            return Ok(InstallModelResponse {
                id: spec.id.to_string(),
                status: InstallStatus::Installed,
                message: format!("{} già installato.", spec.name),
            });
        }

        {
            let mut map = self.downloads.lock().await;
            if let Some(prev) = map.get(spec.id) {
                if prev.status == Some(InstallStatus::Downloading) {
                    return Err(format!("Download di {} già in corso.", spec.name));
                }
            }
            map.insert(
                spec.id.to_string(),
                DownloadState {
                    status: Some(InstallStatus::Downloading),
                    downloaded_bytes: 0,
                    total_bytes: spec.size_bytes,
                    error: None,
                },
            );
        }

        let manager = Arc::clone(self);
        tokio::spawn(async move {
            if let Err(err) = manager.run_download(spec, &dest).await {
                let mut map = manager.downloads.lock().await;
                map.insert(
                    spec.id.to_string(),
                    DownloadState {
                        status: Some(InstallStatus::Failed),
                        downloaded_bytes: 0,
                        total_bytes: spec.size_bytes,
                        error: Some(err),
                    },
                );
            }
        });

        Ok(InstallModelResponse {
            id: spec.id.to_string(),
            status: InstallStatus::Downloading,
            message: format!("Download di {} avviato.", spec.name),
        })
    }

    async fn run_download(&self, spec: &CatalogSpec, dest: &Path) -> Result<(), String> {
        if let Some(parent) = dest.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| format!("Impossibile creare cartella modelli: {e}"))?;
        }
        let part_path = PathBuf::from(format!("{}.part", dest.to_string_lossy()));

        let resp = self
            .client
            .get(spec.url)
            .send()
            .await
            .map_err(|e| format!("Richiesta download fallita: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {} da Hugging Face", resp.status()));
        }

        let expected_bytes = resp.content_length();
        let total_bytes = expected_bytes.unwrap_or(spec.size_bytes);
        {
            let mut map = self.downloads.lock().await;
            if let Some(st) = map.get_mut(spec.id) {
                st.total_bytes = total_bytes;
            }
        }

        let mut file = tokio::fs::File::create(&part_path)
            .await
            .map_err(|e| format!("Creazione file temporaneo fallita: {e}"))?;

        let mut stream = resp.bytes_stream();
        let mut downloaded: u64 = 0;
        let mut last_report: u64 = 0;

        while let Some(chunk_res) = stream.next().await {
            let chunk = match chunk_res {
                Ok(c) => c,
                Err(e) => {
                    let _ = tokio::fs::remove_file(&part_path).await;
                    return Err(format!("Errore stream rete: {e}"));
                }
            };
            if let Err(e) = file.write_all(&chunk).await {
                let _ = tokio::fs::remove_file(&part_path).await;
                return Err(format!("Errore scrittura disco: {e}"));
            }
            downloaded += chunk.len() as u64;
            if downloaded - last_report >= 512 * 1024 || downloaded == total_bytes {
                last_report = downloaded;
                let mut map = self.downloads.lock().await;
                if let Some(st) = map.get_mut(spec.id) {
                    st.downloaded_bytes = downloaded;
                    st.total_bytes = total_bytes;
                }
            }
        }

        file.flush()
            .await
            .map_err(|e| format!("Flush su disco fallito: {e}"))?;
        drop(file);

        if downloaded < 1024 {
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err("File scaricato troppo piccolo o corrotto.".to_string());
        }
        if let Some(expected) = expected_bytes {
            if downloaded != expected {
                let _ = tokio::fs::remove_file(&part_path).await;
                return Err(format!(
                    "Download incompleto: ricevuti {downloaded} byte su {expected} attesi."
                ));
            }
        }

        tokio::fs::rename(&part_path, dest)
            .await
            .map_err(|e| format!("Rinomina finale fallita: {e}"))?;

        let mut map = self.downloads.lock().await;
        map.insert(
            spec.id.to_string(),
            DownloadState {
                status: Some(InstallStatus::Installed),
                downloaded_bytes: downloaded,
                total_bytes: downloaded,
                error: None,
            },
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_safetensors_filenames_strictly() {
        assert!(is_safe_safetensors_name("RealVisXL_V5.0_Lightning_fp16.safetensors"));
        assert!(is_safe_safetensors_name("add-detail-xl.safetensors"));
        assert!(!is_safe_safetensors_name("flux3-image-klein-Q4_K.gguf"));
        assert!(!is_safe_safetensors_name("../evil.safetensors"));
        assert!(!is_safe_safetensors_name("sub/model.safetensors"));
        assert!(!is_safe_safetensors_name("bad<lora:1>.safetensors"));
        assert!(!is_safe_safetensors_name("model.ckpt"));
        assert!(!is_safe_safetensors_name(""));

        assert!(is_safe_checkpoint_name("flux3-image-klein-Q4_K.gguf"));
        assert!(is_safe_checkpoint_name("RealVisXL_V5.0_Lightning_fp16.safetensors"));
        assert!(!is_safe_checkpoint_name("../evil.gguf"));
        assert!(!is_safe_checkpoint_name("model.ckpt"));

        assert!(is_flux3_checkpoint("flux3-image-klein-Q4_K.gguf"));
        assert!(is_flux3_checkpoint("FLUX-3-dev.safetensors"));
        assert!(!is_flux3_checkpoint("RealVisXL_V5.0_Lightning_fp16.safetensors"));
    }

    #[test]
    fn curated_catalog_has_valid_entries_and_subdirs() {
        assert_eq!(CURATED_MODELS.len(), 20);
        assert!(CURATED_MODELS.iter().any(|m| m.id == "talkinghead_realtime_f16" && m.kind == ModelKind::VideoEngine));
        assert!(CURATED_MODELS.iter().any(|m| m.id == "ditto_f16" && m.kind == ModelKind::VideoEngine));
        for spec in CURATED_MODELS {
            assert!(spec.url.starts_with("https://huggingface.co/"));
            match spec.kind {
                ModelKind::Checkpoint => {
                    assert!(is_safe_checkpoint_name(spec.filename));
                    assert_eq!(spec.subdir, "");
                }
                ModelKind::Lora => {
                    assert!(is_safe_safetensors_name(spec.filename));
                    assert_eq!(spec.subdir, "loras");
                }
                ModelKind::VideoEngine | ModelKind::AudioEngine | ModelKind::Companion => {
                    assert!(
                        spec.filename.ends_with(".gguf") || is_safe_safetensors_name(spec.filename),
                        "unexpected extension: {}",
                        spec.filename
                    );
                    assert_eq!(spec.subdir, "");
                }
            }
        }
    }

    #[tokio::test]
    async fn discovers_custom_models_and_prefers_realvis_default() {
        let tmp = std::env::temp_dir().join(format!("fs_cat_test_{}", uuid::Uuid::new_v4()));
        let loras_dir = tmp.join("loras");
        std::fs::create_dir_all(&loras_dir).unwrap();
        std::fs::write(tmp.join("sdxl_vae.safetensors"), b"vae").unwrap();
        std::fs::write(tmp.join("sd_xl_turbo_1.0_fp16.safetensors"), b"turbo").unwrap();
        std::fs::write(tmp.join("RealVisXL_V5.0_Lightning_fp16.safetensors"), b"realvis").unwrap();
        std::fs::write(tmp.join("custom_photo.safetensors"), b"custom").unwrap();
        std::fs::write(loras_dir.join("add-detail-xl.safetensors"), b"detail").unwrap();
        std::fs::write(loras_dir.join("my_skin_lora.safetensors"), b"skin").unwrap();

        let mgr = ModelManager::new(tmp.clone());
        let list = mgr.list_models().await;
        assert_eq!(
            list.default_checkpoint.as_deref(),
            Some("RealVisXL_V5.0_Lightning_fp16.safetensors")
        );
        assert!(list.models.iter().any(|m| m.filename == "custom_photo.safetensors" && m.custom));
        assert!(list.models.iter().any(|m| m.filename == "my_skin_lora.safetensors" && m.custom));
        assert!(!list
            .models
            .iter()
            .any(|m| m.filename == "sdxl_vae.safetensors" && m.kind == ModelKind::Checkpoint));
        assert!(list.models.iter().any(|m| {
            m.filename == "sdxl_vae.safetensors" && m.kind == ModelKind::Companion && m.installed
        }));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
