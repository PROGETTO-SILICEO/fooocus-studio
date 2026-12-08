use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::process::Command;

pub const DEFAULT_IMAGE_NEGATIVE: &str = "deformed, mutated, disfigured, extra limbs, extra fingers, fused fingers, poorly drawn hands, poorly drawn face, bad anatomy, asymmetrical eyes, double body, duplicate limbs, watermark, text, blurry, low quality";
pub const DEFAULT_VIDEO_NEGATIVE: &str = "static, frozen, blurry, distorted anatomy, extra limbs, flickering, artifacts, low quality";

#[derive(Debug, Clone)]
pub struct OptimizerConfig {
    pub llm_url: String,
    pub llm_model: String,
    pub llama_cli: Option<PathBuf>,
    pub llama_model: Option<PathBuf>,
}

impl OptimizerConfig {
    pub fn has_local_cpu_llm(&self) -> bool {
        self.llama_cli.as_deref().is_some_and(Path::is_file)
            && self.llama_model.as_deref().is_some_and(Path::is_file)
    }

    pub fn is_configured(&self) -> bool {
        self.has_local_cpu_llm() || !self.llm_url.trim().is_empty()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct OptimizeRequest {
    pub prompt: String,
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default = "default_style")]
    pub style_id: String,
    #[serde(default)]
    pub audio_engine: Option<String>,
    #[serde(default)]
    pub tts_voice: Option<String>,
}

fn default_mode() -> String {
    "image".to_string()
}

fn default_style() -> String {
    "photoreal".to_string()
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct OptimizeResponse {
    pub prompt: String,
    pub negative_prompt: String,
    pub source: String,
}

/// Merges a baseline negative prompt with user-supplied negative tags without duplicates.
pub fn merge_negative(user_neg: &str, baseline: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut seen: Vec<String> = Vec::new();

    for src in [user_neg, baseline] {
        for raw in src.split(',') {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let key = trimmed.to_ascii_lowercase();
            if !seen.contains(&key) {
                seen.push(key);
                parts.push(trimmed.to_string());
            }
        }
    }
    parts.join(", ")
}

/// Strips optional `<think>...</think>` blocks and markdown fences, then parses `{"prompt","negative_prompt"}`.
pub fn parse_llm_json(raw: &str) -> Option<(String, String)> {
    let mut text = raw.trim().to_string();
    while let Some(start) = text.find("<think>") {
        if let Some(end) = text[start..].find("</think>") {
            text.replace_range(start..start + end + "</think>".len(), "");
        } else {
            text.truncate(start);
            break;
        }
    }

    let trimmed = text.trim();
    // Try every '{' from the last candidate backwards so banner noise cannot fool the parser.
    for (start, ch) in trimmed.char_indices().rev() {
        if ch != '{' {
            continue;
        }
        let Some(end_rel) = trimmed[start..].rfind('}') else {
            continue;
        };
        let slice = &trimmed[start..=start + end_rel];
        let Ok(val) = serde_json::from_str::<serde_json::Value>(slice) else {
            continue;
        };
        let Some(prompt) = val.get("prompt").and_then(|v| v.as_str()).map(str::trim) else {
            continue;
        };
        if prompt.is_empty() {
            continue;
        }
        let neg = val
            .get("negative_prompt")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        return Some((prompt.to_string(), neg));
    }
    None
}

/// Preserves visual prompts untouched when no LLM is reachable, or applies deterministic
/// 4-axis Voice Directing formatting for TTS scripts.
pub fn offline_optimize(req: &OptimizeRequest) -> OptimizeResponse {
    let mode_low = req.mode.trim().to_ascii_lowercase();
    if mode_low == "tts" {
        return OptimizeResponse {
            prompt: direct_tts_script(
                req.prompt.trim(),
                req.audio_engine.as_deref(),
                req.tts_voice.as_deref(),
            ),
            negative_prompt: String::new(),
            source: "voice-director".to_string(),
        };
    }
    let default_neg = match mode_low.as_str() {
        "audio" => "",
        "video" => DEFAULT_VIDEO_NEGATIVE,
        _ => DEFAULT_IMAGE_NEGATIVE,
    };
    OptimizeResponse {
        prompt: req.prompt.trim().to_string(),
        negative_prompt: default_neg.to_string(),
        source: "offline".to_string(),
    }
}

const FEMALE_NAMES: &[&str] = &[
    "sara", "sarah", "anna", "elena", "giulia", "chiara", "sofia", "sophia", "laura", "marta",
    "lucia", "paola", "silvia", "francesca", "beatrice", "federica", "alice", "aurora", "noemi",
    "valentina", "veronica", "claudia", "miriam", "diana", "serena", "vivian", "sohee",
    "ono_anna", "nova", "silicea", "mira", "narratrice",
];

fn is_likely_female_name(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    if FEMALE_NAMES.contains(&low.as_str()) {
        return true;
    }
    if matches!(
        low.as_str(),
        "luca" | "andrea" | "mattia" | "nicola" | "elìa" | "elia" | "eneas" | "enea" | "ryan"
            | "aiden" | "dylan" | "eric" | "uncle_fu"
    ) {
        return false;
    }
    low.ends_with('a')
}

fn acting_direction_from_cues(cue_raw: &str, spoken_text: &str) -> String {
    let cue = cue_raw.to_ascii_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| cue.contains(w));

    let is_whisper = has(&["sussurr", "piano", "sottovoce", "whisper", "hush", "susurr"]);
    let is_worried = has(&[
        "preoccupat", "teso", "tesa", "ansios", "paura", "spavent", "nervos", "worried",
        "anxious", "tense", "suspense",
    ]);
    let is_surprised = has(&["sorpres", "stupit", "incredul", "meravigl", "surpris", "astonish"]);
    let is_happy = has(&[
        "entusiast", "felic", "gioios", "content", "sorrid", "alleg", "excited", "happy",
        "smiling", "joy",
    ]);
    let is_angry = has(&[
        "arrabbiat", "furios", "irritat", "sever", "rabbia", "angry", "furious", "hostile",
    ]);
    let is_ironic = has(&["ironic", "sarcastic", "divertit", "scherz", "irony", "witty", "playful"]);
    let is_sad = has(&[
        "trist", "malincon", "piang", "abbattut", "dolc", "sad", "melanchol", "heartbroken",
    ]);
    let is_authoritative = has(&["autorevol", "ferm", "comand", "serio", "seria", "authorit", "command"]);
    let is_calm = has(&["calm", "tranquill", "rassicur", "narrat", "soave", "gentle", "warm"]);

    if is_whisper && is_worried {
        return "hushed tense near-whisper, anxious worried delivery, slow deliberate micro-pauses before key words".into();
    }
    if is_whisper {
        return "hushed intimate whisper, low breathy voice, careful slow pacing with close-mic warmth".into();
    }
    if is_worried {
        return "tense worried tone, strained anxious delivery, quick uneven rhythm with sharp rising inflection".into();
    }
    if is_surprised {
        return "genuinely startled and curious, lifted bright pitch, lively rising inflection at clause endings".into();
    }
    if is_angry {
        return "quietly furious and intense, tight restrained delivery, firm steady downward cadence".into();
    }
    if is_ironic {
        return "dry witty ironic tone, relaxed unhurried rhythm with playful subtle upward inflection".into();
    }
    if is_happy {
        return "bright warm smiling voice, genuinely enthusiastic energy, lively conversational pacing".into();
    }
    if is_sad {
        return "soft melancholic tone, gentle trailing breath, slow unhurried pace with quiet emotional weight".into();
    }
    if is_authoritative {
        return "deep commanding authoritative voice, steady unyielding downward cadence and crisp articulation".into();
    }
    if is_calm {
        return "warm composed voice, unhurried reassuring pacing with gentle melodic cadence".into();
    }

    let trimmed = spoken_text.trim();
    if trimmed.ends_with('?') {
        "warm inquisitive conversational tone, natural pacing with clear rising inflection at the end".into()
    } else if trimmed.ends_with('!') {
        "energetic expressive delivery, bright warm tone with emphasized lively inflection".into()
    } else if trimmed.contains("...") {
        "reflective hesitant tone, measured slow pace with natural thoughtful pauses".into()
    } else {
        "natural warm conversational delivery, clear articulation and balanced steady cadence".into()
    }
}

/// Formats free-form dialogue lines or monologues into `[Name | Voice | 4-axis EN direction]: spoken text`
/// without translating or altering the user's spoken words.
pub fn direct_tts_script(
    input: &str,
    audio_engine: Option<&str>,
    default_voice: Option<&str>,
) -> String {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let is_kokoro = audio_engine.is_some_and(|e| e.eq_ignore_ascii_case("kokoro_tts"));
    let fallback_voice = default_voice
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(if is_kokoro { "if_sara" } else { "Serena" });

    let female_palette: &[&str] = if is_kokoro {
        &["if_sara"]
    } else {
        &["Serena", "Vivian", "Sohee", "Ono_Anna"]
    };
    let male_palette: &[&str] = if is_kokoro {
        &["im_nicola"]
    } else {
        &["Ryan", "Aiden", "Eric", "Dylan", "Uncle_Fu"]
    };
    let mut voice_map: Vec<(String, String)> = Vec::new();
    let mut f_idx = 0usize;
    let mut m_idx = 0usize;
    let mut lines_out: Vec<String> = Vec::new();

    for raw in trimmed.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        // Keep already structured `[...]: ...` lines intact.
        if line.starts_with('[') && line.contains("]:") {
            lines_out.push(line.to_string());
            continue;
        }

        let mut assigned_speaker: Option<(String, String, String)> = None;
        if let Some(colon_idx) = line.find(':') {
            if colon_idx > 0 && colon_idx <= 48 {
                let left = line[..colon_idx].trim();
                let spoken = line[colon_idx + 1..].trim();
                let words: Vec<&str> = left.split_whitespace().collect();
                let first_is_name = words
                    .first()
                    .is_some_and(|w| w.chars().any(char::is_alphabetic));
                if !spoken.is_empty() && first_is_name && words.len() <= 5 {
                    let char_name = words[0];
                    let cue = if words.len() > 1 {
                        words[1..].join(" ")
                    } else {
                        String::new()
                    };
                    let key = char_name.to_ascii_lowercase();
                    let voice = if let Some((_, v)) = voice_map.iter().find(|(k, _)| k == &key) {
                        v.clone()
                    } else {
                        let chosen = if is_likely_female_name(char_name) {
                            let v = female_palette[f_idx % female_palette.len()];
                            f_idx += 1;
                            v.to_string()
                        } else {
                            let v = male_palette[m_idx % male_palette.len()];
                            m_idx += 1;
                            v.to_string()
                        };
                        voice_map.push((key, chosen.clone()));
                        chosen
                    };
                    let dir = acting_direction_from_cues(&cue, spoken);
                    assigned_speaker = Some((char_name.to_string(), voice, dir));
                    let s = assigned_speaker.as_ref().expect("assigned");
                    if is_kokoro {
                        lines_out.push(format!("[{} | {}]: {}", s.0, s.1, spoken));
                    } else {
                        lines_out.push(format!("[{} | {} | {}]: {}", s.0, s.1, s.2, spoken));
                    }
                }
            }
        }
        if assigned_speaker.is_none() {
            if is_kokoro {
                lines_out.push(format!("[{fallback_voice}]: {line}"));
            } else {
                let dir = acting_direction_from_cues("", line);
                lines_out.push(format!("[Voce | {fallback_voice} | {dir}]: {line}"));
            }
        }
    }

    lines_out.join("\n")
}

fn system_prompt_for_mode(mode: &str) -> &'static str {
    match mode {
        "tts" => "You are a voice acting director. Rewrite each turn as [Character | Voice | short English acting direction]: exact original spoken words. Available voices: Ryan, Serena, Aiden, Vivian, Dylan, Sohee, Eric, Ono_Anna, Uncle_Fu. Keep every spoken line in its ORIGINAL language. Reply ONLY with valid JSON: {\"prompt\":\"...\",\"negative_prompt\":\"\"}.",
        "audio" => "You are an expert music and sound effects prompt engineer for Stable Audio 3 and ACE-Step. Rewrite the user's idea into clear concise English tags covering genre, mood, instruments, vocal/instrumental style, and tempo (e.g. BPM). Reply ONLY with raw JSON: {\"prompt\":\"...\",\"negative_prompt\":\"\"}.",
        "video" => "You are an expert Wan 2.1 / Wan 2.2 video prompt translator and optimizer. Translate the user's idea into clear cinematic English (under 65 words) preserving every subject, gender, clothing, and place accurately, while adding smooth gentle motion, camera steadiness, and natural lighting. Reply ONLY with raw JSON: {\"prompt\":\"...\",\"negative_prompt\":\"...\"}.",
        _ => "You are an expert SDXL photographic prompt translator and optimizer. Translate the user's idea into crisp natural English (under 65 words) preserving gender, clothing (e.g. woman in evening gown, man in tailored tuxedo), names, and scene accurately. Add realistic framing and studio/natural lighting. Reply ONLY with raw JSON: {\"prompt\":\"...\",\"negative_prompt\":\"...\"} including strong anatomy negative terms (extra limbs, deformed hands, bad anatomy).",
    }
}

async fn try_local_cpu_llama(
    cli: &Path,
    model: &Path,
    sys_prompt: &str,
    user_msg: &str,
    max_tokens: u32,
) -> Option<(String, String)> {
    let max_tok_str = max_tokens.to_string();
    let mut cmd = Command::new(cli);
    cmd.args([
        "-m",
        &model.to_string_lossy(),
        "-ngl",
        "0",
        "-c",
        "1024",
        "-n",
        &max_tok_str,
        "--temp",
        "0.3",
        "--reasoning-budget",
        "0",
        "--no-display-prompt",
        "--single-turn",
        "-sys",
        sys_prompt,
        "-p",
        user_msg,
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .kill_on_drop(true);

    if let Some(lib_dir) = cli.parent() {
        let ld_val = match std::env::var("LD_LIBRARY_PATH") {
            Ok(prev) if !prev.is_empty() => format!("{}:{prev}", lib_dir.display()),
            _ => lib_dir.display().to_string(),
        };
        cmd.env("LD_LIBRARY_PATH", ld_val);
    }

    let output = tokio::time::timeout(Duration::from_secs(75), cmd.output())
        .await
        .ok()?
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_llm_json(&stdout)
}

async fn try_http_llm(
    llm_url: &str,
    llm_model: &str,
    sys_prompt: &str,
    user_msg: &str,
    max_tokens: u32,
) -> Option<(String, String)> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .ok()?;
    let payload = json!({
        "model": llm_model,
        "messages": [
            { "role": "system", "content": sys_prompt },
            { "role": "user", "content": user_msg }
        ],
        "temperature": 0.3,
        "max_tokens": max_tokens
    });

    let resp = client.post(llm_url).json(&payload).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let body = resp.json::<serde_json::Value>().await.ok()?;
    let content = body.pointer("/choices/0/message/content")?.as_str()?;
    parse_llm_json(content)
}

pub async fn optimize_prompt(cfg: &OptimizerConfig, req: &OptimizeRequest) -> OptimizeResponse {
    let trimmed = req.prompt.trim();
    if trimmed.is_empty() {
        return offline_optimize(req);
    }

    let mode_low = req.mode.trim().to_ascii_lowercase();
    let is_audio_or_tts = matches!(mode_low.as_str(), "tts" | "audio");
    let baseline_neg = match mode_low.as_str() {
        "tts" | "audio" => "",
        "video" => DEFAULT_VIDEO_NEGATIVE,
        _ => DEFAULT_IMAGE_NEGATIVE,
    };
    let sys_prompt = system_prompt_for_mode(&mode_low);
    let user_msg = if mode_low == "tts" {
        format!("Dialogue:\n{trimmed}")
    } else {
        format!("Style: {}\nIdea: {}", req.style_id, trimmed)
    };
    let llama_max_tokens = if mode_low == "tts" { 320 } else { 180 };
    let http_max_tokens = if mode_low == "tts" { 360 } else { 260 };

    if let (Some(cli), Some(model)) = (&cfg.llama_cli, &cfg.llama_model) {
        if cli.is_file() && model.is_file() {
            if let Some((opt_prompt, opt_neg)) =
                try_local_cpu_llama(cli, model, sys_prompt, &user_msg, llama_max_tokens).await
            {
                if mode_low != "tts" || opt_prompt.contains("]:") {
                    return OptimizeResponse {
                        prompt: opt_prompt,
                        negative_prompt: if is_audio_or_tts {
                            String::new()
                        } else {
                            merge_negative(&opt_neg, baseline_neg)
                        },
                        source: "llm-cpu".to_string(),
                    };
                }
            }
        }
    }

    if !cfg.llm_url.trim().is_empty() {
        if let Some((opt_prompt, opt_neg)) =
            try_http_llm(&cfg.llm_url, &cfg.llm_model, sys_prompt, &user_msg, http_max_tokens).await
        {
            if mode_low != "tts" || opt_prompt.contains("]:") {
                return OptimizeResponse {
                    prompt: opt_prompt,
                    negative_prompt: if is_audio_or_tts {
                        String::new()
                    } else {
                        merge_negative(&opt_neg, baseline_neg)
                    },
                    source: "llm".to_string(),
                };
            }
        }
    }

    offline_optimize(req)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_think_tags_and_code_fences_from_llm_json() {
        let raw = r#"<think>Let me translate this cleanly.</think>
```json
{"prompt": "full body portrait of a woman on a stage", "negative_prompt": "extra fingers, bad hands"}
```"#;
        let (p, n) = parse_llm_json(raw).expect("valid json");
        assert_eq!(p, "full body portrait of a woman on a stage");
        assert_eq!(n, "extra fingers, bad hands");
    }

    #[test]
    fn parses_json_from_llama_cli_banner_output() {
        let raw = r#"
Loading model... | - \ |

> palco di festival con 2 presentatori

|   ```json
{
  "prompt": "A photograph on the festival stage with two presenters, a woman in an evening gown and a man in a tailored tuxedo, warm studio lighting, 85mm lens.",
  "negative_prompt": "blurry, deformed faces, extra limbs"
}
```

[ Prompt: 294,2 t/s | Generation: 11,7 t/s ]
Exiting...
"#;
        let (p, n) = parse_llm_json(raw).expect("valid json from banner");
        assert!(p.contains("festival stage"));
        assert!(p.contains("tailored tuxedo"));
        assert_eq!(n, "blurry, deformed faces, extra limbs");
    }

    #[test]
    fn merges_negative_prompts_without_duplicates() {
        let merged = merge_negative("Extra Limbs, low quality, my tag", DEFAULT_IMAGE_NEGATIVE);
        assert!(merged.starts_with("Extra Limbs, low quality, my tag, deformed"));
        assert_eq!(merged.matches("extra limbs").count(), 0);
    }

    #[test]
    fn offline_fallback_preserves_prompt_untouched_and_adds_anatomy_negative() {
        let original = "palco di festival con 2 presentatori, una donna in abito da sera";
        let res = offline_optimize(&OptimizeRequest {
            prompt: original.into(),
            mode: "image".into(),
            style_id: "photoreal".into(),
            audio_engine: None,
            tts_voice: None,
        });
        assert_eq!(res.source, "offline");
        assert_eq!(res.prompt, original);
        assert!(res.negative_prompt.contains("extra limbs"));
    }

    #[test]
    fn tts_and_audio_modes_skip_visual_negatives_and_use_voice_director_prompt() {
        let tts_res = offline_optimize(&OptimizeRequest {
            prompt: "Marco sussurra preoccupato: hai sentito quel rumore?\nSara risponde sorpresa: no, cosa era?".into(),
            mode: "tts".into(),
            style_id: "none".into(),
            audio_engine: Some("qwen3_tts".into()),
            tts_voice: Some("Ryan".into()),
        });
        assert_eq!(tts_res.source, "voice-director");
        assert!(tts_res.negative_prompt.is_empty());
        assert!(tts_res.prompt.contains("[Marco | Ryan |"));
        assert!(tts_res.prompt.contains("whisper"));
        assert!(tts_res.prompt.contains("]: hai sentito quel rumore?"));
        assert!(tts_res.prompt.contains("[Sara | Serena |"));
        assert!(tts_res.prompt.contains("startled"));
        assert!(tts_res.prompt.contains("]: no, cosa era?"));
        assert!(system_prompt_for_mode("tts").contains("voice acting director"));

        let mono_res = direct_tts_script(
            "Benvenuti nel nostro laboratorio locale.",
            Some("qwen3_tts"),
            Some("Vivian"),
        );
        assert!(mono_res.starts_with("[Voce | Vivian |"));
        assert!(mono_res.ends_with("]: Benvenuti nel nostro laboratorio locale."));

        let ko_res = direct_tts_script(
            "Marco: Ciao Sara!\nSara: Tutto pronto!",
            Some("kokoro_tts"),
            Some("if_sara"),
        );
        assert!(ko_res.contains("[Marco | im_nicola]: Ciao Sara!"));
        assert!(ko_res.contains("[Sara | if_sara]: Tutto pronto!"));

        let audio_res = offline_optimize(&OptimizeRequest {
            prompt: "jazz piano".into(),
            mode: "audio".into(),
            style_id: "none".into(),
            audio_engine: Some("sa3_music".into()),
            tts_voice: None,
        });
        assert!(audio_res.negative_prompt.is_empty());
    }

    #[tokio::test]
    async fn unreachable_llm_falls_back_without_mangling_prompt() {
        let cfg = OptimizerConfig {
            llm_url: "http://127.0.0.1:9/v1/chat/completions".into(),
            llm_model: "dummy".into(),
            llama_cli: Some(PathBuf::from("/nonexistent/llama-cli")),
            llama_model: Some(PathBuf::from("/nonexistent/model.gguf")),
        };
        let original = "volto di ragazza giovane che sorride";
        let res = optimize_prompt(
            &cfg,
            &OptimizeRequest {
                prompt: original.into(),
                mode: "image".into(),
                style_id: "photoreal".into(),
                audio_engine: None,
                tts_voice: None,
            },
        )
        .await;
        assert_eq!(res.source, "offline");
        assert_eq!(res.prompt, original);
        assert!(res.negative_prompt.contains("extra limbs"));
    }
}
