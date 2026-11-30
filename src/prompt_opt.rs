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

/// Preserves the user's prompt untouched when no LLM is reachable and attaches clean anatomy filters.
pub fn offline_optimize(req: &OptimizeRequest) -> OptimizeResponse {
    let is_video = req.mode.eq_ignore_ascii_case("video");
    let default_neg = if is_video {
        DEFAULT_VIDEO_NEGATIVE
    } else {
        DEFAULT_IMAGE_NEGATIVE
    };
    OptimizeResponse {
        prompt: req.prompt.trim().to_string(),
        negative_prompt: default_neg.to_string(),
        source: "offline".to_string(),
    }
}

fn system_prompt_for_mode(is_video: bool) -> &'static str {
    if is_video {
        "You are an expert Wan 2.1 / Wan 2.2 video prompt translator and optimizer. Translate the user's idea into clear cinematic English (under 65 words) preserving every subject, gender, clothing, and place accurately, while adding smooth gentle motion, camera steadiness, and natural lighting. Reply ONLY with raw JSON: {\"prompt\":\"...\",\"negative_prompt\":\"...\"}."
    } else {
        "You are an expert SDXL photographic prompt translator and optimizer. Translate the user's idea into crisp natural English (under 65 words) preserving gender, clothing (e.g. woman in evening gown, man in tailored tuxedo), names, and scene accurately. Add realistic framing and studio/natural lighting. Reply ONLY with raw JSON: {\"prompt\":\"...\",\"negative_prompt\":\"...\"} including strong anatomy negative terms (extra limbs, deformed hands, bad anatomy)."
    }
}

async fn try_local_cpu_llama(
    cli: &Path,
    model: &Path,
    sys_prompt: &str,
    user_msg: &str,
) -> Option<(String, String)> {
    let mut cmd = Command::new(cli);
    cmd.args([
        "-m",
        &model.to_string_lossy(),
        "-ngl",
        "0",
        "-c",
        "1024",
        "-n",
        "180",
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

    let output = tokio::time::timeout(Duration::from_secs(45), cmd.output())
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
        "max_tokens": 260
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

    let is_video = req.mode.eq_ignore_ascii_case("video");
    let baseline_neg = if is_video {
        DEFAULT_VIDEO_NEGATIVE
    } else {
        DEFAULT_IMAGE_NEGATIVE
    };
    let sys_prompt = system_prompt_for_mode(is_video);
    let user_msg = format!("Style: {}\nIdea: {}", req.style_id, trimmed);

    if let (Some(cli), Some(model)) = (&cfg.llama_cli, &cfg.llama_model) {
        if cli.is_file() && model.is_file() {
            if let Some((opt_prompt, opt_neg)) =
                try_local_cpu_llama(cli, model, sys_prompt, &user_msg).await
            {
                return OptimizeResponse {
                    prompt: opt_prompt,
                    negative_prompt: merge_negative(&opt_neg, baseline_neg),
                    source: "llm-cpu".to_string(),
                };
            }
        }
    }

    if !cfg.llm_url.trim().is_empty() {
        if let Some((opt_prompt, opt_neg)) =
            try_http_llm(&cfg.llm_url, &cfg.llm_model, sys_prompt, &user_msg).await
        {
            return OptimizeResponse {
                prompt: opt_prompt,
                negative_prompt: merge_negative(&opt_neg, baseline_neg),
                source: "llm".to_string(),
            };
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
        });
        assert_eq!(res.source, "offline");
        assert_eq!(res.prompt, original);
        assert!(res.negative_prompt.contains("extra limbs"));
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
            },
        )
        .await;
        assert_eq!(res.source, "offline");
        assert_eq!(res.prompt, original);
        assert!(res.negative_prompt.contains("extra limbs"));
    }
}
