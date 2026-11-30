use serde::Serialize;
use tokio::process::Command;

/// Live snapshot of the host GPU, VRAM, system RAM, and swap along with
/// derived optimization flags for `stable-diffusion.cpp`.
#[derive(Debug, Clone, Serialize)]
pub struct HardwareSnapshot {
    pub gpu_name: String,
    pub vram_total_mib: u64,
    pub vram_used_mib: u64,
    pub vram_free_mib: u64,
    pub compute_cap: String,
    pub ram_total_mib: u64,
    pub ram_avail_mib: u64,
    pub swap_used_mib: u64,
    pub is_turing_sm75: bool,
    pub low_ram_mode: bool,
    pub profile_label: String,
}

/// Hardware-specific CLI arguments and environment overrides for `sd-cli`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecommendedFlags {
    pub image_extra_args: Vec<String>,
    pub video_extra_args: Vec<String>,
    pub video_env: Vec<(String, String)>,
}

/// Probes NVIDIA GPU metrics via `nvidia-smi` and system memory via `/proc/meminfo`.
pub async fn detect_hardware() -> HardwareSnapshot {
    let gpu = probe_nvidia_smi().await;
    let meminfo = tokio::fs::read_to_string("/proc/meminfo")
        .await
        .unwrap_or_default();
    let (ram_total_mib, ram_avail_mib, swap_used_mib) = parse_proc_meminfo(&meminfo);

    build_snapshot(gpu, ram_total_mib, ram_avail_mib, swap_used_mib)
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct GpuProbe {
    name: String,
    vram_total_mib: u64,
    vram_used_mib: u64,
    vram_free_mib: u64,
    compute_cap: String,
}

async fn probe_nvidia_smi() -> GpuProbe {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.used,memory.free,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .await;

    match output {
        Ok(out) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout);
            parse_nvidia_smi_line(&text).unwrap_or_else(|| GpuProbe {
                name: "Unknown GPU".to_string(),
                compute_cap: "unknown".to_string(),
                ..Default::default()
            })
        }
        _ => GpuProbe {
            name: "No NVIDIA GPU detected (CPU fallback)".to_string(),
            compute_cap: "none".to_string(),
            ..Default::default()
        },
    }
}

fn parse_nvidia_smi_line(text: &str) -> Option<GpuProbe> {
    let line = text.lines().find(|l| !l.trim().is_empty())?;
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 5 {
        return None;
    }
    Some(GpuProbe {
        name: parts[0].to_string(),
        vram_total_mib: parts[1].parse().unwrap_or(0),
        vram_used_mib: parts[2].parse().unwrap_or(0),
        vram_free_mib: parts[3].parse().unwrap_or(0),
        compute_cap: parts[4].to_string(),
    })
}

fn parse_proc_meminfo(content: &str) -> (u64, u64, u64) {
    let mut mem_total_kib: u64 = 0;
    let mut mem_avail_kib: u64 = 0;
    let mut swap_total_kib: u64 = 0;
    let mut swap_free_kib: u64 = 0;

    for line in content.lines() {
        let mut cols = line.split_whitespace();
        let Some(key) = cols.next() else { continue };
        let Some(val_str) = cols.next() else { continue };
        let val: u64 = val_str.parse().unwrap_or(0);
        match key {
            "MemTotal:" => mem_total_kib = val,
            "MemAvailable:" => mem_avail_kib = val,
            "SwapTotal:" => swap_total_kib = val,
            "SwapFree:" => swap_free_kib = val,
            _ => {}
        }
    }

    let swap_used_kib = swap_total_kib.saturating_sub(swap_free_kib);
    (
        mem_total_kib / 1024,
        mem_avail_kib / 1024,
        swap_used_kib / 1024,
    )
}

fn build_snapshot(
    gpu: GpuProbe,
    ram_total_mib: u64,
    ram_avail_mib: u64,
    swap_used_mib: u64,
) -> HardwareSnapshot {
    let is_turing_sm75 = gpu.compute_cap.starts_with("7.5");
    let low_ram_mode = ram_total_mib > 0 && ram_total_mib <= 16_384;

    let profile_label = match (is_turing_sm75, low_ram_mode) {
        (true, true) => "Turing sm_75 · Low-RAM (<=16GB) Disk-TE + Safe Video".to_string(),
        (true, false) => "Turing sm_75 · Safe Video (No-Fusion/No-FA)".to_string(),
        (false, true) => "Low-RAM (<=16GB) Disk-TE + Offload".to_string(),
        (false, false) => "Standard GPU".to_string(),
    };

    HardwareSnapshot {
        gpu_name: gpu.name,
        vram_total_mib: gpu.vram_total_mib,
        vram_used_mib: gpu.vram_used_mib,
        vram_free_mib: gpu.vram_free_mib,
        compute_cap: gpu.compute_cap,
        ram_total_mib,
        ram_avail_mib,
        swap_used_mib,
        is_turing_sm75,
        low_ram_mode,
        profile_label,
    }
}

/// Computes `sd-cli` flags and environment variables tuned to the detected GPU and RAM.
pub fn recommended_flags(hw: &HardwareSnapshot) -> RecommendedFlags {
    let mut image_extra_args = vec![
        "--flash-attn".to_string(),
        "off,diffusion=on".to_string(),
        "--vae-tiling".to_string(),
    ];
    if hw.vram_total_mib > 0 && hw.vram_total_mib <= 10_240 {
        image_extra_args.push("--offload-to-cpu".to_string());
    }

    let mut video_extra_args = Vec::new();
    let mut video_env = Vec::new();

    if hw.low_ram_mode {
        video_extra_args.extend([
            "--offload-to-cpu".to_string(),
            "--params-backend".to_string(),
            "te=disk".to_string(),
            "--vae-tiling".to_string(),
        ]);
    } else if hw.vram_total_mib > 0 && hw.vram_total_mib <= 10_240 {
        video_extra_args.extend(["--offload-to-cpu".to_string(), "--vae-tiling".to_string()]);
    }

    if hw.is_turing_sm75 {
        // Empirical fix verified on RTX 2070 (sm_75): disables fused CUDA kernels and FlashAttention
        // which introduce horizontal scanline banding on Wan 2.1 sequences >= 17 frames.
        video_env.push(("GGML_CUDA_DISABLE_FUSION".to_string(), "1".to_string()));
        video_extra_args.extend([
            "--flash-attn".to_string(),
            "off".to_string(),
            "--conv-direct".to_string(),
            "off".to_string(),
            "--flow-shift".to_string(),
            "8.0".to_string(),
            "--rng".to_string(),
            "cpu".to_string(),
        ]);
    } else {
        video_extra_args.extend([
            "--flash-attn".to_string(),
            "on".to_string(),
            "--flow-shift".to_string(),
            "8.0".to_string(),
            "--rng".to_string(),
            "cpu".to_string(),
        ]);
    }

    RecommendedFlags {
        image_extra_args,
        video_extra_args,
        video_env,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_smi_and_meminfo() {
        let smi = "NVIDIA GeForce RTX 2070, 8192, 6, 7781, 7.5\n";
        let gpu = parse_nvidia_smi_line(smi).expect("valid nvidia-smi line");
        assert_eq!(gpu.name, "NVIDIA GeForce RTX 2070");
        assert_eq!(gpu.vram_total_mib, 8192);
        assert_eq!(gpu.compute_cap, "7.5");

        let meminfo = "\
MemTotal:       12103680 kB
MemFree:          859136 kB
MemAvailable:   10485760 kB
SwapTotal:      20971516 kB
SwapFree:       20208000 kB
";
        let (ram_total, ram_avail, swap_used) = parse_proc_meminfo(meminfo);
        assert_eq!(ram_total, 11820);
        assert_eq!(ram_avail, 10240);
        assert_eq!(swap_used, 745);

        let snap = build_snapshot(gpu, ram_total, ram_avail, swap_used);
        assert!(snap.is_turing_sm75);
        assert!(snap.low_ram_mode);

        let flags = recommended_flags(&snap);
        assert!(flags.image_extra_args.contains(&"--offload-to-cpu".to_string()));
        assert!(flags.video_extra_args.contains(&"te=disk".to_string()));
        assert!(flags.video_extra_args.contains(&"--conv-direct".to_string()));
        assert_eq!(
            flags.video_env,
            vec![("GGML_CUDA_DISABLE_FUSION".to_string(), "1".to_string())]
        );
    }

    #[test]
    fn non_turing_high_ram_skips_low_ram_workarounds() {
        let gpu = GpuProbe {
            name: "NVIDIA GeForce RTX 4090".to_string(),
            vram_total_mib: 24564,
            vram_used_mib: 100,
            vram_free_mib: 24464,
            compute_cap: "8.9".to_string(),
        };
        let snap = build_snapshot(gpu, 65536, 58000, 0);
        assert!(!snap.is_turing_sm75);
        assert!(!snap.low_ram_mode);

        let flags = recommended_flags(&snap);
        assert!(flags.video_env.is_empty());
        assert!(!flags.image_extra_args.contains(&"--offload-to-cpu".to_string()));
        assert!(!flags.video_extra_args.contains(&"te=disk".to_string()));
        assert!(flags.video_extra_args.contains(&"--flash-attn".to_string()));
    }
}
