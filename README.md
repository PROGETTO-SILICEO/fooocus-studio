# Fooocus Studio (v0.4.1)

**English** | [Italiano](README.it.md) | [Español](README.es.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PROGETTO-SILICEO/fooocus-studio/blob/main/notebooks/Fooocus_Studio_Colab.ipynb)
![Pure Rust](https://img.shields.io/badge/Rust-Single%20Binary-orange.svg)

A lightweight, **zero-Python** image and video generation studio inspired by Fooocus UX — built from scratch in **pure Rust** on top of [`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) and empirically tuned to run smoothly on modest GPUs (**8 GB VRAM + 12 GB system RAM**, such as NVIDIA RTX 2070 Turing `sm_75` or Google Colab Free T4).

## Visual Showcase (Measured on an 8 GB RTX 2070 + 12 GB RAM)

| Portrait (`RealVisXL V5.0 Lightning` + 2 LoRAs, `832×1216`, 66s) | Video T2V (`Wan 2.2 TI2V 5B`, `480×832`, 33f @ 16fps) | Video I2V (`Wan 2.2 TI2V 5B -i`, `480×832`, 33f @ 16fps) |
| :---: | :---: | :---: |
| ![RealVisXL portrait](docs/images/realvis_portrait.png) | ![Wan 2.2 T2V cat](docs/images/wan22_t2v_cat.png) | ![Wan 2.2 I2V smile](docs/images/wan22_i2v_smile.png) |

## Key Features

- **Single Binary + Embedded Web UI (`EN / IT / ES`):** `axum` HTTP server with dark UI compiled directly inside the executable — zero Python, zero Conda, zero Gradio dependency hell.
- **Photorealistic Images (`SDXL` / `RealVisXL V5.0 Lightning` + LoRAs):**
  - Native high-anatomy presets (`832×1216` portrait, `1024×1024` square, `1216×832` landscape) in **6 steps (`CFG 2.0`)**.
  - Automatic anatomical negative prompt when `CFG > 1.1`, plus **LoRA sliders** (`--lora-model-dir --lora-apply-mode auto`), **Img2Img** (`--strength`), **1–4 batch variants**, and drag-and-drop photo upload.
- **Dual Video Engines (2s – 20s Continuous Video):**
  - **`Wan 2.1 1.3B` (`T2V` + `VACE 1.3B` via `-M dgl`):** chains 33-frame blocks from **2s to 20s** (`512×320` or `640×384`) by locking frame 0 in `inactive` with `vace_mask[0] = 0` to avoid scene jump-cuts.
  - **`Wan 2.2 TI2V 5B` (`Wan2.2-TI2V-5B-Q4_K_M.gguf` + 16×16×4 `wan2.2_vae`):** high-fidelity 5B video engine supporting native Text-to-Video and Image-to-Video (`-M vid_gen -i`) at `480×832` / `832×480` within 8 GB VRAM.
- **Zero-Python Music, SFX, Songs & Multi-Speaker Speech (`0xShug0/audio.cpp` + FFmpeg Mux):**
  - **Music / SFX / Vocals:** `Stable Audio 3 Small` (instrumental & foley) + `ACE-Step 1.5 Turbo` (full songs with `--lyrics`), plus 1-click MP4 audio+video muxing from the stage.
  - **Speech & Multi-Speaker Dialogue (`Qwen3-TTS 1.7B CustomVoice` & `Kokoro 82M Multilingual`):** single-session multi-character conversations with per-turn acting direction (`--instruct`) and FFmpeg pacing; see the [Voice Directing Guide](docs/VOICE_DIRECTING.md).
- **1-Click Hugging Face Model Manager (`GET /api/models`, `POST /api/models/install`):** download checkpoints, both video engines, required VAEs/encoders (`sdxl_vae`, `umt5-xxl`, `wan_2.1_vae`, `wan2.2_vae`), and LoRAs directly from the browser UI with atomic `.part` downloads.
- **Optional Perchance-Style Prompt Optimizer (`✨ Optimize Prompt`):** rewrites prompts in any language into clean English photography/cinema prompts with anatomical negatives via an OpenAI-compatible endpoint (`--llm-url`) or on-demand CPU `llama-cli` (`0 MiB` VRAM).
- **Automatic Hardware Tuning (`GET /api/hardware`):**
  - On GPUs `<= 10 GB` VRAM: enables `--offload-to-cpu --vae-tiling` for SDXL + LoRAs.
  - On systems `<= 16 GB` RAM: sets `--params-backend te=disk` for `umt5-xxl`.
  - On NVIDIA Turing (`sm_75`, e.g. RTX 2070 / Tesla T4): automatically applies `GGML_CUDA_DISABLE_FUSION=1 --flash-attn off --conv-direct off` to eliminate horizontal scanline banding on Wan video sequences.
  - Enforces a `>= 480px` short-side guard on `Wan 2.2 TI2V 5B` (since its 16×16 VAE under-samples at `512×320`).

## No GPU? Run Free on Google Colab (Tesla T4)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PROGETTO-SILICEO/fooocus-studio/blob/main/notebooks/Fooocus_Studio_Colab.ipynb)

Click **Open in Colab** above to launch [`Fooocus_Studio_Colab.ipynb` directly on Google Colab](https://colab.research.google.com/github/PROGETTO-SILICEO/fooocus-studio/blob/main/notebooks/Fooocus_Studio_Colab.ipynb):
1. Select **Runtime → Change runtime type → T4 GPU**.
2. Run Cells 1–2 (~15–20 seconds: downloads prebuilt Linux CUDA 13 binaries — no local compilation needed).
3. Run Cell 3 to download models from Hugging Face (**~1 min** for SDXL only, **~2–4 min** once per session if SDXL + Wan 2.1 + Wan 2.2 are all selected).
4. Run Cell 4 and open the generated `trycloudflare.com` URL (or Colab's direct link).

## Quick Start (Linux / Local CUDA)

### 1. Prerequisites
- Rust toolchain (`cargo`, `rustc`)
- `ffmpeg` in `PATH`
- Compiled `sd-cli` from [`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) (if building on CUDA 12.0 for Turing `sm_75`, see [`patches/bf16-sm75-cuda120.patch`](patches/bf16-sm75-cuda120.patch))

### 2. Build & Run
```bash
git clone https://github.com/PROGETTO-SILICEO/fooocus-studio.git
cd fooocus-studio
cargo test
cargo build --release

./target/release/fooocus-studio \
  --listen 127.0.0.1:7865 \
  --sd-cli /path/to/sd-cli \
  --models-dir ./models \
  --output-dir ./outputs
```
Open `http://127.0.0.1:7865`, click **Models & LoRA** in the top-right, and install the models you need in 1 click.

> **Security note:** Bind `--listen 127.0.0.1:7865` locally or over a private VPN (Tailscale/WireGuard). Do not expose directly to the public internet without a reverse proxy + authentication.

### Optional CLI Flags
- `--gpu-broker /path/to/gpu`: wraps `sd-cli` with an exclusive GPU lock helper (`gpu run --name fooocus-studio ...`) if sharing the GPU with local LLM servers.
- `--llm-url http://127.0.0.1:8080/v1/chat/completions --llm-model <name>`: OpenAI-compatible endpoint for `✨ Optimize Prompt`.
- `--llama-cli /path/to/llama-cli --llama-model /path/to/model.gguf`: on-demand CPU prompt optimizer (`0 MiB` VRAM).

## Verified Benchmarks (RTX 2070 8 GB `sm_75` + 11.5 GiB System RAM)

| Workload | Settings | Wall Time | Peak VRAM | Peak RAM | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RealVisXL V5.0 Lightning** + 2 LoRAs | `832×1216`, 6 steps, CFG `2.0` | **66.4s** | ~7.1 GiB | ~5.8 GiB | Clean faces, hands & lighting |
| **SDXL Turbo 1.0** | `1024×1024`, 4 steps, CFG `1.0` | **45.0s** | ~7.0 GiB | ~5.5 GiB | Fast drafts & landscapes |
| **Wan 2.1 VACE 1.3B** (Continuous I2V) | `512×320`, 97f (3×33f = 6.06s), 15 steps | **654.0s** | ~5.9 GiB | ~6.4 GiB | Seamless DGL joints (`MAD ~10`), zero banding |
| **Wan 2.2 TI2V 5B Q4_K_M** (T2V) | `480×832`, 33f (2.06s), 20 steps, CFG `6.0` | **217.0s** | **6.66 GiB** | **6.03 GiB** | Crisp details, `--flow-shift 3.0`, temporal tiling |
| **Wan 2.2 TI2V 5B Q4_K_M** (Native I2V) | `480×832` / `832×480`, 33f, 20 steps | **220.1s** | **7.04 GiB** | **6.33 GiB** | `MAD(init, frame0) = 5.09`, smooth motion |

## Roadmap (`v0.5.0`)

Planned UI & workflow upgrades before/right after launch (inspired by NexFocus UX, keeping zero-Python Rust core):
- **Full-Page Model Browser:** dedicated view (`Preview` | `Model Browser`) with category tabs (`Checkpoints` | `LoRAs` | `Video Engines` | `Companions`), family filters (`SDXL` / `Wan 2.1` / `Wan 2.2`), visual cards separated into *Installed*, *Local Unregistered* and *Available for Download*, and 1-click **`Apply`** buttons.
- **Custom Model Sources:** `Add Model` (by Hugging Face URL), `Import Catalog` (JSON), `Reload` and `Refresh Files` without recompiling the binary.
- **Tabbed Inspector Panel:** split the right/left control column into clean tabs (`Create` | `Models & LoRA` | `Advanced` | `Queue`) with Base Model + VAE + dedicated `LoRA 1..4` slots.

## Contributing & Help Wanted

Contributions are very welcome! Check [CONTRIBUTING.md](CONTRIBUTING.md) if you can help with:
- Hardware profiles & benchmarks on **AMD ROCm**, **Apple Silicon Metal**, **Windows CUDA**, and **RTX 30xx/40xx/50xx**
- Integrating additional `stable-diffusion.cpp` architectures (Flux, SD 3.5, LTX-2)
- Adding UI languages (`FR`, `DE`, `PT`, `JA`, `ZH`)

## Credits & License

- Inspired by the UX simplicity of [lllyasviel/Fooocus](https://github.com/lllyasviel/Fooocus), re-engineered from scratch in Rust.
- Powered by [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp).
- Released under the [MIT License](LICENSE). Model weights downloaded via the Model Manager remain subject to their respective upstream Hugging Face licenses.
