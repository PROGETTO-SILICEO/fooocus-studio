# Contributing to Fooocus Studio

Thank you for helping grow **Fooocus Studio**! Contributions of all kinds are welcome — hardware test reports, bug fixes, translations, new style presets, and `stable-diffusion.cpp` engine adapters.

## How to Contribute

1. **Fork** the repository and create a feature branch from `main`.
2. Make sure code compiles cleanly and all checks pass before opening a Pull Request:
   ```bash
   cargo test
   cargo clippy -- -D warnings
   cargo build --release
   ```
3. Keep hardware safety rules intact:
   - Never fabricate mock outputs or bypass error handling.
   - When adding a new video or image engine in `src/catalog.rs` or `src/queue.rs`, verify direct HTTPS URLs (HTTP 200) and document VRAM/RAM requirements clearly.

## High-Impact Areas (Help Wanted)

- **UI v0.5.0 Redesign (`assets/index.html`, `src/catalog.rs`):** full-page *Model Browser* (`Installed` / `Unregistered` / `Available` cards with `Apply`), `Add Model` by URL + `Import Catalog` JSON persistence, `Refresh Files`, and tabbed sidebar (`Create` / `Models` / `Advanced` / `Queue`).
- **Hardware Profiles (`src/hardware.rs`):** empirical benchmarks & flag tuning for AMD ROCm, Apple Silicon (Metal), Windows CUDA, and newer NVIDIA Ada/Blackwell GPUs.
- **Additional `stable-diffusion.cpp` Engines:** Flux, SD 3.5, LTX-2, or Qwen-Image integrations with clear VRAM gates.
- **UI Languages (`assets/index.html`):** adding `fr`, `de`, `pt`, `ja`, `zh` dictionaries to `I18N`.
- **Style Presets (`src/styles.rs`):** curated photography and cinema styles tested with RealVisXL / SDXL / Wan.

## Reporting Bugs or Hardware Results

When opening an Issue, please include:
- GPU model, VRAM size, system RAM, OS, and `stable-diffusion.cpp` commit hash.
- Output of `GET /api/hardware` and the exact parameters used.
