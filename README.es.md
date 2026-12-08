# Fooocus Studio (v0.4.1)

[English](README.md) | [Italiano](README.it.md) | **Español**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PROGETTO-SILICEO/fooocus-studio/blob/main/notebooks/Fooocus_Studio_Colab.ipynb)
![Pure Rust](https://img.shields.io/badge/Rust-Binario%20%C3%9Anico-orange.svg)

Estudio local ligero inspirado en Fooocus para generar **Imágenes fotorrealistas (SDXL / RealVisXL)** y **Videos continuos de 2 a 20 segundos con doble motor (`Wan 2.1 1.3B + VACE DGL` y `Wan 2.2 TI2V 5B`)**, escrito en **Rust puro** (cero Python, cero Gradio) sobre [`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp).

Diseñado y validado empíricamente para hardware modesto (**8 GB VRAM + 12 GB RAM**, como NVIDIA RTX 2070 Turing `sm_75`), y listo para ejecutarse gratis en **Google Colab (Tesla T4)**.

## Ejemplos Reales (RTX 2070 8 GB + 12 GB RAM)

| Retrato (`RealVisXL V5.0 Lightning` + 2 LoRAs, `832×1216`, 66s) | Video T2V (`Wan 2.2 TI2V 5B`, `480×832`, 33f @ 16fps) | Video I2V (`Wan 2.2 TI2V 5B -i`, `480×832`, 33f @ 16fps) |
| :---: | :---: | :---: |
| ![RealVisXL portrait](docs/images/realvis_portrait.png) | ![Wan 2.2 T2V cat](docs/images/wan22_t2v_cat.png) | ![Wan 2.2 I2V smile](docs/images/wan22_i2v_smile.png) |

## Características principales

- **Binario único + Interfaz web embebida (`EN / IT / ES`):** servidor HTTP `axum` con tema oscuro compilado dentro del ejecutable y selector de idioma en la barra superior.
- **Imágenes de alta calidad (`SDXL` / `RealVisXL V5.0 Lightning` + LoRAs):** formatos nativos `832×1216`, `1024×1024` y `1216×832` en 6 pasos (`CFG 2.0`), filtros anatómicos automáticos cuando `CFG > 1.1`, **Img2Img**, lotes de **1–4 variantes** y carga de fotos desde PC.
- **Doble Motor de Video (`2s – 20s`):**
  - **`Wan 2.1 1.3B` (`Rápido · T2V + VACE DGL`):** encadena bloques de 33 frames de **2 a 20 segundos** (`512×320` o `640×384`) bloqueando el frame 0 sin cortes de escena.
  - **`Wan 2.2 TI2V 5B` (`Alta Calidad 5B · >= 480p`):** motor de 5B parámetros con `wan2.2_vae` 16×16×4 para T2V e I2V nativo (`480×832` / `832×480`) dentro de 8 GB VRAM.
- **Música, SFX, Canciones y Diálogos Multi-Voz Cero Python (`0xShug0/audio.cpp` + FFmpeg Mux):**
  - **Música / SFX / Voces:** `Stable Audio 3 Small` + `ACE-Step 1.5 Turbo` + unión MP4 en 1 clic.
  - **Voz y Conversaciones (`Qwen3-TTS 1.7B CustomVoice` y `Kokoro 82M`):** guiones multi-personaje con dirección emocional por turno; consulta la [Guía de Dirección Vocal](docs/VOICE_DIRECTING.md).
- **Gestor de Modelos 1-clic (Hugging Face):** descarga checkpoints, motores Wan 2.1 / 2.2, VAE/encoders base y LoRAs directamente desde la interfaz web.
- **Optimizador de Prompts (`✨ Optimizar Prompt`):** traduce ideas en español o italiano a prompts en inglés con filtros anatómicos mediante `--llm-url` o `llama-cli` en CPU (`0 MiB` VRAM).
- **Autoajuste de Hardware:** descarga capas a CPU en GPUs `<= 10 GB`, `--params-backend te=disk` con `<= 16 GB` RAM y corrección anti-banding para Turing `sm_75`.

## ¿Sin GPU? Úsalo gratis en Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PROGETTO-SILICEO/fooocus-studio/blob/main/notebooks/Fooocus_Studio_Colab.ipynb)

Haz clic en **Open in Colab** para abrir [`Fooocus_Studio_Colab.ipynb` directamente en Google Colab](https://colab.research.google.com/github/PROGETTO-SILICEO/fooocus-studio/blob/main/notebooks/Fooocus_Studio_Colab.ipynb): selecciona GPU **T4**, ejecuta las Celdas 1–2 (~15–20s para los binarios CUDA 13 precompilados), la Celda 3 (~2–4 min una vez por sesión para descargar todos los modelos desde Hugging Face, ~1 min solo SDXL) y accede desde el enlace `trycloudflare.com`.

## Inicio Rápido (Linux)

```bash
git clone https://github.com/PROGETTO-SILICEO/fooocus-studio.git
cd fooocus-studio
cargo test
cargo build --release

./target/release/fooocus-studio \
  --listen 127.0.0.1:7865 \
  --sd-cli /ruta/a/sd-cli \
  --models-dir ./models \
  --output-dir ./outputs
```

## Hoja de Ruta (`v0.5.0`)

Mejoras planificadas de interfaz (inspiradas en la UX de NexFocus, manteniendo el núcleo Rust sin Python):
- **Explorador de Modelos a pantalla completa (`Preview` | `Model Browser`):** pestañas por categoría (`Checkpoints` | `LoRAs` | `Video Engines` | `Companions`), filtros (`SDXL` / `Wan 2.1` / `Wan 2.2`), tarjetas divididas en *Instalados*, *Locales no registrados* y *Disponibles para descargar* con botón **`Apply`**.
- **Fuentes Personalizadas:** `Add Model` por URL de Hugging Face, `Import Catalog` (JSON), `Reload` y `Refresh Files` sin recompilar el binario.
- **Panel lateral por pestañas (`Crear` | `Modelos y LoRA` | `Avanzado` | `Cola`):** Base Model + VAE + ranuras `LoRA 1..4` separadas del flujo principal.

Consulta [CONTRIBUTING.md](CONTRIBUTING.md) para colaborar con perfiles de GPU (AMD ROCm, Apple Metal, Windows), nuevos motores o idiomas. Publicado bajo [Licencia MIT](LICENSE).
