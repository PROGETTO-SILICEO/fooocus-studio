# Fooocus Studio (v0.4.1)

[English](README.md) | **Italiano** | [Español](README.es.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PROGETTO-SILICEO/fooocus-studio/blob/main/notebooks/Fooocus_Studio_Colab.ipynb)
![Pure Rust](https://img.shields.io/badge/Rust-Binario%20Singolo-orange.svg)

Studio locale leggero ispirato alla semplicità di Fooocus per generare **Immagini fotografiche (SDXL / RealVisXL)** e **Video continui da 2 a 20 secondi con doppio motore (`Wan 2.1 1.3B + VACE DGL` e `Wan 2.2 TI2V 5B`)**, scritto interamente in **Rust puro** (zero Python, zero Gradio) sopra [`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp).

Progettato e validato empiricamente su hardware modesto: **8 GB VRAM** (es. NVIDIA RTX 2070 Turing `sm_75`) e **12 GB di RAM di sistema**, oltre che su **Google Colab gratuito (Tesla T4)**.

## Esempi Reali (Generati su RTX 2070 8 GB + 12 GB RAM)

| Ritratto (`RealVisXL V5.0 Lightning` + 2 LoRA, `832×1216`, 66s) | Video T2V (`Wan 2.2 TI2V 5B`, `480×832`, 33f @ 16fps) | Video I2V (`Wan 2.2 TI2V 5B -i`, `480×832`, 33f @ 16fps) |
| :---: | :---: | :---: |
| ![RealVisXL portrait](docs/images/realvis_portrait.png) | ![Wan 2.2 T2V cat](docs/images/wan22_t2v_cat.png) | ![Wan 2.2 I2V smile](docs/images/wan22_i2v_smile.png) |

## Caratteristiche principali

- **Singolo binario + UI web embedded (`EN / IT / ES`):** server HTTP `axum` con interfaccia scura compilata dentro l'eseguibile e selettore lingua istantaneo nella barra in alto.
- **Qualità fotografica & LoRA integrati:**
  - Default su **RealVisXL V5.0 Lightning** (6 step, `CFG 2.0`) con formati nativi `832×1216`, `1024×1024` e `1216×832`.
  - Filtri anatomici automatici quando `CFG > 1.1`, slider pesi LoRA (`--lora-model-dir --lora-apply-mode auto`), **Img2Img** (`--strength`), **2–4 varianti batch** e upload foto drag-and-drop.
- **Doppio Motore Video (`2s – 20s`):**
  - **`Wan 2.1 1.3B` (`Veloce · T2V + VACE DGL`):** concatena blocchi da 33 frame da **2 a 20 secondi** (`512×320` o `640×384`) bloccando il frame 0 in `inactive` con `vace_mask[0] = 0` per evitare salti di scena.
  - **`Wan 2.2 TI2V 5B` (`Alta Qualità 5B · >= 480p`):** usa `Wan2.2-TI2V-5B-Q4_K_M.gguf` + VAE 16×16×4 `wan2.2_vae.safetensors` per T2V e I2V nativo (`-M vid_gen -i`) a `480×832` / `832×480` entro 8 GB VRAM.
- **Musica, Effetti Sonori, Canzoni e Dialoghi Multi-Voce Zero-Python (`0xShug0/audio.cpp` + FFmpeg Mux):**
  - **Musica / SFX / Cantato:** `Stable Audio 3 Small` (strumentale e foley) + `ACE-Step 1.5 Turbo` (canzoni con `--lyrics`), più unione Audio → Video in MP4 con 1 clic dallo stage.
  - **Parlato & Conversazioni (`Qwen3-TTS 1.7B CustomVoice` e `Kokoro 82M Multilingual`):** copioni multi-personaggio in una sola sessione GPU con regia emotiva (`--instruct`) per singola battuta e pause naturali; vedi la [Guida alla Regia Vocale](docs/VOICE_DIRECTING.md).
- **Gestore Modelli 1-clic da Hugging Face:** scarica checkpoint, motori video, file base (`sdxl_vae`, `umt5-xxl`, `wan_2.1_vae`, `wan2.2_vae`) e LoRA direttamente dalla UI con scrittura atomica `.part`.
- **Ottimizzatore Prompt stile Perchance (`✨ Ottimizza Prompt`):** traduce idee in italiano/spagnolo verso prompt fotografici inglesi con negative anatomico tramite `--llm-url` oppure `llama-cli` on-demand su CPU (`0 MiB` VRAM).
- **Profilazione hardware automatica (`GET /api/hardware`):** attiva `--offload-to-cpu --vae-tiling` su GPU `<= 10 GB`, `--params-backend te=disk` con RAM `<= 16 GB`, fix anti-banding su Turing `sm_75` (`GGML_CUDA_DISABLE_FUSION=1 --flash-attn off --conv-direct off`), e blocco sicurezza `< 480px` su `Wan 2.2 TI2V 5B`.

## Non hai una GPU? Provalo gratis su Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PROGETTO-SILICEO/fooocus-studio/blob/main/notebooks/Fooocus_Studio_Colab.ipynb)

Apri [`Fooocus_Studio_Colab.ipynb` direttamente su Google Colab](https://colab.research.google.com/github/PROGETTO-SILICEO/fooocus-studio/blob/main/notebooks/Fooocus_Studio_Colab.ipynb):
1. Imposta **Runtime → Cambia tipo di runtime → GPU T4**.
2. Esegui le Celle 1–2 (~15–20 secondi: scarica i binari precompilati Linux CUDA 13, nessuna compilazione richiesta).
3. Esegui la Cella 3 per scaricare i modelli da Hugging Face (**~1 min** solo SDXL, **~2–4 min** una tantum per sessione se lasci spuntati tutti i modelli SDXL + Wan 2.1 + Wan 2.2).
4. Esegui la Cella 4 e apri il link pubblico temporaneo `trycloudflare.com` (o il link diretto Colab).

## Avvio rapido su PC Linux

```bash
git clone https://github.com/PROGETTO-SILICEO/fooocus-studio.git
cd fooocus-studio
cargo test
cargo build --release

./target/release/fooocus-studio \
  --listen 127.0.0.1:7865 \
  --sd-cli /percorso/a/sd-cli \
  --models-dir ./models \
  --output-dir ./outputs
```
Apri `http://127.0.0.1:7865` nel browser e installa i modelli da **Modelli & LoRA**. Per GPU Turing compilate su CUDA 12.0, applica [`patches/bf16-sm75-cuda120.patch`](patches/bf16-sm75-cuda120.patch) a `stable-diffusion.cpp`.

## Benchmark Verificati (RTX 2070 8 GB + 11,5 GiB RAM)

- **`RealVisXL V5.0 Lightning` + 2 LoRA (`832×1216`, 6 step, CFG `2.0`):** `66.4s`, volti e anatomia puliti.
- **`SDXL Turbo 1.0` (`1024×1024`, 4 step):** `45.0s`.
- **`Wan 2.1 VACE 1.3B` I2V continuo `6.06s` (`512×320`, 97 frame = 3 blocchi):** `654.0s`, giunti fluidi (`MAD ~10`), zero bande orizzontali.
- **`Wan 2.2 TI2V 5B Q4_K_M` (`480×832`, 33 frame = `2.06s`, 20 step, CFG `6.0`):** `217.0s` T2V (`6.66 GiB` VRAM) · `220.1s` I2V nativo (`7.04 GiB` VRAM, `MAD(init, f0) = 5.09`).

## Roadmap (`v0.5.0`)

Evoluzioni UI pianificate (ispirate alla UX di NexFocus, mantenendo il cuore in Rust puro zero-Python):
- **Model Browser a pagina intera (`Preview` | `Model Browser`):** tab per categoria (`Checkpoints` | `LoRAs` | `Video Engines` | `Companions`), filtri per famiglia (`SDXL` / `Wan 2.1` / `Wan 2.2`), card visive divise tra *Installati*, *Locali non registrati* e *Disponibili per il download* con tasto diretto **`Apply`**.
- **Sorgenti Modelli Personalizzate:** `Add Model` (incollando URL Hugging Face), `Import Catalog` (JSON), `Reload` e `Refresh Files` senza ricompilare il binario.
- **Pannello laterale a Tab (`Crea` | `Modelli & LoRA` | `Avanzate` | `Coda`):** Base Model + VAE + slot dedicati `LoRA 1..4` con slider separati dalle impostazioni di generazione.

## Community & Contributi

Ogni contributo è benvenuto! Vedi [CONTRIBUTING.md](CONTRIBUTING.md) per test su AMD ROCm, Apple Metal, Windows, nuovi motori `stable-diffusion.cpp` o nuove lingue UI. Rilasciato con licenza [MIT](LICENSE).
