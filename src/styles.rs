use serde::Serialize;

/// Fooocus-inspired style preset applied on top of user prompts.
#[derive(Debug, Clone, Serialize)]
pub struct StylePreset {
    pub id: &'static str,
    pub name: &'static str,
    pub category: &'static str,
    pub description: &'static str,
    pub positive_template: &'static str,
    pub negative_append: &'static str,
}

const STYLES: &[StylePreset] = &[
    StylePreset {
        id: "none",
        name: "Raw / Nessuno",
        category: "Base",
        description: "Usa esattamente il tuo prompt senza alterazioni.",
        positive_template: "{prompt}",
        negative_append: "",
    },
    StylePreset {
        id: "cinematic",
        name: "Cinematic",
        category: "Foto & Cinema",
        description: "Luce drammatica da pellicola, profondità di campo morbida.",
        positive_template: "cinematic film still, {prompt}, dramatic lighting, shallow depth of field, rich color grading, sharp focus, 4k",
        negative_append: "cartoon, flat lighting, lowres, oversaturated, watermark, text",
    },
    StylePreset {
        id: "photoreal",
        name: "Fotorealistico",
        category: "Foto & Cinema",
        description: "Dettagli naturali da fotocamera full-frame, zero effetto plastica.",
        positive_template: "natural candid photograph of {prompt}, 50mm lens, f/2.8, natural skin and surface textures, authentic daylight, sharp detail",
        negative_append: "3d render, cgi, plastic skin, airbrushed, painting, illustration, blurry",
    },
    StylePreset {
        id: "italian_coast",
        name: "Riviera & Ora d'Oro",
        category: "Atmosfera",
        description: "Luce calda mediterranea al tramonto, riflessi dorati.",
        positive_template: "{prompt}, Italian Mediterranean coast at golden hour, warm sunset glow, atmospheric haze, crisp coastal details, cinematic photography",
        negative_append: "harsh flash, neon, overcast gray, low quality, artifacts",
    },
    StylePreset {
        id: "anime",
        name: "Anime Studio",
        category: "Illustrazione",
        description: "Lineart pulito, colori vibranti e luci morbide stile lungometraggio.",
        positive_template: "high quality anime key visual of {prompt}, clean lineart, expressive lighting, cel shading, studio animation background, vibrant colors",
        negative_append: "photorealistic, 3d render, blurry, distorted anatomy, messy lines",
    },
    StylePreset {
        id: "cyberpunk",
        name: "Cyberpunk Neon",
        category: "Sci-Fi",
        description: "Asfalto bagnato, neon ciano e magenta, atmosfera notturna.",
        positive_template: "cyberpunk scene of {prompt}, rain-slicked reflections, cyan and amber neon lights, moody night fog, futuristic intricate details",
        negative_append: "bright daylight, pastel, rustic, low contrast, blurry",
    },
    StylePreset {
        id: "oil_painting",
        name: "Olio su Tela",
        category: "Arte",
        description: "Pennellate materiche ricche e chiaroscuro classico.",
        positive_template: "classical oil painting on canvas depicting {prompt}, visible expressive brushwork, rich chiaroscuro lighting, museum gallery masterpiece",
        negative_append: "photograph, digital vector, smooth plastic, 3d render",
    },
    StylePreset {
        id: "watercolor",
        name: "Acquerello",
        category: "Arte",
        description: "Carta ruvida, velature trasparenti e tratti delicati.",
        positive_template: "delicate watercolor illustration of {prompt}, textured cold-press paper, soft pigment bleeds, luminous transparent washes, fine ink accents",
        negative_append: "heavy 3d render, harsh dark shadows, neon, noisy photo",
    },
    StylePreset {
        id: "film_35mm",
        name: "Pellicola 35mm",
        category: "Foto & Cinema",
        description: "Grana analogica fine Kodak Portra, toni caldi nostalgici.",
        positive_template: "analog 35mm film photo of {prompt}, Kodak Portra 400 tones, subtle organic film grain, soft highlights, authentic candid framing",
        negative_append: "hdr, over-sharpened, cgi, sterile digital look",
    },
    StylePreset {
        id: "noir",
        name: "Film Noir B/N",
        category: "Atmosfera",
        description: "Bianco e nero ad alto contrasto con ombre nette.",
        positive_template: "classic black and white film noir shot of {prompt}, high contrast chiaroscuro shadows, dramatic backlight, misty silhouette, 1950s cinema",
        negative_append: "colorful, bright pastel, cartoon, flat lighting",
    },
    StylePreset {
        id: "fantasy",
        name: "Concept Fantasy",
        category: "Illustrazione",
        description: "Scala epica, luce volumetrica da concept art.",
        positive_template: "epic fantasy concept art of {prompt}, volumetric god rays, atmospheric perspective, intricate worldbuilding detail, digital matte painting",
        negative_append: "modern office, mundane snapshot, low detail, blurry",
    },
    StylePreset {
        id: "clay_3d",
        name: "Miniatura 3D / Clay",
        category: "3D & Oggetti",
        description: "Look tattile stile stop-motion o diorama tilt-shift.",
        positive_template: "handcrafted miniature clay diorama of {prompt}, tilt-shift macro photography, soft studio rim light, tactile matte clay texture, charming detail",
        negative_append: "flat 2d, gritty realistic photo, noisy, ugly",
    },
];

pub fn all_styles() -> &'static [StylePreset] {
    STYLES
}

pub fn find_style(id: &str) -> Option<&'static StylePreset> {
    STYLES.iter().find(|s| s.id == id)
}

/// Applies a named style preset to the positive and negative prompts.
pub fn apply_style(
    style_id: &str,
    prompt: &str,
    negative_prompt: &str,
) -> Result<(String, String), String> {
    let preset = find_style(style_id)
        .ok_or_else(|| format!("Stile sconosciuto: '{style_id}'"))?;

    let trimmed_prompt = prompt.trim();
    let styled_positive = preset.positive_template.replace("{prompt}", trimmed_prompt);

    let neg_user = negative_prompt.trim();
    let styled_negative = match (neg_user.is_empty(), preset.negative_append.is_empty()) {
        (true, true) => String::new(),
        (false, true) => neg_user.to_string(),
        (true, false) => preset.negative_append.to_string(),
        (false, false) => format!("{neg_user}, {}", preset.negative_append),
    };

    Ok((styled_positive, styled_negative))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn style_count_and_application() {
        assert_eq!(all_styles().len(), 12);

        let (pos, neg) = apply_style("none", "a red boat", "").unwrap();
        assert_eq!(pos, "a red boat");
        assert_eq!(neg, "");

        let (pos, neg) = apply_style("cinematic", "lighthouse", "blurry").unwrap();
        assert!(pos.contains("lighthouse"));
        assert!(pos.contains("cinematic film still"));
        assert!(neg.starts_with("blurry, "));
        assert!(neg.contains("watermark"));

        assert!(apply_style("does_not_exist", "cat", "").is_err());
    }
}
