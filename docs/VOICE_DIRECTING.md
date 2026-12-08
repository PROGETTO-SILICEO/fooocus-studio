# Guida alla Regia Vocale (`Qwen3-TTS 1.7B` & `Kokoro 82M`)

In **Fooocus Studio**, la modalità **Audio & Musica** include motori TTS e di dialogo multi-personaggio completamente offline e zero-Python basati su `0xShug0/audio.cpp`. Questa guida spiega come scrivere prompt e istruzioni di regia (`instruct`) per ottenere esattamente l'intonazione, il ritmo e il carattere vocale desiderati.

---

## 1. La Regola d'Oro: Lingua del Testo vs Lingua della Regia

- **Il testo parlato** va scritto nella lingua che vuoi ascoltare (es. **Italiano**).
- **La regia emotiva** (il terzo campo tra parentesi quadre `[Personaggio | Voce | Regia]: ...` per **Qwen3-TTS 1.7B**) rende **molto meglio se scritta in inglese** (anche quando il personaggio parla in italiano).
- `Kokoro 82M` non supporta il terzo campo `instruct`, ma risponde benissimo a **punteggiatura**, ritmo delle frasi e pausa tra le battute.

---

## 2. La Formula in 4 Assi per `Qwen3-TTS CustomVoice`

Evita parole isolate come `"triste"` o `"felice"` — producono voci piatte o caricaturali. Descrivi **10–30 parole in inglese** combinando questi 4 assi:

| Asse | Cosa descrivere | Esempi efficaci |
| :--- | :--- | :--- |
| **1. Emozione + Intensità** | Come nasce l'emozione nel corpo/voce | `quietly furious and tense`, `warm and genuinely smiling`, `breathless with anxiety` |
| **2. Ritmo / Cadenza** | Velocità e uso delle pause | `slow deliberate pace with brief dramatic pauses`, `rapid energetic delivery` |
| **3. Intonazione** | Salite, discese e musicalità della frase | `sharp rising inquisitive inflection`, `steady authoritative downward cadence`, `dry ironic monotone` |
| **4. Contesto / Ruolo** | Immaginario sonoro di riferimento | `late-night radio host`, `intimate audiobook narrator`, `thriller dialogue` |

### Confronto Debole vs Efficace
- ❌ **Debole:** `[Marco | Ryan | arrabbiato]: Non avresti dovuto farlo.`
- ✅ **Efficace:** `[Marco | Ryan | quietly furious, tight restrained vocal delivery, low steady pitch with cold deliberate pauses]: Non avresti dovuto farlo.`

- ❌ **Debole:** `[Sara | Serena | felice]: Ce l'abbiamo fatta!`
- ✅ **Efficace:** `[Sara | Serena | bright, genuinely excited and warm, energetic pace with smiling upward inflections]: Ce l'abbiamo fatta!`

> **Suggerimento rapido:** nella UI puoi usare i **chip di regia** sotto i controlli parlato per inserire subito template già calibrati, oppure cliccare **`✨ Ottimizza Prompt`** per far tradurre automaticamente le tue indicazioni italiane in regia inglese lasciando intatto il dialogo in italiano.

---

## 3. Sintassi dei Copioni Multi-Voce

Puoi mescolare tre forme nello stesso prompt:

1. **Con personaggio, voce e regia (consigliato su `Qwen3-TTS`):**
   ```text
   [Marco | Ryan | warm, genuinely curious, relaxed conversational pace]: Ma secondo te funziona davvero tutto sulla 2070?
   [Sara | Serena | bright, playfully confident, smiling cadence]: Altroché! Immagini, video, musica e persino questo dialogo.
   ```
2. **Solo nome personaggio (assegnazione automatica di voci distinte):**
   ```text
   Marco: Hai visto l'orario?
   Sara: Sì, partiamo subito prima che chiudano.
   ```
3. **Testo libero (monologo):** usa la voce predefinita selezionata nel menu **Voce Predefinita**.

---

## 4. Punteggiatura come Spartito (Valido su Tutti i Motori)

La punteggiatura modella fisicamente respiro e prosodia:
- **Virgola `,`** → breve respiro naturale.
- **Puntini `...`** → esitazione, sospensione, sottotesto emotivo (`Non lo so... forse hai ragione.`).
- **Trattino `—`** → cambio improvviso di pensiero o enfasi netta.
- **Punto interrogativo `?` / esclamativo `!`** → alza o chiude l'arco intonativo di fine frase.
- **Pausa tra Battute (`150–800 ms`)** → regola l'aria tra un turno e il successivo nel montaggio automatico `ffmpeg`: `150 ms` per botta e risposta veloce, `300 ms` per dialogo naturale, `500–800 ms` per stacchi drammatici o narrativi.

---

## 5. Il Cast delle Voci Integrate

### Qwen3-TTS 1.7B CustomVoice (9 voci · supporto multilingua incl. Italiano)
| Voce | Profilo consigliato | Carattere |
| :--- | :--- | :--- |
| **`Serena`** | Femminile · Naturale | Versatilità massima per dialogo italiano, narrazione calda e tono complice |
| **`Ryan`** | Maschile · Dinamico | Esprimibilità emotiva molto ampia, ottimo protagonista per dialoghi e spot |
| **`Vivian`** | Femminile · Chiara | Timbro luminoso e articolato, ideale per spiegazioni e host entusiasti |
| **`Aiden`** | Maschile · Giovane | Fresco, colloquiale, ritmi veloci e toni informali |
| **`Dylan`** | Maschile · Neutro | Pulito, equilibrato, cronaca e documentari |
| **`Sohee`** | Femminile · Morbida | Intimo, calmo, storie e riflessioni |
| **`Eric`** | Maschile · Posato | Serio, riflessivo, antagonista controllato o mentore |
| **`Ono_Anna`** | Femminile · Vivace | Espressiva, brillante, ritmi leggeri |
| **`Uncle_Fu`** | Maschile · Maturo | Caldo, grave, autorevole o saggio narratore |

### Kokoro 82M Multilingual (Voci native italiane)
- **`if_sara`** — Voce femminile italiana chiara e scorrevole (10–17× real-time).
- **`im_nicola`** — Voce maschile italiana pulita e naturale.

---

## 6. Template Pronti da Copiare

### Podcast / Botta e risposta naturale
```text
[Marco | Ryan | warm, engaging podcast host, relaxed conversational pacing and natural curiosity]: Bentornati! Oggi vediamo come far parlare due personaggi interamente offline.
[Sara | Serena | bright, enthusiastic co-host with crisp articulation and warm smiling tone]: La cosa pazzesca è che possiamo cambiare emozione a ogni singola battuta.
```

### Thriller / Suspense (Sussurrato e teso)
```text
[Elena | Serena | hushed near-whisper, anxious and breathless pace with micro-pauses before key words]: Shhh... hai sentito quel passo nel corridoio?
[Luca | Eric | low guarded tone, tense restrained whisper, steady downward cadence]: Non muoverti... restiamo dietro la porta.
```

### Audiolibro Intimo
```text
[Narratrice | Sohee | intimate audiobook narrator, soft velvety timbre, slow unhurried pace with gentle emotional cadences]: La pioggia batteva piano sui vetri della vecchia stazione... mentre l'ultimo treno spariva nella nebbia.
```

### Risoluzione rapida dei problemi
- **Troppo piatto?** Sostituisci aggettivi generici con verbi/immagini fisiche (*"tight jaw, controlled breath"*), poi prova 2–3 **seed** diversi.
- **Voce instabile o confusa?** Controlla che la regia non contenga contraddizioni (*"fast"* + *"slow"*) e mantienila sotto le 60 parole.
