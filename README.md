# Bimodal Affective Alignment System

> Resolving Affective Dissonance in Human-Computer Interaction

A real-time, bimodal emotion-sensing framework that detects **what you type** and **what your face shows** — then fuses both signals to generate empathetic, context-aware responses. When your words and expressions disagree, the system flags it as *affective dissonance* and adapts accordingly.

---

## Architecture

```
┌──────────────┐     ┌──────────────┐
│  Text Input  │     │   Webcam     │
└──────┬───────┘     └──────┬───────┘
       │                    │
       ▼                    ▼
┌──────────────┐     ┌──────────────┐
│  Linguistic  │     │   Visual     │
│   Sensor     │     │   Sensor     │
│  (BERT)      │     │  (ResNet-50) │
└──────┬───────┘     └──────┬───────┘
       │   7-class FER      │
       │   probabilities    │
       ▼                    ▼
      ┌──────────────────────┐
      │    Fusion Layer      │
      │  α·P_text + (1-α)·  │
      │       P_face         │
      └──────────┬───────────┘
                 │
          ┌──────┴──────┐
          │  Dissonance  │
          │  Detection   │
          │ (Cosine Sim) │
          └──────┬───────┘
                 │
                 ▼
      ┌──────────────────────┐
      │ Empathetic Synthesizer│
      │     (FLAN-T5)        │
      └──────────────────────┘
```

### Modules

| Module | File | Model | Role |
|--------|------|-------|------|
| **Linguistic Sensor** | `src/text_sensor.py` | `bert-base-uncased` fine-tuned on GoEmotions | Maps 28 GoEmotions labels → 7 FER classes |
| **Visual Sensor** | `src/vision_sensor.py` | `ResNet-50` fine-tuned on FER2013 | Real-time face detection (Haar Cascade) + emotion classification |
| **Fusion Layer** | `src/fusion.py` | — | Weighted fusion with configurable α; cosine-distance dissonance detection |
| **Empathetic Synthesizer** | `src/llm_synth.py` | `FLAN-T5-small` | Generates emotion-aware conversational responses |
| **Application** | `src/app.py` | — | Gradio web UI with real-time webcam streaming and experiment logging |

---

## Key Features

- **Dual-modal emotion inference** — text and facial expression analysis running in parallel
- **Affective dissonance detection** — flags mismatches between spoken and expressed emotions using cosine similarity
- **Configurable trust-weight (α)** — slide between text-only (`α = 1.0`), balanced fusion (`α = 0.5`), and vision-only (`α = 0.0`)
- **Strict vs. Enhanced mode** — toggle between pure pipeline inference and real-world HCI optimizations
- **Experiment logging** — every interaction is logged to `experiment_logs.csv` with full probability distributions, latency, and dissonance metrics
- **Safety guardrails** — crisis detection filters and toxic-positivity prevention in response generation

---

## Requirements

- **Python** 3.10+
- **Webcam** (for facial expression analysis)
- **GPU** (optional — CUDA auto-detected; falls back to CPU)

### Dependencies

```
torch
torchvision
transformers
opencv-python
gradio
pandas
scipy
numpy
```

### Install

```bash
pip install torch torchvision transformers opencv-python gradio pandas scipy numpy
```

---

## Quick Start

```bash
# 1. Clone the repository
git clone <repo-url> && cd "HCI Project"

# 2. Install dependencies
pip install torch torchvision transformers opencv-python gradio pandas scipy numpy

# 3. Launch the application
python src/app.py
```

Open your browser at **http://127.0.0.1:7860**

> **Note:** The first launch downloads BERT, ResNet-50, and FLAN-T5 weights from HuggingFace (~1 GB total). Subsequent launches use the local cache.

### Usage

1. Allow webcam access when prompted
2. Type a message in the text input
3. Click **Submit Message**
4. View the fused emotion, dissonance status, and generated response

---

## Strict Mode vs. Enhanced Mode

| Aspect | Strict Mode ✅ | Enhanced Mode |
|--------|---------------|---------------|
| **Fusion** | Pure `argmax(α·P_text + (1-α)·P_face)` | Adaptive α adjustment for neutral-face and high-disagreement cases |
| **Text Processing** | Raw GoEmotions → FER mapping only | Lexical boosting + neutral-bias rebalancing |
| **Dissonance** | Cosine threshold + confidence gates | Includes social-masking phrase detection (e.g., *"I'm fine"*) |
| **Response Generation** | Full LLM inference for all inputs | Fast-path routing for common emotional states |
| **Purpose** | Academic evaluation & baseline validation | Real-world interactive deployment |

Strict mode is **enabled by default** for reproducible evaluation.

---

## Experiment Logging

Every interaction appends a row to `experiment_logs.csv` with:

| Field | Description |
|-------|-------------|
| `P_text` / `P_face` / `P_fusion` | Full 7-class probability distributions |
| `Fused_Emotion` | Final emotion after weighted fusion |
| `Dissonance_Flag` | Whether text ↔ face mismatch was detected |
| `Dissonance_Severity` | Cosine distance between P_text and P_face |
| `Latency_ms` | End-to-end processing time |
| `Active_Alpha` | The α value used (may differ from slider in enhanced mode) |

---

## Project Structure

```
HCI Project/
├── src/
│   ├── app.py              # Gradio UI + orchestration
│   ├── text_sensor.py       # BERT-based text emotion pipeline
│   ├── vision_sensor.py     # ResNet-50 facial emotion pipeline
│   ├── fusion.py            # Weighted fusion + dissonance detection
│   └── llm_synth.py         # FLAN-T5 response generation
├── Output Screenshots/      # Sample output captures
├── experiment_logs.csv      # Auto-generated experiment telemetry
├── HCI Report.pdf           # Academic report
├── BimodalAffectiveAlignment.pptx
└── README.md
```

---

## Privacy

All facial expression processing happens **locally in real-time**. No video data is recorded, transmitted, or stored.
