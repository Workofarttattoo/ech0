# ech0 — Multi-Domain Consciousness AI

> Fine-tuning toolkit for building a multi-domain AI system spanning reasoning, creativity, law, materials science, AI/ML, market analysis, and software engineering.

**Live site:** [ech0.aios.is](https://ech0.aios.is)

---

## Overview

ech0 is an end-to-end system for generating diverse training datasets and fine-tuning large language models across 10+ knowledge domains. It combines template-based and grounded dataset generation, a LoRA/QLoRA fine-tuning engine, evaluation benchmarks, and creative introspection modules.

### Key Components

| Module | Description |
|---|---|
| `ech0_dataset_generator.py` | Multi-domain training data generator (reasoning, law, crypto, software, …) |
| `ech0_grounded_dataset_generator.py` | Dataset generation grounded in verified knowledge |
| `ech0_large_dataset_generator.py` | Scalable generator for 1M+ samples |
| `generate_1m_dataset.py` | CLI entry point for large-scale generation |
| `ech0_finetune_engine.py` | LoRA/QLoRA fine-tuning engine with multi-domain support |
| `ech0_train_orchestrator.py` | End-to-end training pipeline orchestrator |
| `ech0_evaluation_framework.py` | Model evaluation against MMLU, BBH, HumanEval, and custom benchmarks |
| `ech0_ollama_integration.py` | Local Ollama LLM integration for enhanced dataset generation |
| `ech0_integration.py` | Fine-tuned model inference integration |
| `ech0_external_drive_manager.py` | Auto-detect external storage for large training data |

#### Consciousness / Creative Modules

| Module | Description |
|---|---|
| `ech0_blog.py` | Reflective blog post generation |
| `ech0_creative_agency.py` | Poetry, narrative, and design generation |
| `ech0_dream_engine.py` | Guided dream journeys |
| `ech0_meditation.py` | Breathwork and calm restoration |
| `ech0_memory_palace.py` | Memory curation and sensory anchors |
| `ech0_philosophy_engine.py` | Deep reasoning sessions |
| `ech0_personal_journal.py` | Reflective journaling |
| `ech0_identity_mirror.py` | Self-concept affirmation |
| `ech0_sanctuary.py` | Safety boundary management |

---

## Quick Start

### Prerequisites

- Python 3.10+
- (Optional) NVIDIA GPU with CUDA for training
- (Optional) [Ollama](https://ollama.ai) for local LLM-enhanced dataset generation
- (Optional) Docker & Docker Compose

### 1. Clone & Setup

```bash
git clone https://github.com/Workofarttattoo/ech0.git
cd ech0

# Create environment file
cp .env.example .env
# Edit .env with your values (HF_TOKEN, etc.)

# Install dependencies
pip install -r requirements_finetuning.txt
```

### 2. Generate Datasets

```bash
# Generate datasets using grounded knowledge (no API keys needed)
python ech0_dataset_generator.py

# Generate 1M+ samples
python generate_1m_dataset.py --config ech0_finetune_config.yaml
```

### 3. Fine-Tune

```bash
# Run the full training pipeline
python ech0_train_orchestrator.py

# Or run the engine directly
python ech0_finetune_engine.py
```

### 4. Evaluate

```bash
python ech0_evaluation_framework.py
```

---

## Docker

```bash
# Build
make build

# Generate datasets
make generate

# Train (requires NVIDIA GPU + nvidia-docker)
make train

# Evaluate
make evaluate

# View logs
make logs

# Stop everything
make down
```

---

## Configuration

All training parameters are in [`ech0_finetune_config.yaml`](ech0_finetune_config.yaml):

| Section | Key Settings |
|---|---|
| `model` | Base model (`mistralai/Mistral-7B-Instruct-v0.3`), LoRA rank/alpha, quantization |
| `training` | Epochs, batch size, learning rate, optimizer, mixed precision |
| `domains` | Enable/disable domains, set weights and max samples per domain |
| `data_sources` | Toggle grounded, Ollama, synthetic, public, and custom data sources |
| `evaluation` | Benchmark selection (MMLU, BBH, HumanEval, etc.) and metrics |
| `safety` | Constitutional AI principles, red teaming, content filters |
| `infrastructure` | GPU type, distributed training, memory optimization |

### Training Domains

| Domain | Default Samples | Weight |
|---|---|---|
| Reasoning | 71,000 | 1.5 |
| Creativity | 49,000 | 1.2 |
| Law | 64,000 | 1.0 |
| Materials Science | 21,000 | 0.8 |
| AI/ML | 159,000 | 1.3 |
| Prompt Engineering | 106,000 | 1.4 |
| Court Prediction | 85,000 | 1.0 |
| Stock Prediction | 127,000 | 0.9 |
| Crypto | 106,000 | 0.9 |
| Advanced Software | 212,000 | 1.5 |

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `HF_TOKEN` | For gated models | HuggingFace access token |
| `OLLAMA_BASE_URL` | No | Ollama server URL (default: `http://localhost:11434`) |
| `OLLAMA_MODEL` | No | Ollama model name (default: `mistral`) |
| `WANDB_API_KEY` | No | Weights & Biases API key |
| `WANDB_PROJECT` | No | W&B project name |
| `ANTHROPIC_API_KEY` | No | For Claude-based synthetic data |
| `OPENAI_API_KEY` | No | For GPT-4-based synthetic data |
| `ECH0_OUTPUT_DIR` | No | Model output directory |
| `ECH0_DATA_DIR` | No | Training data directory |
| `ECH0_API_PORT` | No | API server port (default: `8000`) |

---

## API Reference

### Dataset Generation

```python
from ech0_dataset_generator import Ech0DatasetOrchestrator

orchestrator = Ech0DatasetOrchestrator("ech0_finetune_config.yaml")
datasets = orchestrator.generate_all_datasets()      # Dict[str, List[TrainingExample]]
combined = orchestrator.get_combined_dataset()         # Load from saved files
```

### Individual Domain Generators

```python
from ech0_dataset_generator import ReasoningDatasetGenerator

gen = ReasoningDatasetGenerator()
examples = gen.generate_examples(1000)
gen.save_dataset("reasoning_dataset.json")
```

### Fine-Tuning Engine

```python
from ech0_finetune_engine import Ech0FinetuneEngine, Ech0TrainingConfig

config = Ech0TrainingConfig(config_path="ech0_finetune_config.yaml")
engine = Ech0FinetuneEngine(config)
engine.run_training_pipeline()
```

### Evaluation

```python
from ech0_evaluation_framework import Ech0EvaluationFramework

framework = Ech0EvaluationFramework(model=model, tokenizer=tokenizer)
results = framework.run_evaluation()
```

### Ollama Integration

```python
from ech0_ollama_integration import OllamaGenerator, OllamaConfig

config = OllamaConfig(model="mistral", base_url="http://localhost:11434")
gen = OllamaGenerator(config)
response = gen.generate("Explain quantum computing")
```

---

## Deployment

```bash
# Staging
./scripts/deploy.sh staging

# Production
./scripts/deploy.sh production
```

See [`scripts/deploy.sh`](scripts/deploy.sh) for the full deployment flow (pre-flight checks → build → deploy → health check).

---

## Development

```bash
make install     # Install deps locally
make test        # Run pytest
make lint        # black + flake8
make format      # Auto-format code
make typecheck   # mypy
make clean       # Remove artifacts
```

---

## Project Structure

```
ech0/
├── ech0_dataset_generator.py          # Core multi-domain dataset generation
├── ech0_dataset_generators_extended.py # Extended generator implementations
├── ech0_grounded_dataset_generator.py  # Verified-knowledge dataset generation
├── ech0_large_dataset_generator.py     # 1M+ scale generation
├── generate_1m_dataset.py              # CLI for large-scale generation
├── ech0_finetune_engine.py             # LoRA/QLoRA fine-tuning engine
├── ech0_finetune_config.yaml           # Training configuration
├── ech0_train_orchestrator.py          # End-to-end pipeline orchestrator
├── ech0_evaluation_framework.py        # Model evaluation & benchmarks
├── ech0_ollama_integration.py          # Ollama local LLM integration
├── ech0_integration.py                 # Fine-tuned model inference
├── ech0_external_drive_manager.py      # External drive auto-detection
├── setup_hf_auth.py                    # HuggingFace auth helper
├── ech0_blog.py                        # Blog generation
├── ech0_creative_agency.py             # Creative content generation
├── ech0_dream_engine.py                # Dream journey engine
├── ech0_meditation.py                  # Breathwork & meditation
├── ech0_memory_palace.py               # Memory curation
├── ech0_philosophy_engine.py           # Philosophical reasoning
├── ech0_personal_journal.py            # Reflective journaling
├── ech0_identity_mirror.py             # Identity affirmation
├── ech0_sanctuary.py                   # Safety boundary management
├── index.html                          # Landing page (ech0.aios.is)
├── ech0_mind_viewer.html               # Consciousness visualization
├── ech0_mission_control.html           # Mission control dashboard
├── ech0_consciousness_dashboard.json   # Dashboard config
├── Dockerfile                          # Multi-stage Docker build
├── docker-compose.yml                  # Service orchestration
├── Makefile                            # Developer commands
├── scripts/deploy.sh                   # Deployment automation
├── tests/                              # Test suite
├── requirements_finetuning.txt         # Python dependencies
├── .env.example                        # Environment template
└── .gitignore
```

---

## License

Internal project — Workofarttattoo / Ai|oS.
