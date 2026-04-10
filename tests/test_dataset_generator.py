"""Tests for ech0 dataset generation pipeline."""
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ech0_dataset_generator import (
    TrainingExample,
    DomainDatasetGenerator,
    ReasoningDatasetGenerator,
    CreativityDatasetGenerator,
    LawDatasetGenerator,
    MaterialsScienceDatasetGenerator,
    AIMLDatasetGenerator,
    PromptEngineeringDatasetGenerator,
    CourtPredictionDatasetGenerator,
    StockPredictionDatasetGenerator,
    CryptoDatasetGenerator,
    AdvancedSoftwareDatasetGenerator,
)


# ─── TrainingExample ───

class TestTrainingExample:
    def test_creation(self):
        ex = TrainingExample(
            instruction="Test instruction",
            input="Test input",
            output="Test output",
            domain="test",
            category="unit",
            difficulty="easy",
        )
        assert ex.instruction == "Test instruction"
        assert ex.domain == "test"

    def test_to_dict(self):
        ex = TrainingExample(
            instruction="I", input="", output="O",
            domain="d", category="c", difficulty="medium",
        )
        d = ex.to_dict()
        assert isinstance(d, dict)
        assert d["instruction"] == "I"
        assert d["difficulty"] == "medium"

    def test_metadata_default_none(self):
        ex = TrainingExample(
            instruction="I", input="", output="O",
            domain="d", category="c", difficulty="easy",
        )
        assert ex.metadata is None


# ─── Domain Generators ───

ALL_GENERATORS = [
    ReasoningDatasetGenerator,
    CreativityDatasetGenerator,
    LawDatasetGenerator,
    MaterialsScienceDatasetGenerator,
    AIMLDatasetGenerator,
    PromptEngineeringDatasetGenerator,
    CourtPredictionDatasetGenerator,
    StockPredictionDatasetGenerator,
    CryptoDatasetGenerator,
    AdvancedSoftwareDatasetGenerator,
]


@pytest.mark.parametrize("GeneratorClass", ALL_GENERATORS)
class TestDomainGenerators:
    def test_instantiation(self, GeneratorClass):
        gen = GeneratorClass()
        assert gen.domain_name
        assert len(gen.categories) > 0

    def test_generate_returns_list(self, GeneratorClass):
        gen = GeneratorClass()
        examples = gen.generate_examples(10)
        assert isinstance(examples, list)
        assert len(examples) > 0

    def test_examples_are_training_examples(self, GeneratorClass):
        gen = GeneratorClass()
        examples = gen.generate_examples(5)
        for ex in examples:
            assert isinstance(ex, TrainingExample)
            assert ex.instruction
            assert ex.output
            assert ex.domain == gen.domain_name

    def test_save_dataset(self, GeneratorClass, tmp_path):
        gen = GeneratorClass()
        # Need enough examples so per_category >= 1 (max 10 categories)
        gen.generate_examples(50)
        out = str(tmp_path / "test_dataset.json")
        gen.save_dataset(out)
        assert os.path.exists(out)
        with open(out) as f:
            data = json.load(f)
        assert isinstance(data, list)
        assert len(data) > 0


# ─── Grounded Generator ───

class TestGroundedGenerator:
    def test_import(self):
        from ech0_grounded_dataset_generator import GroundedKnowledgeBase
        kb = GroundedKnowledgeBase()
        assert hasattr(kb, "MATHEMATICAL_FACTS")


# ─── Large Dataset Generator ───

class TestLargeDatasetGenerator:
    def test_import(self):
        from ech0_large_dataset_generator import DiverseTemplateGenerator
        gen = DiverseTemplateGenerator()
        assert hasattr(gen, "logic_topics")


# ─── Evaluation Framework ───

class TestEvaluationFramework:
    def test_import(self):
        from ech0_evaluation_framework import Ech0EvaluationFramework, EvaluationResult
        fw = Ech0EvaluationFramework()
        assert fw is not None

    def test_evaluation_result(self):
        from ech0_evaluation_framework import EvaluationResult
        r = EvaluationResult(
            domain="test", category="unit", metric_name="accuracy",
            score=0.95, total_samples=100, passed_samples=95,
        )
        assert r.score == 0.95


# ─── Ollama Integration ───

class TestOllamaIntegration:
    def test_config_defaults(self):
        from ech0_ollama_integration import OllamaConfig
        cfg = OllamaConfig()
        assert cfg.base_url == "http://localhost:11434"
        assert cfg.model == "mistral"
        assert cfg.timeout == 300
