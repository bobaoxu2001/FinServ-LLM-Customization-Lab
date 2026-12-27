from unittest.mock import Mock

import numpy as np
import pytest

from src.rag.chunker import Chunk
from src.rag.retriever import FaissRetriever, TfidfRetriever, build_retriever


@pytest.fixture(params=["tfidf", "faiss"])
def backend(request):
    chunks = [Chunk("doc-1", "card", "Card", "fees", "card fees")]
    if request.param == "tfidf":
        return TfidfRetriever(chunks)
    # No model download or native FAISS dependency in the contract suite.
    retriever = FaissRetriever.__new__(FaissRetriever)
    retriever.chunks = chunks
    retriever.model = Mock()
    retriever.model.encode.return_value = [[1.0]]
    retriever.index = Mock()
    retriever.index.search.return_value = (np.array([[1.0]]), np.array([[0]]))
    return retriever


@pytest.mark.parametrize("k", [0, -1, True, 0.5])
def test_invalid_bounds(backend, k):
    with pytest.raises(ValueError):
        backend.retrieve("fees", k=k)


def test_bound_and_blank(backend):
    assert backend.retrieve("   ") == []
    assert len(backend.retrieve("card", k=10**8)) == 1
    if backend.backend == "faiss-minilm":
        assert backend.index.search.call_args.args[1] == 1


def test_factory_validates_source_and_backend(tmp_path):
    with pytest.raises(ValueError, match="Unknown"):
        build_retriever(tmp_path, "typo")
    with pytest.raises(ValueError, match="No indexable"):
        build_retriever(tmp_path, "tfidf")
    (tmp_path / "card.md").write_text("# Card\n## Billing\nReview card fees")
    assert build_retriever(tmp_path, "tfidf").retrieve("unrelated") == []


def test_pipeline_can_run_without_artifacts_or_network():
    from src.models.baseline import Prediction
    from src.models.escalation import EscalationResult
    from src.rag.generator import ClaudeGenerator, TemplateGenerator
    from src.rag.pipeline import TriageModels, TriagePipeline

    models = TriageModels(Mock(), Mock(), Mock(), product_transformer=Mock())
    models.product_transformer.predict.return_value = Prediction("Card", 0.8, [])
    models.issue_baseline.predict.return_value = Prediction("Fees", 0.9, [])
    models.escalation.predict.return_value = EscalationResult(False, 0.1, [])
    retriever = Mock()
    retriever.retrieve.return_value = []
    generator = ClaudeGenerator.__new__(ClaudeGenerator)
    generator._fallback = TemplateGenerator()
    generator.client = Mock()
    pipeline = TriagePipeline(models=models, retriever=retriever, generator=generator)
    result = pipeline.triage("A concern")
    assert result.model_tier == "mixed"
    assert result.explanation == []
    models.product_baseline.explain.assert_not_called()
    assert result.agent_assist["human_review_required"]
    generator.client.messages.create.assert_not_called()
