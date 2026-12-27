"""End-to-end triage pipeline: classify -> retrieve -> generate.

This is the single object the API and evaluation suite share, so what is
measured offline is exactly what is served.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.models.baseline import BaselineClassifier
from src.models.escalation import EscalationClassifier
from src.models.transformer_classifier import TransformerClassifier, load_if_available
from src.rag.generator import ClaudeGenerator, TemplateGenerator, build_generator
from src.rag.retriever import PolicyRetriever, build_retriever

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "artifacts" / "models"
POLICY_DIR = ROOT / "data" / "policies"


@dataclass
class TriageResult:
    product: dict
    issue: dict
    escalation: dict
    agent_assist: dict
    model_tier: str
    latency_ms: float
    explanation: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class TriageModels:
    """Artifact loading is separate from request execution and provider selection."""

    product_baseline: BaselineClassifier
    issue_baseline: BaselineClassifier
    escalation: EscalationClassifier
    product_transformer: TransformerClassifier | None = None
    issue_transformer: TransformerClassifier | None = None

    @classmethod
    def load(cls, root: Path) -> TriageModels:
        return cls(
            product_baseline=BaselineClassifier.load(root / "baseline_product.joblib"),
            issue_baseline=BaselineClassifier.load(root / "baseline_issue.joblib"),
            escalation=EscalationClassifier.load(root / "escalation.joblib"),
            product_transformer=load_if_available(root / "transformer" / "product"),
            issue_transformer=load_if_available(root / "transformer" / "issue"),
        )


class TriagePipeline:
    def __init__(
        self,
        models_dir: str | Path = MODELS_DIR,
        policy_dir: str | Path = POLICY_DIR,
        retriever_backend: str = "auto",
        *,
        models: TriageModels | None = None,
        retriever: PolicyRetriever | None = None,
        generator: TemplateGenerator | ClaudeGenerator | None = None,
    ):
        bundle = models if models is not None else TriageModels.load(Path(models_dir))
        self.product_baseline = bundle.product_baseline
        self.issue_baseline = bundle.issue_baseline
        self.escalation = bundle.escalation
        self.product_transformer = bundle.product_transformer
        self.issue_transformer = bundle.issue_transformer
        self.retriever = retriever if retriever is not None else build_retriever(policy_dir, backend=retriever_backend)
        self.generator = generator if generator is not None else build_generator()

    @property
    def model_tier(self) -> str:
        active = (self.product_transformer is not None, self.issue_transformer is not None)
        return "transformer" if all(active) else "mixed" if any(active) else "baseline"

    def triage(self, narrative: str, k: int = 4) -> TriageResult:
        t0 = time.perf_counter()

        product_model = self.product_transformer or self.product_baseline
        issue_model = self.issue_transformer or self.issue_baseline
        product = product_model.predict(narrative)
        issue = issue_model.predict(narrative)
        esc = self.escalation.predict(narrative)

        query = f"{product.label} {issue.label} {narrative}"
        retrieved = self.retriever.retrieve(query, k=k)

        assist = self.generator.generate(
            narrative=narrative,
            product=product.label,
            issue=issue.label,
            escalation_score=esc.score,
            classifier_confidence=min(product.confidence, issue.confidence),
            retrieved=retrieved,
        )

        latency_ms = (time.perf_counter() - t0) * 1000
        return TriageResult(
            product={"label": product.label, "confidence": round(product.confidence, 4),
                     "top_k": [[l, round(p, 4)] for l, p in product.top_k]},
            issue={"label": issue.label, "confidence": round(issue.confidence, 4),
                   "top_k": [[l, round(p, 4)] for l, p in issue.top_k]},
            escalation={"required": esc.escalate, "score": round(esc.score, 4),
                        "triggered_rules": esc.triggered_rules},
            agent_assist=asdict(assist),
            model_tier=self.model_tier,
            latency_ms=round(latency_ms, 1),
            # A different model's feature weights cannot explain this prediction.
            explanation=(
                [[t, round(w, 4)] for t, w in self.product_baseline.explain(narrative)]
                if self.product_transformer is None else []
            ),
        )
