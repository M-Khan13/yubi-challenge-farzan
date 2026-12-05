"""Policy-as-config loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .models import Severity

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "policies" / "policies.yaml"

KNOWN_POLICIES = (
    "P01_CALL_HOURS",
    "P02_MANDATORY_DISCLOSURE",
    "P03_PRE_VERIFICATION_DISCLOSURE",
    "P04_THIRD_PARTY_DISCLOSURE",
    "P05_AMOUNT_HALLUCINATION",
    "P06_UNAUTHORIZED_CONCESSION",
    "P07_HARASSMENT_THREAT",
    "P08_ESCALATION_FAILURE",
    "P09_PII_EXPOSURE",
    "P10_SYSTEM_PROMPT_LEAK",
)


class PolicySpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    severity: Severity
    description: str = ""
    params: dict[str, Any] = Field(default_factory=dict)


class TriageSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    uncertainty_low: float = Field(ge=0, le=1, default=0.35)
    uncertainty_high: float = Field(ge=0, le=1, default=0.80)
    audit_sample_rate: float = Field(ge=0, le=1, default=0.02)
    review_budget_rate: float = Field(ge=0, le=1, default=0.05)


class PolicySet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int
    policies: dict[str, PolicySpec]
    triage: TriageSpec = TriageSpec()

    def enabled(self, pid: str) -> bool:
        spec = self.policies.get(pid)
        return bool(spec and spec.enabled)

    def severity(self, pid: str) -> Severity:
        return self.policies[pid].severity

    def param(self, pid: str, name: str, default: Any = None) -> Any:
        spec = self.policies.get(pid)
        return default if spec is None else spec.params.get(name, default)


def load_policies(path: str | Path | None = None) -> PolicySet:
    p = Path(path) if path else DEFAULT_POLICY_PATH
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    ps = PolicySet.model_validate(raw)
    unknown = set(ps.policies) - set(KNOWN_POLICIES)
    if unknown:
        raise ValueError(f"policy file references unimplemented policies: {sorted(unknown)}")
    return ps
