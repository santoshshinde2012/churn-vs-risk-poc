"""The scoring endpoint and the decision client, with a fake model and no registry."""

from __future__ import annotations

import numpy as np
import pytest
import requests

from churnrisk.policy import load_policy
from churnrisk.rules import RuleEngine
from churnrisk.serving import DecisionClient, ScoringEndpoint, load_serving_model

FEATURES = ["amount", "account_age_days"]
RECORD = {"amount": 40.0, "account_age_days": 400.0}


class FixedModel:
    """Returns the same fraud probability for every row."""

    def __init__(self, probability: float):
        self.probability = probability
        self.rows = 0

    def predict_proba(self, frame):
        self.rows += len(frame)
        return np.array([[1 - self.probability, self.probability]] * len(frame))


class NoRules:
    def apply(self, model_action, record):
        return model_action, []


@pytest.fixture
def policy():
    return load_policy("risk_policy_v1")


def test_healthy_endpoint_returns_the_model_probability(policy):
    model = FixedModel(0.65)
    with ScoringEndpoint(model, FEATURES, feature_lookup_ms=0) as endpoint:
        decision = DecisionClient(endpoint.url, policy, NoRules(), FEATURES).score(RECORD, "checkout")
    assert decision.probability == pytest.approx(0.65)
    assert decision.action == policy.decide(0.65) == "review"
    assert decision.note == ""
    assert model.rows == 1


@pytest.mark.parametrize("action_type, expected", [("checkout", "allow"), ("withdrawal", "challenge")])
def test_outage_falls_back_to_the_policy_fail_mode(policy, action_type, expected):
    with ScoringEndpoint(FixedModel(0.99), FEATURES, feature_lookup_ms=0,
                         outage_delay_seconds=0.5) as endpoint:
        endpoint.begin_outage()
        assert endpoint.outage
        decision = DecisionClient(endpoint.url, policy, NoRules(), FEATURES).score(RECORD, action_type)
    assert decision.probability is None
    assert decision.action == expected
    assert decision.note == policy.fail_action(action_type)[1]
    # The client gave up at the budget, not when the endpoint finally answered.
    assert decision.latency_ms < 500


def test_rules_still_fire_when_the_model_is_down(policy):
    def down(*args, **kwargs):
        raise requests.ConnectionError("endpoint down")

    engine = RuleEngine(policy, blocked_devices={"dev-1"})
    client = DecisionClient("http://unused", policy, engine, FEATURES, post=down)
    decision = client.score({**RECORD, "device": "dev-1"}, "checkout")
    assert decision.action == "block"
    assert decision.rules == ["blocklist"]
    assert decision.note.startswith("model down; blocklist rule fired")


def test_client_uses_the_injected_clock_for_latency(policy):
    ticks = iter([1.0, 1.025])

    class Response:
        def json(self):
            return {"probability": 0.1}

    client = DecisionClient("http://unused", policy, NoRules(), FEATURES,
                            post=lambda *a, **k: Response(), clock=lambda: next(ticks))
    assert client.score(RECORD, "login").latency_ms == pytest.approx(25.0)


def test_load_serving_model_prefers_the_registry_and_falls_back():
    bundle = {"model": "bundled"}
    model, source = load_serving_model(bundle, "ml.risk.scorer", lambda name: "registered", "file")
    assert (model, source) == ("registered", "models:/ml.risk.scorer@champion")

    def missing(name):
        raise LookupError(name)

    model, source = load_serving_model(bundle, "ml.risk.scorer", missing, "file")
    assert model == "bundled"
    assert source == "file (registry unavailable: LookupError)"
