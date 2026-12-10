"""A local scoring endpoint and the client that turns its answer into a decision.

The endpoint stands in for a model-serving service: it holds a model, looks up
features (simulated) and returns a probability, nothing else. The client owns
the latency budget, the policy and the rules, so an outage changes what the
client decides, never what the model is.

Both sides take their dependencies as arguments, so a test can hand them a fake
model, a fake transport or a fake clock.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol

import pandas as pd
import requests


class ProbabilityModel(Protocol):
    """Anything with a scikit-learn style ``predict_proba``."""

    def predict_proba(self, frame: pd.DataFrame) -> Any: ...


class DecisionPolicy(Protocol):
    """The part of ``churnrisk.policy.Policy`` the client needs."""

    timeout_seconds: float

    def decide(self, probability: float | None) -> str: ...

    def fail_action(self, action_type: str) -> tuple[str, str]: ...


class RuleSet(Protocol):
    """The part of ``churnrisk.rules.RuleEngine`` the client needs."""

    def apply(self, model_action: str, record: dict) -> tuple[str, list]: ...


class _QuietServer(ThreadingHTTPServer):
    """A client abandoning a hung request is expected here, not an incident."""

    daemon_threads = True

    def handle_error(self, request, client_address):  # noqa: D102
        pass


class ScoringEndpoint:
    """Serves ``POST /score`` for one model on a local port (0 picks a free one)."""

    def __init__(self, model: ProbabilityModel, features: Sequence[str], *,
                 host: str = "127.0.0.1", port: int = 0,
                 feature_lookup_ms: float = 3.0, outage_delay_seconds: float = 1.0):
        self.model = model
        self.features = list(features)
        self.feature_lookup_ms = feature_lookup_ms
        self.outage_delay_seconds = outage_delay_seconds
        self._outage = threading.Event()
        self._server = _QuietServer((host, port), self._handler_class())
        self._thread: threading.Thread | None = None

    # ---------------------------------------------------------- lifecycle --
    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/score"

    def start(self) -> ScoringEndpoint:
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def __enter__(self) -> ScoringEndpoint:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # -------------------------------------------------------------- outage --
    @property
    def outage(self) -> bool:
        return self._outage.is_set()

    def begin_outage(self) -> None:
        """From now on every request hangs rather than erroring: the worse case."""
        self._outage.set()

    def end_outage(self) -> None:
        self._outage.clear()

    # ------------------------------------------------------------- scoring --
    def predict(self, record: dict) -> float:
        time.sleep(self.feature_lookup_ms / 1000.0)        # online feature store lookup
        row = pd.DataFrame([record], columns=self.features)
        return float(self.model.predict_proba(row)[0, 1])

    def _handler_class(self) -> type[BaseHTTPRequestHandler]:
        endpoint = self

        class ScoreHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                if endpoint.outage:
                    time.sleep(endpoint.outage_delay_seconds)
                try:
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    probability = endpoint.predict(body["record"])
                    payload = json.dumps({"probability": round(probability, 6)}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass                               # the client already gave up on us

            def log_message(self, *args):
                pass

        return ScoreHandler


@dataclass(frozen=True)
class ScoredDecision:
    """One decision, with what produced it."""

    action: str
    probability: float | None
    latency_ms: float
    rules: list[str] = field(default_factory=list)
    note: str = ""


Transport = Callable[..., Any]


class DecisionClient:
    """Calls the endpoint inside the policy's budget, then applies the rules."""

    def __init__(self, url: str, policy: DecisionPolicy, rules: RuleSet,
                 features: Sequence[str], *, post: Transport = requests.post,
                 clock: Callable[[], float] = time.perf_counter):
        self.url = url
        self.policy = policy
        self.rules = rules
        self.features = list(features)
        self._post = post
        self._clock = clock

    def score(self, record: dict, action_type: str) -> ScoredDecision:
        started = self._clock()
        try:
            response = self._post(
                self.url,
                json={"record": {k: float(record[k]) for k in self.features}},
                timeout=self.policy.timeout_seconds,     # the budget, not the library default
            )
            probability = response.json()["probability"]
            model_action = self.policy.decide(probability)
            note = ""
        except requests.RequestException:
            # The model did not answer. The policy decides what that means, and it
            # is not the same answer for a checkout and for a withdrawal.
            probability = None
            model_action, note = self.policy.fail_action(action_type)

        elapsed_ms = (self._clock() - started) * 1000.0

        # The rules do not need the endpoint. They are the reason an outage
        # degrades the defense instead of removing it.
        final_action, hits = self.rules.apply(model_action, record)
        if hits and probability is None:
            note = f"model down; {hits[0].rule} rule fired: {hits[0].detail}"
        return ScoredDecision(final_action, probability, elapsed_ms, [hit.rule for hit in hits], note)


def load_serving_model(bundle: dict, model_name: str, registry_load: Callable[[str], Any],
                       fallback_label: str) -> tuple[Any, str]:
    """Load by registry alias, as a serving endpoint would; fall back to the bundle."""
    try:
        return registry_load(model_name), f"models:/{model_name}@champion"
    except Exception as error:                     # registry wiped or never populated
        return bundle["model"], f"{fallback_label} (registry unavailable: {type(error).__name__})"
