"""KVShareArena: evaluation harness, method interface, and CPU scorer for KV-cache reuse
across prompt contexts and model checkpoints.

- contract: BaseRepairMethod, AnswerResult, and register (the method interface).
- harness / cli: `kva run|score|validate|submit|data|methods`.
- scoring: LongBench token-level F1, PGR, and paired bootstrap comparisons."""
__version__ = "0.1.0"

from kvsharearena.contract import AnswerResult, BaseRepairMethod, get_method, list_methods, register  # noqa: F401
