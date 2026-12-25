"""ZeroMem (零忆) core package tailored for ZeroMem-Core-4B (compatible with Qwen3.5-4B-Memory-V2)."""

from .audit import audit_rules_vs_memory
from .expiry import parse_until_date
from .governance import restore_evicted, retract_record, soft_evict
from .memory import Memory, RecallHit, RememberResult, deduplicate_recall_evidence, format_recall_context
from .portability import backup_database, export_markdown
from .trace import summarize_traces
from .updater import (
    UpdateApplyResult,
    UpdateCheckResult,
    apply_update,
    check_for_update,
    set_auto_check,
    snooze_update,
)

__version__ = "0.2.3"

__all__ = [
    "Memory",
    "RecallHit",
    "RememberResult",
    "UpdateApplyResult",
    "UpdateCheckResult",
    "__version__",
    "apply_update",
    "audit_rules_vs_memory",
    "backup_database",
    "check_for_update",
    "deduplicate_recall_evidence",
    "export_markdown",
    "format_recall_context",
    "parse_until_date",
    "restore_evicted",
    "retract_record",
    "set_auto_check",
    "snooze_update",
    "soft_evict",
    "summarize_traces",
]
