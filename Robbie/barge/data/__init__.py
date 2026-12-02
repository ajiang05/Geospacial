"""Data layer: fetchers, synthetic fallbacks and the point-in-time weekly panel."""
from barge.data.panel import (  # noqa: F401
    CONTRACT_COLUMNS,
    align_weekly,
    available_friday,
    build_panel,
    coverage_table,
    load_panel,
    print_summary,
)

__all__ = ["build_panel", "load_panel", "align_weekly", "available_friday", "coverage_table",
           "print_summary", "CONTRACT_COLUMNS"]


if __name__ == "__main__":  # pragma: no cover
    build_panel(refresh=True)
