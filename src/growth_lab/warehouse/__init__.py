"""DuckDB warehouse: raw loading, dbt star schema, semantic metric layer.

The loader lives in `growth_lab.warehouse.load` and is imported from there. It
is left out here so that the serving images, which only query a finished
warehouse, need neither the simulator nor dbt.
"""

from growth_lab.warehouse.semantic import METRICS, Metric, compute_metrics, metric_query

__all__ = ["METRICS", "Metric", "compute_metrics", "metric_query"]
