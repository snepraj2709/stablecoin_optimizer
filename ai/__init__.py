"""
AI Module for Stablecoin Optimizer

This module provides AI-powered capabilities for:
- Transaction insights and analytics
- Route optimization recommendations
- Compliance risk scoring
- Anomaly detection
- Predictive analytics
"""

# Core AI insights
from .ai_insights import (
    AIInsightsEngine,
    generate_insights
)

# Integration and analytics
from .ai_integration import (
    get_transaction_insights,
    build_metrics_from_transfers,
    detect_anomalies_statistical,
    calculate_trend,
    analyze_route_performance,
    predict_cost_trend,
    generate_route_recommendations
)

# Compliance
from .compliance_agent import (
    ComplianceAgent,
    ComplianceCheck
)

# Utilities
from .ai_utils import (
    AICache,
    PromptTemplates,
    ResponseValidator,
    APICallOptimizer,
    get_cache,
    get_api_optimizer,
    batch_ai_calls
)

__all__ = [
    # Core insights
    "AIInsightsEngine",
    "generate_insights",
    # Analytics functions
    "get_transaction_insights",
    "build_metrics_from_transfers",
    "detect_anomalies_statistical",
    "calculate_trend",
    "analyze_route_performance",
    "predict_cost_trend",
    "generate_route_recommendations",
    # Compliance
    "ComplianceAgent",
    "ComplianceCheck",
    # Utilities
    "AICache",
    "PromptTemplates",
    "ResponseValidator",
    "APICallOptimizer",
    "get_cache",
    "get_api_optimizer",
    "batch_ai_calls"
]

__version__ = "2.0.0"
