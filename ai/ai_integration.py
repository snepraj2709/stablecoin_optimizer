# ai_integration.py
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timezone
from .ai_insights import generate_insights, AIInsightsEngine
import os
import pandas as pd
import numpy as np
from collections import Counter

def detect_anomalies_statistical(values: List[float], threshold: float = 2.5) -> List[int]:
    """
    Detect anomalies using modified Z-score method (MAD - Median Absolute Deviation).
    Returns indices of anomalous values.

    Args:
        values: List of numeric values
        threshold: Number of MADs from median to consider anomalous (default: 2.5)

    Returns:
        List of indices where anomalies were detected
    """
    if not values or len(values) < 3:
        return []

    values_arr = np.array(values)
    median = np.median(values_arr)
    mad = np.median(np.abs(values_arr - median))

    if mad == 0:
        return []

    modified_z_scores = 0.6745 * (values_arr - median) / mad
    anomaly_indices = np.where(np.abs(modified_z_scores) > threshold)[0].tolist()

    return anomaly_indices

def calculate_trend(values: List[float], window_size: int = 5) -> Dict[str, Any]:
    """
    Calculate trend statistics using moving averages.

    Args:
        values: Time-series values
        window_size: Window size for moving average

    Returns:
        Dict with trend metrics (direction, strength, recent_change_pct)
    """
    if not values or len(values) < window_size:
        return {"direction": "insufficient_data", "strength": 0.0, "recent_change_pct": 0.0}

    values_arr = np.array(values)

    # Simple moving average
    ma = np.convolve(values_arr, np.ones(window_size)/window_size, mode='valid')

    if len(ma) < 2:
        return {"direction": "flat", "strength": 0.0, "recent_change_pct": 0.0}

    # Calculate slope of recent MA
    recent_slope = ma[-1] - ma[0]
    slope_pct = (recent_slope / ma[0] * 100) if ma[0] != 0 else 0.0

    # Determine direction
    if abs(slope_pct) < 1:
        direction = "flat"
    elif slope_pct > 0:
        direction = "increasing"
    else:
        direction = "decreasing"

    # Calculate recent change percentage
    recent_change_pct = ((values_arr[-1] - values_arr[0]) / values_arr[0] * 100) if values_arr[0] != 0 else 0.0

    return {
        "direction": direction,
        "strength": abs(slope_pct),
        "recent_change_pct": recent_change_pct
    }

def analyze_route_performance(transfers: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Analyze route performance metrics including cost efficiency, reliability, and speed.

    Args:
        transfers: List of transfer dictionaries

    Returns:
        Dict with route performance analytics
    """
    route_stats = {}

    for t in transfers:
        route_id = (t.get("selected_route") or {}).get("id") or t.get("selected_route_id") or "unknown"

        if route_id not in route_stats:
            route_stats[route_id] = {
                "costs": [],
                "times": [],
                "amounts": [],
                "success_count": 0,
                "failure_count": 0
            }

        stats = route_stats[route_id]
        stats["amounts"].append(t.get("amount", 0.0))
        stats["costs"].append(t.get("route_cost_bps", 0.0))
        stats["times"].append(t.get("settlement_time_sec", 0.0))

        if t.get("status") == "SUCCESS":
            stats["success_count"] += 1
        else:
            stats["failure_count"] += 1

    # Calculate aggregated metrics per route
    route_performance = {}
    for route_id, stats in route_stats.items():
        total_txs = stats["success_count"] + stats["failure_count"]

        route_performance[route_id] = {
            "avg_cost_bps": np.mean(stats["costs"]) if stats["costs"] else 0.0,
            "std_cost_bps": np.std(stats["costs"]) if len(stats["costs"]) > 1 else 0.0,
            "avg_time_sec": np.mean(stats["times"]) if stats["times"] else 0.0,
            "total_volume": sum(stats["amounts"]),
            "transaction_count": total_txs,
            "success_rate": (stats["success_count"] / total_txs * 100) if total_txs > 0 else 0.0,
            "cost_trend": calculate_trend(stats["costs"]),
            "cost_volatility": np.std(stats["costs"]) if len(stats["costs"]) > 1 else 0.0
        }

    # Rank routes by overall performance score
    for route_id, perf in route_performance.items():
        # Lower cost + higher success rate + lower time = better score
        cost_score = 100 - min(perf["avg_cost_bps"], 100)  # Invert cost (lower is better)
        speed_score = max(0, 100 - perf["avg_time_sec"] / 60)  # Convert to minutes, invert
        reliability_score = perf["success_rate"]

        # Weighted overall score
        overall_score = (cost_score * 0.4 + speed_score * 0.3 + reliability_score * 0.3)
        perf["overall_performance_score"] = overall_score

    # Sort by performance score
    ranked_routes = sorted(
        route_performance.items(),
        key=lambda x: x[1]["overall_performance_score"],
        reverse=True
    )

    return {
        "route_metrics": route_performance,
        "top_performers": [{"route": r[0], **r[1]} for r in ranked_routes[:5]],
        "underperformers": [{"route": r[0], **r[1]} for r in ranked_routes[-3:]] if len(ranked_routes) > 3 else []
    }

def build_metrics_from_transfers(transfers: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Enhanced metrics builder with time-series analysis, anomaly detection, and route analytics.

    transfers: list of optimizer output dicts. Expected keys:
      - tx_id, amount, currency, selected_route (dict), route_cost_bps, settlement_time_sec, status, fee
    """
    if not transfers:
        return {}

    total_volume = sum(t.get("amount", 0.0) for t in transfers)
    total_fees = sum(t.get("fee", 0.0) for t in transfers)
    total_tx = len(transfers)
    success_count = sum(1 for t in transfers if t.get("status") == "SUCCESS")
    failed_count = total_tx - success_count
    avg_cost_bps = (sum(t.get("route_cost_bps", 0.0) for t in transfers) / total_tx) if total_tx else 0.0
    avg_settlement_sec = (sum(t.get("settlement_time_sec", 0.0) for t in transfers) / total_tx) if total_tx else 0.0

    # Time-series data
    cost_series = [t.get("route_cost_bps", 0.0) for t in transfers]
    time_series = [t.get("settlement_time_sec", 0.0) for t in transfers]
    amount_series = [t.get("amount", 0.0) for t in transfers]

    # Detect cost anomalies
    cost_anomaly_indices = detect_anomalies_statistical(cost_series)
    time_anomaly_indices = detect_anomalies_statistical(time_series)

    cost_anomalies = [
        {
            "transfer_index": idx,
            "transfer_id": transfers[idx].get("transfer_id", f"tx_{idx}"),
            "cost_bps": cost_series[idx],
            "amount": amount_series[idx],
            "deviation_type": "high_cost"
        }
        for idx in cost_anomaly_indices
    ]

    time_anomalies = [
        {
            "transfer_index": idx,
            "transfer_id": transfers[idx].get("transfer_id", f"tx_{idx}"),
            "time_sec": time_series[idx],
            "amount": amount_series[idx],
            "deviation_type": "high_latency"
        }
        for idx in time_anomaly_indices
    ]

    # Calculate trends
    cost_trend = calculate_trend(cost_series)
    time_trend = calculate_trend(time_series)
    volume_trend = calculate_trend(amount_series)

    # Route performance analysis
    route_analytics = analyze_route_performance(transfers)

    # compute change vs previous period if you have previous stats; example placeholders
    volume_change = 0.0
    cost_change = 0.0
    success_change = 0.0

    top_routes = {}
    for t in transfers:
        r = (t.get("selected_route") or {}).get("id") or t.get("selected_route_id") or "unknown"
        top_routes.setdefault(r, {"count": 0, "volume": 0.0, "avg_cost": []})
        top_routes[r]["count"] += 1
        top_routes[r]["volume"] += t.get("amount", 0.0)
        top_routes[r]["avg_cost"].append(t.get("route_cost_bps", 0.0))

    top_routes_list = [
        {
            "route": k,
            "count": v["count"],
            "volume": v["volume"],
            "avg_cost_bps": np.mean(v["avg_cost"]) if v["avg_cost"] else 0.0
        }
        for k, v in top_routes.items()
    ]
    top_routes_list = sorted(top_routes_list, key=lambda x: x["volume"], reverse=True)[:10]

    # Calculate percentiles for cost distribution
    cost_percentiles = {
        "p50": float(np.percentile(cost_series, 50)) if cost_series else 0.0,
        "p75": float(np.percentile(cost_series, 75)) if cost_series else 0.0,
        "p90": float(np.percentile(cost_series, 90)) if cost_series else 0.0,
        "p95": float(np.percentile(cost_series, 95)) if cost_series else 0.0
    }

    metrics = {
        "total_transactions": total_tx,
        "total_volume": float(total_volume),
        "total_fees": float(total_fees),
        "avg_cost_bps": float(avg_cost_bps),
        "cost_percentiles": cost_percentiles,
        "success_rate": float(success_count / total_tx * 100) if total_tx else 0.0,
        "failed_count": int(failed_count),
        "avg_settlement_time": float(avg_settlement_sec / 60.0),  # minutes
        "volume_change": float(volume_change),
        "cost_change": float(cost_change),
        "success_change": float(success_change),
        "top_routes": top_routes_list,
        "top_business_types": {},  # fill if you have business_context
        "timestamp": datetime.now(timezone.utc).isoformat(),

        # Enhanced analytics
        "trends": {
            "cost": cost_trend,
            "settlement_time": time_trend,
            "volume": volume_trend
        },
        "anomalies": {
            "cost_anomalies": cost_anomalies[:10],  # Limit to top 10
            "time_anomalies": time_anomalies[:10],
            "total_cost_anomalies": len(cost_anomalies),
            "total_time_anomalies": len(time_anomalies)
        },
        "route_analytics": route_analytics,
        "statistics": {
            "cost_std_dev": float(np.std(cost_series)) if len(cost_series) > 1 else 0.0,
            "cost_variance": float(np.var(cost_series)) if len(cost_series) > 1 else 0.0,
            "time_std_dev": float(np.std(time_series)) if len(time_series) > 1 else 0.0,
            "volume_std_dev": float(np.std(amount_series)) if len(amount_series) > 1 else 0.0
        }
    }
    return metrics

def build_input_obj(transfers: List[Dict[str, Any]], recent_batches: List[Dict[str, Any]] = None) -> Dict[str, Any]:
    recent_batches = recent_batches or []
    metrics = build_metrics_from_transfers(transfers)
    input_obj = {
        "metrics": metrics,
        "recent_batches": recent_batches,
        # optionally attach sample of recent anomalous transfers for deeper analysis
        "recent_transfers": transfers[-50:],  # last 50 transfers
    }
    return input_obj


def load_normalized_transactions():
    # Build the absolute path dynamically
    base_dir = os.path.dirname(os.path.dirname(__file__))  # one level up (from ai/ to project root)
    csv_path = os.path.join(base_dir, "config", "normalized_transactions.csv")

    # Load the CSV
    df = pd.read_csv(csv_path)

    return df

def predict_cost_trend(cost_series: List[float], forecast_periods: int = 5) -> Dict[str, Any]:
    """
    Simple cost forecasting using linear regression on recent trend.

    Args:
        cost_series: Historical cost values
        forecast_periods: Number of periods to forecast

    Returns:
        Dict with forecast values and confidence
    """
    if not cost_series or len(cost_series) < 3:
        return {"forecast": [], "trend": "insufficient_data", "confidence": "low"}

    # Use numpy for simple linear regression
    x = np.arange(len(cost_series))
    y = np.array(cost_series)

    # Calculate linear fit
    coeffs = np.polyfit(x, y, 1)
    slope, intercept = coeffs

    # Generate forecasts
    future_x = np.arange(len(cost_series), len(cost_series) + forecast_periods)
    forecasts = slope * future_x + intercept

    # Calculate R-squared for confidence
    y_pred = slope * x + intercept
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

    # Determine confidence level
    if r_squared > 0.7:
        confidence = "high"
    elif r_squared > 0.4:
        confidence = "medium"
    else:
        confidence = "low"

    # Determine trend direction
    if abs(slope) < 0.1:
        trend = "stable"
    elif slope > 0:
        trend = "increasing"
    else:
        trend = "decreasing"

    return {
        "forecast": forecasts.tolist(),
        "trend": trend,
        "confidence": confidence,
        "r_squared": float(r_squared),
        "slope": float(slope),
        "expected_change_pct": float((forecasts[-1] - y[-1]) / y[-1] * 100) if y[-1] != 0 else 0.0
    }

def generate_route_recommendations(route_analytics: Dict[str, Any], current_routes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Generate AI-powered route recommendations based on performance analytics.

    Args:
        route_analytics: Route performance metrics
        current_routes: Currently used routes

    Returns:
        List of actionable recommendations
    """
    recommendations = []

    top_performers = route_analytics.get("top_performers", [])
    underperformers = route_analytics.get("underperformers", [])
    route_metrics = route_analytics.get("route_metrics", {})

    # Recommend switching from underperforming routes
    for underperformer in underperformers:
        route_id = underperformer.get("route")
        avg_cost = underperformer.get("avg_cost_bps", 0)
        success_rate = underperformer.get("success_rate", 0)

        if success_rate < 90:
            recommendations.append({
                "priority": "high",
                "action": "replace_route",
                "route": route_id,
                "reason": f"Low success rate ({success_rate:.1f}%)",
                "suggested_alternatives": [tp.get("route") for tp in top_performers[:3]],
                "potential_improvement": "reliability"
            })
        elif avg_cost > 50:
            recommendations.append({
                "priority": "medium",
                "action": "optimize_cost",
                "route": route_id,
                "reason": f"High average cost ({avg_cost:.2f} bps)",
                "suggested_alternatives": [tp.get("route") for tp in top_performers if tp.get("avg_cost_bps", 0) < avg_cost][:2],
                "potential_improvement": "cost_reduction"
            })

    # Recommend increasing usage of top performers
    for top_performer in top_performers[:2]:
        route_id = top_performer.get("route")
        performance_score = top_performer.get("overall_performance_score", 0)

        if performance_score > 80:
            recommendations.append({
                "priority": "medium",
                "action": "increase_allocation",
                "route": route_id,
                "reason": f"High performance score ({performance_score:.1f}/100)",
                "metrics": {
                    "avg_cost_bps": top_performer.get("avg_cost_bps"),
                    "success_rate": top_performer.get("success_rate"),
                    "avg_time_sec": top_performer.get("avg_time_sec")
                },
                "potential_improvement": "overall_efficiency"
            })

    # Identify routes with increasing cost trends
    for route_id, metrics in route_metrics.items():
        cost_trend = metrics.get("cost_trend", {})
        if cost_trend.get("direction") == "increasing" and cost_trend.get("strength", 0) > 5:
            recommendations.append({
                "priority": "medium",
                "action": "monitor_cost_trend",
                "route": route_id,
                "reason": f"Cost trending upward ({cost_trend.get('recent_change_pct', 0):.1f}% increase)",
                "suggested_action": "Review route pricing or consider alternatives",
                "potential_improvement": "cost_stability"
            })

    return recommendations

def get_transaction_insights(model: str = "gpt-4o-mini", include_predictions: bool = True) -> Dict[str, Any]:
    """
    Enhanced function to load transactions, analyze patterns, and generate comprehensive AI insights.

    Args:
        model: LLM model to use for insights generation
        include_predictions: Whether to include cost forecasting (default: True)

    Returns:
        Dict containing:
        - summary: AI-generated summary
        - anomalies: Detected anomalies
        - recommendations: Actionable recommendations
        - metrics: Detailed metrics
        - predictions: Cost forecasts (if include_predictions=True)
        - route_recommendations: Route optimization suggestions
    """
    df = load_normalized_transactions()
    print(f"Loaded {len(df)} normalized transactions")

    # Convert DataFrame to list of dictionaries
    transfers = df.to_dict(orient="records")

    # Build comprehensive metrics
    input_obj = build_input_obj(transfers)
    metrics = input_obj.get("metrics", {})

    # Generate AI insights
    insights = generate_insights(input_obj, model=model)

    # Add predictive analytics
    if include_predictions:
        cost_series = [t.get("route_cost_bps", 0.0) for t in transfers if t.get("route_cost_bps", 0.0) > 0]
        if cost_series:
            cost_forecast = predict_cost_trend(cost_series, forecast_periods=5)
            insights["predictions"] = {
                "cost_forecast": cost_forecast,
                "forecast_horizon": "next_5_transactions"
            }

    # Generate route recommendations
    route_analytics = metrics.get("route_analytics", {})
    current_routes = metrics.get("top_routes", [])

    if route_analytics:
        route_recommendations = generate_route_recommendations(route_analytics, current_routes)
        insights["route_recommendations"] = route_recommendations

    # Add enhanced metrics to insights
    insights["enhanced_metrics"] = {
        "trends": metrics.get("trends", {}),
        "anomaly_summary": {
            "cost_anomalies_count": metrics.get("anomalies", {}).get("total_cost_anomalies", 0),
            "time_anomalies_count": metrics.get("anomalies", {}).get("total_time_anomalies", 0)
        },
        "route_performance": {
            "top_performers": route_analytics.get("top_performers", [])[:3],
            "underperformers": route_analytics.get("underperformers", [])
        },
        "statistics": metrics.get("statistics", {}),
        "cost_percentiles": metrics.get("cost_percentiles", {})
    }

    # Add analysis timestamp
    insights["analysis_timestamp"] = datetime.now(timezone.utc).isoformat()
    insights["transactions_analyzed"] = len(transfers)

    return insights



if __name__ == "__main__":
    insights = get_transaction_insights()
    print("SUMMARY:\n", insights.get("summary"))
    print("ANOMALIES:\n", insights.get("anomalies"))
    print("RECOMMENDATIONS:\n", insights.get("recommendations"))