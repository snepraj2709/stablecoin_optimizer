"""
AI Features Demonstration Script

This script demonstrates all the enhanced AI capabilities in the stablecoin optimizer.

Usage:
    python examples/ai_features_demo.py
"""

import sys
import os
import json
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import AI modules
from ai import (
    get_transaction_insights,
    detect_anomalies_statistical,
    calculate_trend,
    analyze_route_performance,
    predict_cost_trend,
    get_cache,
    get_api_optimizer,
    PromptTemplates,
    AIInsightsEngine
)


def print_section(title: str):
    """Print formatted section header."""
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}\n")


def demo_anomaly_detection():
    """Demonstrate statistical anomaly detection."""
    print_section("1. Statistical Anomaly Detection")

    # Sample data with outliers
    cost_data = [25.3, 26.1, 24.8, 25.9, 26.5, 45.2, 25.1, 24.9, 26.8, 52.3]

    print("Sample cost data (BPS):")
    print(cost_data)

    anomaly_indices = detect_anomalies_statistical(cost_data, threshold=2.5)

    print(f"\n✓ Detected {len(anomaly_indices)} anomalies at indices: {anomaly_indices}")

    for idx in anomaly_indices:
        print(f"  - Transaction {idx}: {cost_data[idx]:.2f} BPS (outlier)")


def demo_trend_analysis():
    """Demonstrate trend calculation."""
    print_section("2. Trend Analysis")

    # Sample time-series data
    cost_series = [20.1, 21.3, 22.5, 23.1, 24.8, 25.2, 26.1, 27.3, 28.5, 29.2]

    print("Cost time-series (BPS):")
    print(cost_series)

    trend = calculate_trend(cost_series, window_size=5)

    print(f"\n✓ Trend Analysis Results:")
    print(f"  Direction: {trend['direction']}")
    print(f"  Strength: {trend['strength']:.2f}%")
    print(f"  Recent Change: {trend['recent_change_pct']:+.2f}%")

    if trend['direction'] == 'increasing':
        print("\n⚠️  Alert: Costs are trending upward")
    elif trend['direction'] == 'decreasing':
        print("\n✓ Good: Costs are trending downward")


def demo_cost_forecasting():
    """Demonstrate predictive cost forecasting."""
    print_section("3. Predictive Cost Forecasting")

    # Sample historical cost data
    historical_costs = [22.1, 23.5, 24.2, 25.8, 26.3, 27.1, 28.5, 29.2, 30.1, 31.3]

    print("Historical costs (last 10 transactions, BPS):")
    print(historical_costs)

    forecast = predict_cost_trend(historical_costs, forecast_periods=5)

    print(f"\n✓ Cost Forecast (next 5 transactions):")
    print(f"  Predicted costs: {[f'{c:.2f}' for c in forecast['forecast']]}")
    print(f"  Trend: {forecast['trend']}")
    print(f"  Confidence: {forecast['confidence']} (R² = {forecast['r_squared']:.3f})")
    print(f"  Expected change: {forecast['expected_change_pct']:+.2f}%")

    if forecast['expected_change_pct'] > 5:
        print("\n⚠️  Warning: Costs expected to increase significantly")


def demo_route_performance():
    """Demonstrate route performance analysis."""
    print_section("4. Route Performance Analysis")

    # Sample transfer data
    sample_transfers = [
        {"selected_route": {"id": "route_a"}, "route_cost_bps": 25.3, "settlement_time_sec": 180, "status": "SUCCESS", "amount": 10000},
        {"selected_route": {"id": "route_a"}, "route_cost_bps": 26.1, "settlement_time_sec": 195, "status": "SUCCESS", "amount": 15000},
        {"selected_route": {"id": "route_b"}, "route_cost_bps": 35.2, "settlement_time_sec": 120, "status": "SUCCESS", "amount": 8000},
        {"selected_route": {"id": "route_b"}, "route_cost_bps": 38.5, "settlement_time_sec": 115, "status": "FAILED", "amount": 12000},
        {"selected_route": {"id": "route_c"}, "route_cost_bps": 18.3, "settlement_time_sec": 240, "status": "SUCCESS", "amount": 20000},
        {"selected_route": {"id": "route_c"}, "route_cost_bps": 19.1, "settlement_time_sec": 230, "status": "SUCCESS", "amount": 25000},
    ]

    analytics = analyze_route_performance(sample_transfers)

    print("Route Performance Rankings:\n")

    for i, performer in enumerate(analytics['top_performers'], 1):
        print(f"{i}. {performer['route']}")
        print(f"   Performance Score: {performer['overall_performance_score']:.1f}/100")
        print(f"   Avg Cost: {performer['avg_cost_bps']:.2f} BPS")
        print(f"   Avg Time: {performer['avg_time_sec']:.1f}s")
        print(f"   Success Rate: {performer['success_rate']:.1f}%")
        print(f"   Volume: ${performer['total_volume']:,.0f}")
        print()


def demo_caching():
    """Demonstrate caching functionality."""
    print_section("5. AI Cache & Optimization")

    cache = get_cache()

    # Cache example
    test_data = {
        "transactions": 100,
        "total_volume": 1500000,
        "avg_cost": 25.3,
        "timestamp": datetime.now().isoformat()
    }

    cache_key = "demo:metrics"
    cache.set(cache_key, test_data, ttl=60)

    print("✓ Data cached with 60-second TTL")

    # Retrieve from cache
    cached_data = cache.get(cache_key)
    print(f"✓ Retrieved from cache: {cached_data is not None}")

    # API optimizer
    optimizer = get_api_optimizer()
    stats = optimizer.get_call_stats()

    print(f"\nAPI Call Statistics:")
    print(f"  Calls in last minute: {stats['calls_last_minute']}")
    print(f"  Rate limit: {stats['rate_limit']}")
    print(f"  Utilization: {stats['utilization_pct']:.1f}%")


def demo_prompt_templates():
    """Demonstrate prompt templates."""
    print_section("6. AI Prompt Templates")

    metrics = {
        "total_transactions": 100,
        "total_volume": 1500000,
        "avg_cost_bps": 25.5,
        "success_rate": 98.5,
        "trends": {
            "cost": {"direction": "increasing", "recent_change_pct": 3.2}
        }
    }

    prompt = PromptTemplates.treasury_insights_prompt(metrics)

    print("Generated Treasury Insights Prompt:")
    print("-" * 80)
    print(prompt[:500] + "...")  # First 500 chars
    print("-" * 80)


def demo_ai_insights_engine():
    """Demonstrate AIInsightsEngine usage."""
    print_section("7. AI Insights Engine")

    engine = AIInsightsEngine(model="gpt-4o-mini")

    if engine.use_openai:
        print("✓ OpenAI integration enabled")
        print(f"  Model: {engine.model}")
    else:
        print("⚠️  OpenAI not configured - using heuristics fallback")

    # Example data for insights
    sample_data = {
        "total_transactions": 150,
        "total_volume": 2500000,
        "avg_cost_bps": 28.5,
        "success_rate": 96.5,
        "failed_count": 5,
        "avg_settlement_time": 3.2,
        "compliance_rate": 98.0
    }

    print("\nGenerating daily summary...")
    summary = engine.generate_daily_summary(sample_data)

    print(f"\n📊 Daily Summary:")
    print(summary)


def demo_full_insights():
    """Demonstrate full transaction insights (requires data file)."""
    print_section("8. Full Transaction Insights")

    print("This demo requires normalized_transactions.csv in config/")

    # Check if file exists
    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "normalized_transactions.csv")

    if not os.path.exists(csv_path):
        print(f"⚠️  File not found: {csv_path}")
        print("   Run main.py first to generate sample data")
        return

    try:
        print("Loading transaction data and generating insights...")
        print("(This may take a few seconds with AI analysis)\n")

        insights = get_transaction_insights(
            model="gpt-4o-mini",
            include_predictions=True
        )

        print("✓ Analysis Complete\n")

        print(f"📈 Transactions Analyzed: {insights.get('transactions_analyzed', 0)}")

        print(f"\n📝 Summary:")
        print(insights.get('summary', 'N/A'))

        if 'predictions' in insights:
            forecast = insights['predictions'].get('cost_forecast', {})
            print(f"\n🔮 Cost Forecast:")
            print(f"   Trend: {forecast.get('trend', 'N/A')}")
            print(f"   Confidence: {forecast.get('confidence', 'N/A')}")
            print(f"   Expected change: {forecast.get('expected_change_pct', 0):+.1f}%")

        if 'route_recommendations' in insights:
            recs = insights['route_recommendations']
            print(f"\n💡 Route Recommendations: {len(recs)}")
            for rec in recs[:3]:  # Show first 3
                print(f"   - [{rec.get('priority', 'N/A')}] {rec.get('action', 'N/A')}: {rec.get('route', 'N/A')}")

        if 'enhanced_metrics' in insights:
            trends = insights['enhanced_metrics'].get('trends', {})
            cost_trend = trends.get('cost', {})
            print(f"\n📊 Trends:")
            print(f"   Cost: {cost_trend.get('direction', 'N/A')} ({cost_trend.get('recent_change_pct', 0):+.1f}%)")

            anomaly_summary = insights['enhanced_metrics'].get('anomaly_summary', {})
            print(f"\n⚠️  Anomalies:")
            print(f"   Cost anomalies: {anomaly_summary.get('cost_anomalies_count', 0)}")
            print(f"   Time anomalies: {anomaly_summary.get('time_anomalies_count', 0)}")

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("   Make sure the data file exists and OpenAI API key is configured")


def main():
    """Run all demonstrations."""
    print("\n" + "="*80)
    print("  🚀 AI Features Demonstration - Stablecoin Optimizer")
    print("="*80)

    try:
        # Run individual demos
        demo_anomaly_detection()
        demo_trend_analysis()
        demo_cost_forecasting()
        demo_route_performance()
        demo_caching()
        demo_prompt_templates()
        demo_ai_insights_engine()
        demo_full_insights()

        print_section("✅ Demo Complete")
        print("All AI features demonstrated successfully!")
        print("\nFor more information, see: ai/README.md")

    except KeyboardInterrupt:
        print("\n\n⚠️  Demo interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error during demo: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
