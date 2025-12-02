# AI Module Documentation

## Overview

The AI module provides advanced artificial intelligence capabilities for the Stablecoin Optimizer, including:

- **Transaction Insights**: AI-powered analysis of transaction patterns and performance
- **Anomaly Detection**: Statistical detection of cost and latency anomalies
- **Predictive Analytics**: Cost forecasting using time-series analysis
- **Route Recommendations**: Intelligent route optimization suggestions
- **Compliance Risk Scoring**: AI-enhanced compliance risk assessment
- **Caching & Optimization**: Smart caching with Redis support for API efficiency

## Module Structure

```
ai/
├── __init__.py              # Module exports
├── ai_insights.py           # Core AI insights engine with OpenAI integration
├── ai_integration.py        # Transaction analytics and insights generation
├── ai_utils.py              # Utilities (caching, prompts, optimization)
├── compliance_agent.py      # Compliance and risk assessment
└── README.md               # This file
```

## Key Features

### 1. Enhanced Transaction Insights (`get_transaction_insights`)

**Location**: `ai/ai_integration.py`

The enhanced `get_transaction_insights()` function now provides:

#### Statistical Analysis
- **Anomaly Detection**: Uses Modified Z-score (MAD method) to detect cost and latency outliers
- **Trend Analysis**: Moving average-based trend detection for costs, settlement times, and volumes
- **Route Performance**: Comprehensive route analytics with performance scoring

#### Predictive Analytics
- **Cost Forecasting**: Linear regression-based cost predictions with confidence intervals
- **Trend Projection**: Future trend estimation based on historical patterns

#### Route Intelligence
- **Performance Scoring**: Multi-factor scoring (cost, speed, reliability)
- **Recommendations**: Actionable suggestions for route optimization
- **Risk Assessment**: Identifies underperforming routes

#### Usage Example

```python
from ai import get_transaction_insights

# Get comprehensive insights
insights = get_transaction_insights(
    model="gpt-4o-mini",  # or "gpt-4"
    include_predictions=True
)

print(f"Summary: {insights['summary']}")
print(f"Anomalies: {len(insights['anomalies'])} detected")
print(f"Route Recommendations: {len(insights['route_recommendations'])}")
print(f"Cost Forecast: {insights['predictions']['cost_forecast']}")
```

#### Output Structure

```json
{
  "summary": "AI-generated executive summary",
  "anomalies": [
    {
      "severity": "HIGH",
      "type": "cost",
      "description": "...",
      "affected_transactions": 5,
      "recommended_action": "..."
    }
  ],
  "recommendations": [
    {
      "priority": "HIGH",
      "category": "cost_optimization",
      "action": "...",
      "expected_impact": "...",
      "implementation": "..."
    }
  ],
  "predictions": {
    "cost_forecast": {
      "forecast": [25.3, 25.8, 26.1, 26.3, 26.5],
      "trend": "increasing",
      "confidence": "high",
      "expected_change_pct": 4.2
    }
  },
  "route_recommendations": [
    {
      "priority": "high",
      "action": "replace_route",
      "route": "route_xyz",
      "reason": "Low success rate (85.3%)",
      "suggested_alternatives": ["route_abc", "route_def"]
    }
  ],
  "enhanced_metrics": {
    "trends": {
      "cost": {
        "direction": "increasing",
        "strength": 3.2,
        "recent_change_pct": 5.1
      },
      "settlement_time": {...},
      "volume": {...}
    },
    "anomaly_summary": {
      "cost_anomalies_count": 8,
      "time_anomalies_count": 3
    },
    "route_performance": {
      "top_performers": [...],
      "underperformers": [...]
    },
    "statistics": {
      "cost_std_dev": 12.5,
      "cost_variance": 156.25
    },
    "cost_percentiles": {
      "p50": 24.8,
      "p75": 28.3,
      "p90": 35.6,
      "p95": 42.1
    }
  }
}
```

### 2. Statistical Anomaly Detection

**Functions**:
- `detect_anomalies_statistical(values, threshold=2.5)`
- `calculate_trend(values, window_size=5)`
- `analyze_route_performance(transfers)`

#### Anomaly Detection Algorithm

Uses **Modified Z-score** (Median Absolute Deviation method):

```
modified_z = 0.6745 * (x - median) / MAD
```

Where MAD = median(|x - median(x)|)

**Advantages over standard Z-score**:
- Robust to outliers
- Works well with non-normal distributions
- More reliable for small sample sizes

#### Trend Detection

Uses **Simple Moving Average (SMA)** with configurable window:
- Direction: increasing/decreasing/flat
- Strength: magnitude of change
- Recent change percentage

### 3. Route Performance Analytics

**Function**: `analyze_route_performance(transfers)`

Analyzes each route on multiple dimensions:

#### Metrics Calculated
- Average cost (BPS)
- Cost volatility (standard deviation)
- Average settlement time
- Success rate
- Total volume handled
- Transaction count
- Cost trends

#### Performance Score
```
Overall Score = (Cost Score × 0.4) + (Speed Score × 0.3) + (Reliability Score × 0.3)
```

Where:
- Cost Score = 100 - min(avg_cost_bps, 100)
- Speed Score = max(0, 100 - avg_time_sec/60)
- Reliability Score = success_rate

### 4. Predictive Cost Forecasting

**Function**: `predict_cost_trend(cost_series, forecast_periods=5)`

#### Features
- Linear regression on historical costs
- Confidence scoring (R-squared)
- Trend direction classification
- Expected change percentage

#### Output Example
```json
{
  "forecast": [25.3, 25.8, 26.1, 26.3, 26.5],
  "trend": "increasing",
  "confidence": "high",
  "r_squared": 0.82,
  "slope": 0.48,
  "expected_change_pct": 4.2
}
```

### 5. Route Recommendations Engine

**Function**: `generate_route_recommendations(route_analytics, current_routes)`

#### Recommendation Types

1. **Replace Route** (High Priority)
   - Triggers: Success rate < 90%
   - Provides alternative routes

2. **Optimize Cost** (Medium Priority)
   - Triggers: Average cost > 50 BPS
   - Suggests lower-cost alternatives

3. **Increase Allocation** (Medium Priority)
   - Triggers: Performance score > 80
   - Recommends scaling up high performers

4. **Monitor Cost Trend** (Medium Priority)
   - Triggers: Cost increasing > 5% strength
   - Flags routes with rising costs

### 6. Enhanced AI Prompts

**Location**: `ai/ai_insights.py` - `generate_insights()`

#### Improvements
- **Contextual Information**: Includes key metrics summary upfront
- **Structured Output**: Enforces JSON schema with required fields
- **Domain Expertise**: Treasury and stablecoin routing context
- **Actionability**: Emphasizes quantified, specific recommendations
- **Error Handling**: Better fallback mechanisms

#### Prompt Template
```
You are an expert AI assistant for a stablecoin payment routing system.

## Context
Enterprise stablecoin routing system that optimizes payment paths...

## Input Data Summary
- Total Transactions: {total_transactions}
- Total Volume: ${total_volume}
- Average Cost: {avg_cost_bps} BPS
- Cost Trend: {cost_trend_direction} ({cost_trend_change}%)
...

## Your Task
Provide actionable treasury intelligence in JSON format...
```

### 7. Compliance Risk Scoring

**Location**: `ai/compliance_agent.py`

#### New Method: `calculate_risk_score()`

Calculates numerical risk score (0-100) based on:

**Compliance Factors** (up to 30 points per high-risk check):
- Failed KYC: +30
- Failed sanctions screening: +30
- Failed geo-blocking: +30
- Medium-risk flags: +15 each

**Transaction Factors**:
- Amount > $100k: +10
- Amount > $50k: +5

**Behavioral Factors** (if history available):
- High velocity (>10 txs/day): +8
- Amount 3x above average: +12

**Risk Levels**:
- 0-29: LOW
- 30-49: MEDIUM
- 50-69: HIGH
- 70-100: CRITICAL

#### Enhanced `_get_risk_analysis()`

**Improvements**:
- Uses modern OpenAI client API
- Updated to `gpt-4o-mini` model
- Enhanced prompting with risk metrics
- Better fallback with numerical scores
- Structured compliance guidance

### 8. Caching & Optimization

**Location**: `ai/ai_utils.py`

#### AICache Class

**Features**:
- Redis support with in-memory fallback
- TTL-based expiration
- SHA-256 cache key generation
- Decorator pattern for easy integration

**Usage**:
```python
from ai import get_cache

cache = get_cache()

# Manual caching
cache.set("key", {"data": "value"}, ttl=300)
result = cache.get("key")

# Decorator pattern
@cache.cache_decorator(prefix="insights", ttl=600)
def expensive_ai_call(data):
    return generate_insights(data)
```

#### APICallOptimizer

**Features**:
- Rate limit tracking (60 calls/minute default)
- Automatic throttling
- Call statistics

**Usage**:
```python
from ai import get_api_optimizer

optimizer = get_api_optimizer()

if not optimizer.should_throttle():
    result = expensive_api_call()
    optimizer.record_call()

stats = optimizer.get_call_stats()
print(f"API utilization: {stats['utilization_pct']:.1f}%")
```

#### Batch Processing

```python
from ai import batch_ai_calls

results = batch_ai_calls(
    items=large_dataset,
    process_func=lambda x: analyze_item(x),
    batch_size=10
)
```

## Configuration

### Environment Variables

```bash
# Required for AI features
OPENAI_API_KEY=sk-...

# Optional
ANTHROPIC_API_KEY=sk-ant-...  # For Claude support (future)
GOOGLE_API_KEY=...            # For Gemini support (future)

# Redis (optional, falls back to in-memory)
REDIS_HOST=localhost
REDIS_PORT=6379
```

### Model Selection

The system supports multiple OpenAI models:

- `gpt-4o-mini` (default) - Fast and cost-effective
- `gpt-4o` - More advanced reasoning
- `gpt-4-turbo` - Latest GPT-4 with vision
- `gpt-3.5-turbo` - Legacy support

## Performance Considerations

### Caching Strategy

1. **generate_insights()**: 2-minute TTL (default)
2. **Route analytics**: Cache per dataset hash
3. **Compliance checks**: No caching (real-time)

### API Cost Optimization

**Tokens per Call (estimated)**:
- Transaction insights: ~800-1200 tokens
- Route recommendations: ~400-600 tokens
- Compliance analysis: ~200-300 tokens

**Cost Reduction Tips**:
1. Use `gpt-4o-mini` (10x cheaper than GPT-4)
2. Enable caching for repeated queries
3. Batch similar requests
4. Use statistical methods before AI for filtering

### Latency

**Typical Response Times**:
- Statistical analysis: <100ms
- Cached AI insights: <50ms
- OpenAI API call: 1-3 seconds
- Full insights with predictions: 2-5 seconds

## Testing

### Unit Tests

```bash
pytest tests/test_ai_insights.py -v
pytest tests/test_ai_integration.py -v
```

### Integration Test

```python
from ai import get_transaction_insights

# Test with real data
insights = get_transaction_insights(model="gpt-4o-mini")

assert "summary" in insights
assert "anomalies" in insights
assert "route_recommendations" in insights
assert insights["transactions_analyzed"] > 0
```

## Breaking Changes

### ⚠️ Potential Breaking Changes (Require Manual Review)

1. **compliance_agent.py API Update**
   - Old: `openai.ChatCompletion.acreate()`
   - New: `client.chat.completions.create()`
   - **Impact**: Requires OpenAI SDK >= 1.0.0
   - **Migration**: Update OpenAI package

2. **get_transaction_insights() Signature**
   - Added optional parameter: `include_predictions=True`
   - **Impact**: Backward compatible (uses default=True)
   - **Migration**: No action required

## Future Enhancements

1. **Multi-Model Support**
   - Add Anthropic Claude integration
   - Add Google Gemini support
   - Model routing based on task type

2. **Advanced Analytics**
   - LSTM for time-series forecasting
   - Clustering for transaction patterns
   - Graph neural networks for route optimization

3. **Real-time Learning**
   - Feedback loop from route performance
   - Adaptive thresholds for anomaly detection
   - Personalized recommendations

4. **Explainable AI**
   - SHAP values for model decisions
   - Feature importance analysis
   - Transparency reports

## Support

For issues or questions:
1. Check the main project README
2. Review API documentation
3. Open an issue on GitHub

## License

Same as parent project.
