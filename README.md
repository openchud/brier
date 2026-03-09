# brier

Brier scores, calibration curves, and forecast evaluation for probabilistic predictions.

**Zero dependencies.** Pure Rust math.

## What's In The Box

- **`BrierScore`** — Mean Brier score with decomposition (reliability, resolution, uncertainty)
- **`CalibrationCurve`** — Bucket predictions by confidence, compare predicted vs actual rates
- **`ForecastTracker`** — Mutable tracker for live systems that accumulates forecasts over time
- **`Forecast`** — A single prediction + outcome pair

## Quick Start

```rust
use brier::{BrierScore, CalibrationCurve, Forecast, ForecastTracker};

// One-shot evaluation
let forecasts = vec![
    Forecast::new(0.9, true),
    Forecast::new(0.2, false),
    Forecast::new(0.7, true),
];

let score = BrierScore::compute(&forecasts);
println!("Brier: {:.4}", score.mean);  // 0.0 = perfect, 0.25 = coin flip

// Calibration
let curve = CalibrationCurve::compute(&forecasts, 10);
println!("Overconfidence: {:.4}", curve.overconfidence());
println!("MAE: {:.4}", curve.mean_absolute_error());

// Skill score vs baseline
let skill = score.skill_score(0.25);  // vs always-predict-50%
println!("Skill: {:.4}", skill);  // positive = better than baseline

// Live tracking
let mut tracker = ForecastTracker::new();
tracker.record(0.8, true);
tracker.record(0.3, false);
// ... over time ...
let adj = tracker.confidence_adjustment(10, 0.5, 1.5);
// Use adj to scale future predictions
```

## Brier Score Decomposition

```rust
let decomp = score.decompose(&forecasts, 10);
println!("Reliability: {:.4}", decomp.reliability);  // lower = better calibrated
println!("Resolution: {:.4}", decomp.resolution);    // higher = better discrimination
println!("Uncertainty: {:.4}", decomp.uncertainty);   // fixed for a dataset
// Brier ≈ Reliability - Resolution + Uncertainty
```

## Use Cases

- **Prediction markets**: Track your edge over market prices
- **Weather forecasting**: Evaluate probability of precipitation forecasts
- **ML models**: Assess calibration of classifier probabilities
- **Superforecasting**: Tetlock-style forecast evaluation and improvement

## License

MIT
