//! # brier
//!
//! Brier scores, calibration curves, and forecast evaluation for probabilistic predictions.
//!
//! Built for anyone doing probabilistic forecasting — prediction markets, weather,
//! ML model evaluation, or Tetlock-style superforecasting.
//!
//! ## Quick Start
//!
//! ```rust
//! use brier::{BrierScore, CalibrationCurve, Forecast};
//!
//! let forecasts = vec![
//!     Forecast::new(0.9, true),   // Predicted 90%, happened
//!     Forecast::new(0.2, false),  // Predicted 20%, didn't happen
//!     Forecast::new(0.7, true),   // Predicted 70%, happened
//!     Forecast::new(0.3, true),   // Predicted 30%, happened (surprised us)
//! ];
//!
//! // Brier score (0 = perfect, 1 = worst)
//! let score = BrierScore::compute(&forecasts);
//! println!("Brier score: {:.4}", score.mean);
//!
//! // Calibration curve (10 buckets)
//! let curve = CalibrationCurve::compute(&forecasts, 10);
//! for bucket in &curve.buckets {
//!     println!("{}: predicted {:.1}%, actual {:.1}% (n={})",
//!         bucket.label, bucket.mean_predicted * 100.0,
//!         bucket.actual_rate * 100.0, bucket.count);
//! }
//!
//! // Overconfidence score (positive = overconfident)
//! println!("Overconfidence: {:.4}", curve.overconfidence());
//! ```
//!
//! ## Brier Score Decomposition
//!
//! The Brier score can be decomposed into reliability, resolution, and uncertainty:
//!
//! ```rust
//! use brier::{BrierScore, Forecast};
//!
//! let forecasts = vec![
//!     Forecast::new(0.8, true),
//!     Forecast::new(0.8, true),
//!     Forecast::new(0.8, false),
//!     Forecast::new(0.2, false),
//!     Forecast::new(0.2, false),
//! ];
//!
//! let score = BrierScore::compute(&forecasts);
//! let decomp = score.decompose(&forecasts, 10);
//! println!("Reliability: {:.4}", decomp.reliability);
//! println!("Resolution: {:.4}", decomp.resolution);
//! println!("Uncertainty: {:.4}", decomp.uncertainty);
//! ```

mod calibration;
mod forecast;
mod score;
mod tracker;

pub use calibration::{CalibrationBucket, CalibrationCurve};
pub use forecast::Forecast;
pub use score::{BrierDecomposition, BrierScore};
pub use tracker::ForecastTracker;
