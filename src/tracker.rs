use crate::calibration::CalibrationCurve;
use crate::forecast::Forecast;
use crate::score::BrierScore;

/// A mutable tracker that accumulates forecasts and computes running statistics.
///
/// Useful for live systems that record predictions over time and periodically
/// evaluate calibration.
#[derive(Debug, Clone, Default)]
pub struct ForecastTracker {
    forecasts: Vec<Forecast>,
}

impl ForecastTracker {
    /// Create a new empty tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a forecast (prediction + outcome).
    pub fn record(&mut self, predicted: f64, outcome: bool) {
        self.forecasts.push(Forecast::new(predicted, outcome));
    }

    /// Number of recorded forecasts.
    pub fn len(&self) -> usize {
        self.forecasts.len()
    }

    /// Whether no forecasts have been recorded.
    pub fn is_empty(&self) -> bool {
        self.forecasts.is_empty()
    }

    /// Compute the current Brier score.
    pub fn brier_score(&self) -> BrierScore {
        BrierScore::compute(&self.forecasts)
    }

    /// Compute the current calibration curve.
    pub fn calibration_curve(&self, bins: usize) -> CalibrationCurve {
        CalibrationCurve::compute(&self.forecasts, bins)
    }

    /// Get all recorded forecasts.
    pub fn forecasts(&self) -> &[Forecast] {
        &self.forecasts
    }

    /// Compute a confidence adjustment multiplier based on calibration.
    ///
    /// Returns a value between `min` and `max`:
    /// - < 1.0: overconfident, should shrink predictions toward 0.5
    /// - > 1.0: underconfident, should push predictions away from 0.5
    /// - 1.0: well calibrated
    ///
    /// Requires at least `min_samples` forecasts to produce an adjustment.
    pub fn confidence_adjustment(
        &self,
        min_samples: usize,
        min: f64,
        max: f64,
    ) -> f64 {
        if self.forecasts.len() < min_samples {
            return 1.0;
        }

        let curve = self.calibration_curve(10);
        let overconfidence = curve.overconfidence();

        if overconfidence > 0.05 {
            // Overconfident: scale down
            (1.0 - overconfidence * 2.0).clamp(min, max)
        } else if overconfidence < -0.05 {
            // Underconfident: scale up
            (1.0 - overconfidence * 2.0).clamp(min, max)
        } else {
            1.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracker_basics() {
        let mut t = ForecastTracker::new();
        assert!(t.is_empty());

        t.record(0.8, true);
        t.record(0.2, false);
        t.record(0.7, true);

        assert_eq!(t.len(), 3);
        assert!(!t.is_empty());

        let score = t.brier_score();
        assert_eq!(score.count, 3);
        assert!(score.mean < 0.25); // Should be decent
    }

    #[test]
    fn confidence_adjustment_insufficient_data() {
        let mut t = ForecastTracker::new();
        t.record(0.9, true);
        // Not enough data
        assert!((t.confidence_adjustment(10, 0.5, 1.5) - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn confidence_adjustment_overconfident() {
        let mut t = ForecastTracker::new();
        // Always predict 0.9 but only right half the time
        for i in 0..20 {
            t.record(0.9, i % 2 == 0);
        }
        let adj = t.confidence_adjustment(10, 0.5, 1.5);
        assert!(adj < 1.0, "Should scale down: {adj}");
    }

    #[test]
    fn confidence_adjustment_well_calibrated() {
        let mut t = ForecastTracker::new();
        // Predict 0.5, right half the time
        for i in 0..20 {
            t.record(0.5, i % 2 == 0);
        }
        let adj = t.confidence_adjustment(10, 0.5, 1.5);
        assert!(
            (adj - 1.0).abs() < f64::EPSILON,
            "Should be neutral: {adj}"
        );
    }
}
