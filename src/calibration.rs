use crate::forecast::Forecast;

/// A single bucket in a calibration curve.
#[derive(Debug, Clone)]
pub struct CalibrationBucket {
    /// Human-readable label (e.g., "0.0-0.1").
    pub label: String,
    /// Lower bound of the bucket (inclusive).
    pub low: f64,
    /// Upper bound of the bucket (exclusive, except last bucket).
    pub high: f64,
    /// Number of forecasts in this bucket.
    pub count: usize,
    /// Mean predicted probability in this bucket.
    pub mean_predicted: f64,
    /// Actual outcome rate in this bucket.
    pub actual_rate: f64,
    /// Gap: mean_predicted - actual_rate. Positive = overconfident.
    pub gap: f64,
}

/// A calibration curve: how well do predicted probabilities match actual outcomes?
#[derive(Debug, Clone)]
pub struct CalibrationCurve {
    /// Non-empty buckets sorted by predicted probability.
    pub buckets: Vec<CalibrationBucket>,
    /// Total number of forecasts.
    pub total: usize,
}

impl CalibrationCurve {
    /// Compute a calibration curve from forecasts.
    ///
    /// `bins` controls how many equal-width buckets to divide [0, 1] into.
    pub fn compute(forecasts: &[Forecast], bins: usize) -> Self {
        assert!(bins > 0, "bins must be > 0");

        let bin_width = 1.0 / bins as f64;
        let mut buckets = Vec::new();

        for i in 0..bins {
            let low = i as f64 * bin_width;
            let high = if i == bins - 1 {
                1.0 + f64::EPSILON // Include 1.0 in last bucket
            } else {
                (i + 1) as f64 * bin_width
            };

            let in_bucket: Vec<&Forecast> = forecasts
                .iter()
                .filter(|f| f.predicted >= low && f.predicted < high)
                .collect();

            if in_bucket.is_empty() {
                continue;
            }

            let count = in_bucket.len();
            let mean_predicted =
                in_bucket.iter().map(|f| f.predicted).sum::<f64>() / count as f64;
            let actual_rate =
                in_bucket.iter().map(|f| f.outcome_f64()).sum::<f64>() / count as f64;
            let gap = mean_predicted - actual_rate;

            let label = format!(
                "{:.1}-{:.1}",
                low,
                if i == bins - 1 { 1.0 } else { high }
            );

            buckets.push(CalibrationBucket {
                label,
                low,
                high,
                count,
                mean_predicted,
                actual_rate,
                gap,
            });
        }

        Self {
            buckets,
            total: forecasts.len(),
        }
    }

    /// Weighted overconfidence score.
    /// Positive = overconfident (predicted higher than reality).
    /// Negative = underconfident.
    pub fn overconfidence(&self) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        let weighted_gap: f64 = self
            .buckets
            .iter()
            .map(|b| b.count as f64 * b.gap)
            .sum();
        weighted_gap / self.total as f64
    }

    /// Mean absolute calibration error across all buckets.
    pub fn mean_absolute_error(&self) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        let weighted_abs: f64 = self
            .buckets
            .iter()
            .map(|b| b.count as f64 * b.gap.abs())
            .sum();
        weighted_abs / self.total as f64
    }

    /// Maximum calibration error across any single bucket.
    pub fn max_error(&self) -> f64 {
        self.buckets
            .iter()
            .map(|b| b.gap.abs())
            .fold(0.0, f64::max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfectly_calibrated() {
        // 10 forecasts at 0.5, half true half false
        let forecasts: Vec<Forecast> = (0..10)
            .map(|i| Forecast::new(0.5, i % 2 == 0))
            .collect();
        let curve = CalibrationCurve::compute(&forecasts, 10);
        // Should have exactly one bucket around 0.5
        assert_eq!(curve.buckets.len(), 1);
        let b = &curve.buckets[0];
        assert!((b.mean_predicted - 0.5).abs() < f64::EPSILON);
        assert!((b.actual_rate - 0.5).abs() < f64::EPSILON);
        assert!((b.gap).abs() < f64::EPSILON);
    }

    #[test]
    fn overconfident_forecaster() {
        // Always predicts 0.9, only right half the time
        let forecasts: Vec<Forecast> = (0..10)
            .map(|i| Forecast::new(0.9, i % 2 == 0))
            .collect();
        let curve = CalibrationCurve::compute(&forecasts, 10);
        assert!(
            curve.overconfidence() > 0.0,
            "Should be overconfident"
        );
    }

    #[test]
    fn underconfident_forecaster() {
        // Always predicts 0.3, but right 80% of the time
        let forecasts: Vec<Forecast> = (0..10)
            .map(|i| Forecast::new(0.3, i < 8))
            .collect();
        let curve = CalibrationCurve::compute(&forecasts, 10);
        assert!(
            curve.overconfidence() < 0.0,
            "Should be underconfident"
        );
    }

    #[test]
    fn empty_forecasts() {
        let curve = CalibrationCurve::compute(&[], 10);
        assert_eq!(curve.buckets.len(), 0);
        assert!((curve.overconfidence() - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn mean_absolute_error_zero_when_perfect() {
        let forecasts = vec![
            Forecast::new(0.5, true),
            Forecast::new(0.5, false),
        ];
        let curve = CalibrationCurve::compute(&forecasts, 10);
        assert!((curve.mean_absolute_error() - 0.0).abs() < f64::EPSILON);
    }
}
