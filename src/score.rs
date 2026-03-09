use crate::calibration::CalibrationCurve;
use crate::forecast::Forecast;

/// Aggregate Brier score over a set of forecasts.
#[derive(Debug, Clone, Copy)]
pub struct BrierScore {
    /// Mean Brier score across all forecasts. Lower is better.
    pub mean: f64,
    /// Number of forecasts.
    pub count: usize,
    /// Sum of all individual Brier scores.
    pub total: f64,
}

impl BrierScore {
    /// Compute the Brier score for a set of forecasts.
    ///
    /// Returns a score with `mean = 0.0` and `count = 0` if the input is empty.
    pub fn compute(forecasts: &[Forecast]) -> Self {
        if forecasts.is_empty() {
            return Self {
                mean: 0.0,
                count: 0,
                total: 0.0,
            };
        }

        let total: f64 = forecasts.iter().map(|f| f.brier_score()).sum();
        let mean = total / forecasts.len() as f64;

        Self {
            mean,
            count: forecasts.len(),
            total,
        }
    }

    /// Decompose the Brier score into reliability, resolution, and uncertainty.
    ///
    /// Brier = Reliability - Resolution + Uncertainty
    ///
    /// - **Reliability** (lower is better): measures how close predicted probabilities
    ///   are to observed frequencies within each calibration bucket.
    /// - **Resolution** (higher is better): measures how much the forecast probabilities
    ///   differ from the overall base rate.
    /// - **Uncertainty**: the variance of the outcomes (base_rate * (1 - base_rate)).
    ///   This is fixed for a given dataset.
    pub fn decompose(&self, forecasts: &[Forecast], bins: usize) -> BrierDecomposition {
        if forecasts.is_empty() {
            return BrierDecomposition {
                reliability: 0.0,
                resolution: 0.0,
                uncertainty: 0.0,
            };
        }

        let n = forecasts.len() as f64;
        let base_rate = forecasts.iter().map(|f| f.outcome_f64()).sum::<f64>() / n;
        let uncertainty = base_rate * (1.0 - base_rate);

        let curve = CalibrationCurve::compute(forecasts, bins);

        let mut reliability = 0.0;
        let mut resolution = 0.0;

        for bucket in &curve.buckets {
            let weight = bucket.count as f64 / n;
            let diff_rel = bucket.mean_predicted - bucket.actual_rate;
            reliability += weight * diff_rel * diff_rel;

            let diff_res = bucket.actual_rate - base_rate;
            resolution += weight * diff_res * diff_res;
        }

        BrierDecomposition {
            reliability,
            resolution,
            uncertainty,
        }
    }

    /// Compare against a baseline (e.g., market prices).
    /// Returns the skill score: 1 - (brier / baseline_brier).
    /// Positive = better than baseline.
    pub fn skill_score(&self, baseline_brier: f64) -> f64 {
        if baseline_brier == 0.0 {
            return 0.0;
        }
        1.0 - (self.mean / baseline_brier)
    }
}

/// Decomposition of the Brier score.
#[derive(Debug, Clone, Copy)]
pub struct BrierDecomposition {
    /// Reliability (lower is better): calibration error.
    pub reliability: f64,
    /// Resolution (higher is better): discrimination ability.
    pub resolution: f64,
    /// Uncertainty: inherent unpredictability of the outcomes.
    pub uncertainty: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_forecaster() {
        let forecasts = vec![
            Forecast::new(1.0, true),
            Forecast::new(0.0, false),
            Forecast::new(1.0, true),
            Forecast::new(0.0, false),
        ];
        let score = BrierScore::compute(&forecasts);
        assert!((score.mean - 0.0).abs() < f64::EPSILON);
        assert_eq!(score.count, 4);
    }

    #[test]
    fn terrible_forecaster() {
        let forecasts = vec![
            Forecast::new(1.0, false),
            Forecast::new(0.0, true),
        ];
        let score = BrierScore::compute(&forecasts);
        assert!((score.mean - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn coin_flip_forecaster() {
        let forecasts = vec![
            Forecast::new(0.5, true),
            Forecast::new(0.5, false),
            Forecast::new(0.5, true),
            Forecast::new(0.5, false),
        ];
        let score = BrierScore::compute(&forecasts);
        assert!((score.mean - 0.25).abs() < f64::EPSILON);
    }

    #[test]
    fn empty_forecasts() {
        let score = BrierScore::compute(&[]);
        assert_eq!(score.count, 0);
        assert!((score.mean - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn skill_score_better_than_baseline() {
        let forecasts = vec![
            Forecast::new(0.9, true),
            Forecast::new(0.1, false),
        ];
        let score = BrierScore::compute(&forecasts);
        // Baseline: always predict 0.5 -> brier = 0.25
        let skill = score.skill_score(0.25);
        assert!(skill > 0.0, "Should be better than coin flip");
    }

    #[test]
    fn decomposition_sums_correctly() {
        let forecasts = vec![
            Forecast::new(0.8, true),
            Forecast::new(0.8, true),
            Forecast::new(0.8, false),
            Forecast::new(0.2, false),
            Forecast::new(0.2, false),
            Forecast::new(0.2, true),
        ];
        let score = BrierScore::compute(&forecasts);
        let decomp = score.decompose(&forecasts, 10);

        // Brier ≈ Reliability - Resolution + Uncertainty
        let reconstructed = decomp.reliability - decomp.resolution + decomp.uncertainty;
        assert!(
            (score.mean - reconstructed).abs() < 0.01,
            "Decomposition should roughly reconstruct: {} vs {}",
            score.mean,
            reconstructed
        );
    }
}
