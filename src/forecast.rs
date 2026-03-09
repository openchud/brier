/// A single probabilistic forecast with its outcome.
#[derive(Debug, Clone, Copy)]
pub struct Forecast {
    /// Predicted probability (0.0 to 1.0).
    pub predicted: f64,
    /// Whether the event actually occurred.
    pub outcome: bool,
}

impl Forecast {
    /// Create a new forecast.
    ///
    /// # Panics
    /// Panics if `predicted` is not in [0.0, 1.0].
    pub fn new(predicted: f64, outcome: bool) -> Self {
        assert!(
            (0.0..=1.0).contains(&predicted),
            "predicted probability must be in [0.0, 1.0], got {predicted}"
        );
        Self { predicted, outcome }
    }

    /// The outcome as a float (1.0 if true, 0.0 if false).
    pub fn outcome_f64(&self) -> f64 {
        if self.outcome { 1.0 } else { 0.0 }
    }

    /// The Brier score for this individual forecast.
    /// Lower is better (0.0 = perfect, 1.0 = worst possible).
    pub fn brier_score(&self) -> f64 {
        let diff = self.predicted - self.outcome_f64();
        diff * diff
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_yes() {
        let f = Forecast::new(1.0, true);
        assert!((f.brier_score() - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn perfect_no() {
        let f = Forecast::new(0.0, false);
        assert!((f.brier_score() - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn worst_possible() {
        let f = Forecast::new(1.0, false);
        assert!((f.brier_score() - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn coin_flip() {
        let f = Forecast::new(0.5, true);
        assert!((f.brier_score() - 0.25).abs() < f64::EPSILON);
    }

    #[test]
    #[should_panic(expected = "predicted probability must be in [0.0, 1.0]")]
    fn rejects_invalid_probability() {
        Forecast::new(1.5, true);
    }

    #[test]
    #[should_panic(expected = "predicted probability must be in [0.0, 1.0]")]
    fn rejects_negative_probability() {
        Forecast::new(-0.1, false);
    }
}
