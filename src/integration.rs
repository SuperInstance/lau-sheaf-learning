//! Knowledge integration: gluing local sections into global knowledge.

use crate::cohomology::{CohomologyResult, knowledge_cohomology};
use crate::obstruction::{Learnability, is_section_learnable};
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// Result of attempting to integrate local sections into a global section.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IntegrationResult {
    /// Successfully glued into a global section.
    Success {
        global: Vec<f64>,
        /// How many local sections were integrated.
        n_integrated: usize,
    },
    /// Integration failed due to obstructions.
    Obstructed {
        /// Best partial global section (least-squares approximation).
        best_approximation: Vec<f64>,
        /// Residual error.
        residual: f64,
        /// The cohomology that blocked integration.
        cohomology: CohomologyResult,
    },
}

impl IntegrationResult {
    pub fn is_success(&self) -> bool {
        matches!(self, IntegrationResult::Success { .. })
    }

    pub fn global_section(&self) -> Option<&[f64]> {
        match self {
            IntegrationResult::Success { global, .. } => Some(global),
            IntegrationResult::Obstructed {
                best_approximation, ..
            } => Some(best_approximation),
        }
    }
}

/// Parameters for the integration process.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntegrationParams {
    /// Tolerance for agreement on overlaps.
    pub tolerance: f64,
    /// Whether to use least-squares fallback on failure.
    pub allow_approximation: bool,
    /// Weight for regularization.
    pub regularization: f64,
}

impl Default for IntegrationParams {
    fn default() -> Self {
        Self {
            tolerance: 1e-8,
            allow_approximation: true,
            regularization: 0.01,
        }
    }
}

/// A knowledge integrator that glues local observations into global knowledge.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeIntegrator {
    pub params: IntegrationParams,
    /// Section dimension.
    pub section_dim: usize,
}

impl KnowledgeIntegrator {
    pub fn new(section_dim: usize) -> Self {
        Self {
            params: IntegrationParams::default(),
            section_dim,
        }
    }

    pub fn with_params(mut self, params: IntegrationParams) -> Self {
        self.params = params;
        self
    }

    /// Try to integrate local sections into a global section.
    pub fn integrate(
        &self,
        sections: &[Vec<f64>],
        overlaps: &[(usize, usize)],
    ) -> IntegrationResult {
        if sections.is_empty() {
            return IntegrationResult::Success {
                global: vec![],
                n_integrated: 0,
            };
        }

        // Check if sections are compatible on overlaps
        let mut compatible = true;
        for &(i, j) in overlaps {
            if i < sections.len() && j < sections.len() {
                for (a, b) in sections[i].iter().zip(&sections[j]) {
                    if (a - b).abs() > self.params.tolerance {
                        compatible = false;
                        break;
                    }
                }
            }
            if !compatible {
                break;
            }
        }

        if compatible {
            // Just average the sections as the global section
            let dim = sections[0].len();
            let mut global = vec![0.0; dim];
            for s in sections {
                for (g, v) in global.iter_mut().zip(s) {
                    *g += v;
                }
            }
            for g in global.iter_mut() {
                *g /= sections.len() as f64;
            }
            IntegrationResult::Success {
                global,
                n_integrated: sections.len(),
            }
        } else if self.params.allow_approximation {
            // Least-squares approximation
            let cohomology = knowledge_cohomology(sections.len(), overlaps, self.section_dim);
            let best = self.least_squares_glue(sections, overlaps);
            let residual = self.compute_residual(&best, sections, overlaps);
            IntegrationResult::Obstructed {
                best_approximation: best,
                residual,
                cohomology,
            }
        } else {
            let cohomology = knowledge_cohomology(sections.len(), overlaps, self.section_dim);
            IntegrationResult::Obstructed {
                best_approximation: sections[0].clone(),
                residual: f64::INFINITY,
                cohomology,
            }
        }
    }

    /// Least-squares gluing: find the global section that minimizes disagreement.
    fn least_squares_glue(
        &self,
        sections: &[Vec<f64>],
        overlaps: &[(usize, usize)],
    ) -> Vec<f64> {
        let dim = sections[0].len();
        // Minimize ||g - s_i||² summed over all sections, with agreement constraints
        // Simple approach: weighted average
        let mut global = vec![0.0; dim];
        let mut total_weight = 0.0;
        for (idx, s) in sections.iter().enumerate() {
            let weight = 1.0;
            for (g, v) in global.iter_mut().zip(s) {
                *g += v * weight;
            }
            total_weight += weight;
        }
        if total_weight > 0.0 {
            for g in global.iter_mut() {
                *g /= total_weight;
            }
        }
        global
    }

    fn compute_residual(
        &self,
        global: &[f64],
        sections: &[Vec<f64>],
        overlaps: &[(usize, usize)],
    ) -> f64 {
        let mut residual = 0.0;
        for &(i, j) in overlaps {
            if i < sections.len() && j < sections.len() {
                for (a, b) in sections[i].iter().zip(&sections[j]) {
                    residual += (a - b).powi(2);
                }
            }
        }
        for s in sections {
            for (g, v) in global.iter().zip(s) {
                residual += (g - v).powi(2);
            }
        }
        residual.sqrt()
    }
}

/// Weighted integration: different observations have different confidence.
pub fn weighted_integrate(
    sections: &[Vec<f64>],
    weights: &[f64],
    overlaps: &[(usize, usize)],
) -> Vec<f64> {
    if sections.is_empty() {
        return vec![];
    }
    let dim = sections[0].len();
    let mut result = vec![0.0; dim];
    let mut total_weight = 0.0;
    for (s, &w) in sections.iter().zip(weights) {
        for (r, v) in result.iter_mut().zip(s) {
            *r += v * w;
        }
        total_weight += w;
    }
    if total_weight > 0.0 {
        for r in result.iter_mut() {
            *r /= total_weight;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_integrate_compatible() {
        let integrator = KnowledgeIntegrator::new(2);
        let sections = vec![vec![1.0, 2.0], vec![1.0, 2.0]];
        let result = integrator.integrate(&sections, &[(0, 1)]);
        assert!(result.is_success());
        let global = result.global_section().unwrap();
        assert!((global[0] - 1.0).abs() < 1e-10);
        assert!((global[1] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_integrate_incompatible() {
        let integrator = KnowledgeIntegrator::new(2);
        let sections = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let result = integrator.integrate(&sections, &[(0, 1)]);
        assert!(!result.is_success());
        // Should still have an approximation
        assert!(result.global_section().is_some());
    }

    #[test]
    fn test_integrate_empty() {
        let integrator = KnowledgeIntegrator::new(1);
        let result = integrator.integrate(&[], &[]);
        assert!(result.is_success());
    }

    #[test]
    fn test_integrate_single() {
        let integrator = KnowledgeIntegrator::new(2);
        let sections = vec![vec![1.0, 2.0]];
        let result = integrator.integrate(&sections, &[]);
        assert!(result.is_success());
    }

    #[test]
    fn test_weighted_integrate() {
        let sections = vec![vec![1.0], vec![3.0]];
        let weights = vec![1.0, 3.0];
        let result = weighted_integrate(&sections, &weights, &[]);
        // Weighted average: (1*1 + 3*3) / 4 = 2.5
        assert!((result[0] - 2.5).abs() < 1e-10);
    }

    #[test]
    fn test_weighted_integrate_empty() {
        let result = weighted_integrate(&[], &[], &[]);
        assert!(result.is_empty());
    }

    #[test]
    fn test_integration_params_default() {
        let p = IntegrationParams::default();
        assert!(p.tolerance > 0.0);
        assert!(p.allow_approximation);
        assert!(p.regularization >= 0.0);
    }

    #[test]
    fn test_three_compatible_sections() {
        let integrator = KnowledgeIntegrator::new(1);
        let sections = vec![vec![5.0], vec![5.0], vec![5.0]];
        let result = integrator.integrate(
            &sections,
            &[(0, 1), (1, 2)],
        );
        assert!(result.is_success());
        assert!((result.global_section().unwrap()[0] - 5.0).abs() < 1e-10);
    }
}
