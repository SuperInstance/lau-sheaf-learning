//! Multi-modal sheaf learning: different sensors = different sheaves,
//! joint learning = tensor product of sheaves.

use crate::cohomology::knowledge_cohomology;
use crate::laplacian::SheafLaplacian;
use crate::integration::{KnowledgeIntegrator, IntegrationResult};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// A single modality (sensor type) with its own sheaf.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Modality {
    pub name: String,
    pub section_dim: usize,
    pub n_open_sets: usize,
    pub overlaps: Vec<(usize, usize)>,
}

impl Modality {
    pub fn new(name: &str, section_dim: usize, n_open_sets: usize, overlaps: Vec<(usize, usize)>) -> Self {
        Self {
            name: name.to_string(),
            section_dim,
            n_open_sets,
            overlaps,
        }
    }

    pub fn cohomology(&self) -> crate::cohomology::CohomologyResult {
        knowledge_cohomology(self.n_open_sets, &self.overlaps, self.section_dim)
    }
}

/// The tensor product of two sheaves (joint modality).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorProductSheaf {
    /// The two modalities being combined.
    pub modality_a: Modality,
    pub modality_b: Modality,
    /// Resulting section dimension.
    pub joint_dim: usize,
    /// Resulting open sets (product cover).
    pub n_open_sets: usize,
    /// Resulting overlaps.
    pub overlaps: Vec<(usize, usize)>,
}

impl TensorProductSheaf {
    /// Compute the tensor product of two modalities.
    /// Section dim = a.dim × b.dim, open sets = product of covers.
    pub fn tensor(a: &Modality, b: &Modality) -> Self {
        let joint_dim = a.section_dim * b.section_dim;
        // Product of covers: each pair (U_i, V_j) is an open set
        let n = a.n_open_sets * b.n_open_sets;

        // Overlaps in the product: (U_i × V_j) ∩ (U_k × V_l) ≠ ∅
        // iff U_i ∩ U_k ≠ ∅ AND V_j ∩ V_l ≠ ∅
        let mut overlaps = Vec::new();
        let a_pairs: Vec<(usize, usize)> = if a.n_open_sets <= 1 {
            vec![]
        } else {
            a.overlaps.clone()
        };
        let b_pairs: Vec<(usize, usize)> = if b.n_open_sets <= 1 {
            vec![]
        } else {
            b.overlaps.clone()
        };

        let a_adj = build_adjacency(a.n_open_sets, &a_pairs);
        let b_adj = build_adjacency(b.n_open_sets, &b_pairs);

        for i1 in 0..a.n_open_sets {
            for j1 in 0..b.n_open_sets {
                let idx1 = i1 * b.n_open_sets + j1;
                for i2 in 0..a.n_open_sets {
                    for j2 in 0..b.n_open_sets {
                        if i1 * b.n_open_sets + j1 >= i2 * b.n_open_sets + j2 {
                            continue;
                        }
                        let a_overlap = i1 == i2 || a_adj.contains(&((i1.min(i2), i1.max(i2))));
                        let b_overlap = j1 == j2 || b_adj.contains(&((j1.min(j2), j1.max(j2))));
                        if a_overlap && b_overlap {
                            let idx2 = i2 * b.n_open_sets + j2;
                            overlaps.push((idx1.min(idx2), idx1.max(idx2)));
                        }
                    }
                }
            }
        }

        TensorProductSheaf {
            modality_a: a.clone(),
            modality_b: b.clone(),
            joint_dim,
            n_open_sets: n,
            overlaps,
        }
    }

    /// Compute cohomology of the tensor product sheaf.
    pub fn cohomology(&self) -> crate::cohomology::CohomologyResult {
        knowledge_cohomology(self.n_open_sets, &self.overlaps, self.joint_dim)
    }
}

fn build_adjacency(n: usize, overlaps: &[(usize, usize)]) -> std::collections::HashSet<(usize, usize)> {
    overlaps
        .iter()
        .map(|&(a, b)| (a.min(b), a.max(b)))
        .collect()
}

/// Multi-modal learner combining several modalities.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiModalLearner {
    pub modalities: Vec<Modality>,
    /// Weights for combining modalities.
    pub weights: Vec<f64>,
}

impl MultiModalLearner {
    pub fn new(modalities: Vec<Modality>) -> Self {
        let weights = vec![1.0; modalities.len()];
        Self { modalities, weights }
    }

    pub fn with_weights(mut self, weights: Vec<f64>) -> Self {
        self.weights = weights;
        self
    }

    /// Compute joint cohomology via tensor product of all modalities.
    pub fn joint_cohomology(&self) -> crate::cohomology::CohomologyResult {
        if self.modalities.is_empty() {
            return crate::cohomology::CohomologyResult::new(0, 0, 0);
        }
        if self.modalities.len() == 1 {
            return self.modalities[0].cohomology();
        }

        // Iteratively tensor
        let mut current = self.modalities[0].clone();
        for m in &self.modalities[1..] {
            let tp = TensorProductSheaf::tensor(&Modality::new(
                &current.name,
                current.section_dim,
                current.n_open_sets,
                current.overlaps.clone(),
            ), m);
            current = Modality::new(
                "joint",
                tp.joint_dim,
                tp.n_open_sets,
                tp.overlaps.clone(),
            );
        }
        current.cohomology()
    }

    /// Integrate observations from multiple modalities.
    pub fn integrate_multimodal(
        &self,
        observations: &[Vec<Vec<f64>>], // observations[modality][open_set] = section
    ) -> Vec<IntegrationResult> {
        let mut results = Vec::new();
        for (i, modality) in self.modalities.iter().enumerate() {
            if i < observations.len() {
                let integrator = KnowledgeIntegrator::new(modality.section_dim);
                let result = integrator.integrate(&observations[i], &modality.overlaps);
                results.push(result);
            }
        }
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_modality_cohomology() {
        let m = Modality::new("vision", 2, 1, &[]);
        let c = m.cohomology();
        assert_eq!(c.h0, 2);
        assert_eq!(c.h1, 0);
    }

    #[test]
    fn test_tensor_product_dimensions() {
        let a = Modality::new("vision", 3, 2, &[(0, 1)]);
        let b = Modality::new("audio", 2, 2, &[(0, 1)]);
        let tp = TensorProductSheaf::tensor(&a, &b);
        assert_eq!(tp.joint_dim, 6); // 3 × 2
        assert_eq!(tp.n_open_sets, 4); // 2 × 2
    }

    #[test]
    fn test_tensor_product_single_sets() {
        let a = Modality::new("a", 2, 1, &[]);
        let b = Modality::new("b", 3, 1, &[]);
        let tp = TensorProductSheaf::tensor(&a, &b);
        assert_eq!(tp.joint_dim, 6);
        assert_eq!(tp.n_open_sets, 1);
    }

    #[test]
    fn test_multimodal_learner_empty() {
        let learner = MultiModalLearner::new(vec![]);
        let c = learner.joint_cohomology();
        assert_eq!(c.h0, 0);
    }

    #[test]
    fn test_multimodal_learner_single() {
        let m = Modality::new("test", 2, 1, &[]);
        let learner = MultiModalLearner::new(vec![m]);
        let c = learner.joint_cohomology();
        assert_eq!(c.h0, 2);
    }

    #[test]
    fn test_multimodal_integration() {
        let m = Modality::new("test", 2, 2, &[]);
        let learner = MultiModalLearner::new(vec![m]);
        let observations = vec![vec![vec![1.0, 2.0], vec![1.0, 2.0]]];
        let results = learner.integrate_multimodal(&observations);
        assert_eq!(results.len(), 1);
        assert!(results[0].is_success());
    }

    #[test]
    fn test_tensor_product_overlaps() {
        let a = Modality::new("a", 1, 2, &[(0, 1)]);
        let b = Modality::new("b", 1, 2, &[(0, 1)]);
        let tp = TensorProductSheaf::tensor(&a, &b);
        assert_eq!(tp.n_open_sets, 4);
        // Should have overlaps where both a and b overlap
        assert!(!tp.overlaps.is_empty());
    }
}
