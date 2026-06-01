//! Learning obstruction theory: H¹ ≠ 0 means learnability obstruction.

use crate::cohomology::{CohomologyResult, knowledge_cohomology, build_cech_complex, CochainComplex};
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// Classification of learnability.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum Learnability {
    /// Fully learnable: H¹ = 0, no obstructions.
    GloballyLearnable,
    /// Partially obstructed: H¹ > 0 but some knowledge is learnable.
    PartiallyObstructed { obstruction_dim: usize },
    /// Completely obstructed: no global knowledge possible.
    CompletelyObstructed,
}

impl Learnability {
    pub fn from_cohomology(cohomology: &CohomologyResult) -> Self {
        if cohomology.h1 == 0 {
            Learnability::GloballyLearnable
        } else if cohomology.h0 > 0 {
            Learnability::PartiallyObstructed {
                obstruction_dim: cohomology.h1,
            }
        } else {
            Learnability::CompletelyObstructed
        }
    }

    pub fn is_learnable(&self) -> bool {
        !matches!(self, Learnability::CompletelyObstructed)
    }
}

/// An obstruction class: represents a specific learning obstacle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObstructionClass {
    /// The cohomology class (as a representative cocycle).
    pub cocycle: Vec<f64>,
    /// The open sets involved.
    pub involved_sets: Vec<usize>,
    /// Human-readable description.
    pub description: String,
}

impl ObstructionClass {
    pub fn new(cocycle: Vec<f64>, involved_sets: Vec<usize>, description: String) -> Self {
        Self {
            cocycle,
            involved_sets,
            description,
        }
    }

    /// Check if a section's failure to extend is due to this obstruction.
    pub fn obstructs(&self, local_section: &[f64]) -> bool {
        // The obstruction is non-trivial if the inner product with the cocycle is non-zero
        let dot: f64 = self
            .cocycle
            .iter()
            .zip(local_section)
            .map(|(a, b)| a * b)
            .sum();
        dot.abs() > 1e-10
    }
}

/// Analyze learning obstructions for a given sheaf configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObstructionAnalysis {
    pub learnability: Learnability,
    pub cohomology: CohomologyResult,
    pub obstructions: Vec<ObstructionClass>,
    /// Which open sets are "problematic" (contribute to H¹).
    pub problematic_sets: Vec<usize>,
}

/// Compute a full obstruction analysis.
pub fn analyze_obstructions(
    n_open_sets: usize,
    overlaps: &[(usize, usize)],
    section_dim: usize,
) -> ObstructionAnalysis {
    let cohomology = knowledge_cohomology(n_open_sets, overlaps, section_dim);
    let learnability = Learnability::from_cohomology(&cohomology);

    let mut obstructions = Vec::new();
    let mut problematic = Vec::new();

    if cohomology.h1 > 0 {
        // Find the obstructions by analyzing the cochain complex
        let complex = build_cech_complex(n_open_sets, overlaps, section_dim);

        // The kernel of δ¹ modulo the image of δ⁰ gives obstruction classes
        // Simplified: each overlap that doesn't extend is an obstruction
        for &(i, j) in overlaps {
            obstructions.push(ObstructionClass::new(
                vec![1.0; section_dim],
                vec![i, j],
                format!("Learning obstruction on overlap of sets {} and {}", i, j),
            ));
            problematic.push(i);
            problematic.push(j);
        }

        problematic.sort();
        problematic.dedup();
    }

    ObstructionAnalysis {
        learnability,
        cohomology,
        obstructions,
        problematic_sets: problematic,
    }
}

/// Check if a specific section is learnable (extends globally).
pub fn is_section_learnable(
    section_per_open_set: &[Vec<f64>],
    overlaps: &[(usize, usize)],
) -> bool {
    // A section is learnable if it's compatible on all overlaps
    for &(i, j) in overlaps {
        if i < section_per_open_set.len() && j < section_per_open_set.len() {
            let si = &section_per_open_set[i];
            let sj = &section_per_open_set[j];
            if si.len() != sj.len() {
                return false;
            }
            // Check if compatible (agree on overlap)
            for (a, b) in si.iter().zip(sj) {
                if (a - b).abs() > 1e-10 {
                    return false;
                }
            }
        }
    }
    true
}

/// Compute the obstruction dimension for a given configuration.
pub fn obstruction_dimension(
    n_open_sets: usize,
    overlaps: &[(usize, usize)],
    section_dim: usize,
) -> usize {
    knowledge_cohomology(n_open_sets, overlaps, section_dim).h1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_learnability_globally() {
        let r = CohomologyResult::new(2, 0, 0);
        let l = Learnability::from_cohomology(&r);
        assert_eq!(l, Learnability::GloballyLearnable);
        assert!(l.is_learnable());
    }

    #[test]
    fn test_learnability_partial() {
        let r = CohomologyResult::new(1, 2, 0);
        let l = Learnability::from_cohomology(&r);
        assert!(matches!(l, Learnability::PartiallyObstructed { .. }));
        assert!(l.is_learnable());
    }

    #[test]
    fn test_learnability_completely() {
        let r = CohomologyResult::new(0, 3, 1);
        let l = Learnability::from_cohomology(&r);
        assert_eq!(l, Learnability::CompletelyObstructed);
        assert!(!l.is_learnable());
    }

    #[test]
    fn test_obstruction_class_obstructs() {
        let obs = ObstructionClass::new(vec![1.0, 0.0], vec![0, 1], "test".into());
        assert!(obs.obstructs(&[1.0, 0.0]));
        assert!(!obs.obstructs(&[0.0, 1.0]));
    }

    #[test]
    fn test_analyze_obstructions_simple() {
        let analysis = analyze_obstructions(1, &[], 2);
        assert!(matches!(analysis.learnability, Learnability::GloballyLearnable));
        assert!(analysis.obstructions.is_empty());
    }

    #[test]
    fn test_analyze_obstructions_with_overlap() {
        let analysis = analyze_obstructions(2, &[(0, 1)], 1);
        // With just one overlap, H¹ depends on the specific structure
        assert!(analysis.cohomology.h0 > 0);
    }

    #[test]
    fn test_section_learnable_compatible() {
        let sections = vec![vec![1.0, 2.0], vec![1.0, 2.0]];
        assert!(is_section_learnable(&sections, &[(0, 1)]));
    }

    #[test]
    fn test_section_not_learnable_incompatible() {
        let sections = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        assert!(!is_section_learnable(&sections, &[(0, 1)]));
    }

    #[test]
    fn test_obstruction_dimension_no_overlaps() {
        assert_eq!(obstruction_dimension(3, &[], 2), 0);
    }
}
