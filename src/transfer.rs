//! Transfer learning via sheaf morphisms: map knowledge from one domain to another.

use crate::cohomology::knowledge_cohomology;
use crate::integration::KnowledgeIntegrator;
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// A sheaf morphism: a map between sheaves that respects the restriction structure.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SheafMorphism {
    /// Name of source domain.
    pub source_name: String,
    /// Name of target domain.
    pub target_name: String,
    /// Linear map on sections: target_dim × source_dim matrix.
    pub section_map: DMatrix<f64>,
    /// Map on open sets: source_open_set_id → target_open_set_id.
    pub open_set_map: Vec<(usize, usize)>,
    /// Source section dimension.
    pub source_dim: usize,
    /// Target section dimension.
    pub target_dim: usize,
}

impl SheafMorphism {
    pub fn new(
        source_name: &str,
        target_name: &str,
        section_map: DMatrix<f64>,
        open_set_map: Vec<(usize, usize)>,
        source_dim: usize,
        target_dim: usize,
    ) -> Self {
        Self {
            source_name: source_name.to_string(),
            target_name: target_name.to_string(),
            section_map,
            open_set_map,
            source_dim,
            target_dim,
        }
    }

    /// Create an identity morphism.
    pub fn identity(name: &str, dim: usize, n_open_sets: usize) -> Self {
        let mut open_set_map = Vec::new();
        for i in 0..n_open_sets {
            open_set_map.push((i, i));
        }
        Self {
            source_name: name.to_string(),
            target_name: name.to_string(),
            section_map: DMatrix::identity(dim, dim),
            open_set_map,
            source_dim: dim,
            target_dim: dim,
        }
    }

    /// Apply the morphism to a section in the source.
    pub fn apply_section(&self, section: &DVector<f64>) -> Option<DVector<f64>> {
        if section.nrows() != self.source_dim {
            return None;
        }
        Some(&self.section_map * section)
    }

    /// Apply to a set of local sections.
    pub fn apply_sections(&self, sections: &[Vec<f64>]) -> Vec<Vec<f64>> {
        sections
            .iter()
            .map(|s| {
                let v = DVector::from_vec(s.clone());
                let mapped = self.section_map * &v;
                mapped.iter().copied().collect()
            })
            .collect()
    }

    /// Compose two morphisms: (g ∘ f).
    pub fn compose(&self, other: &SheafMorphism) -> Option<SheafMorphism> {
        if self.target_name != other.source_name {
            return None;
        }
        let composed_map = &other.section_map * &self.section_map;
        Some(SheafMorphism::new(
            &self.source_name,
            &other.target_name,
            composed_map,
            // Open set map composition (simplified)
            self.open_set_map.clone(),
            self.source_dim,
            other.target_dim,
        ))
    }
}

/// Transfer learning result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransferResult {
    /// Source knowledge.
    pub source_sections: Vec<Vec<f64>>,
    /// Transferred knowledge in target domain.
    pub transferred_sections: Vec<Vec<f64>>,
    /// Whether transfer was successful (compatible sheaves).
    pub compatible: bool,
    /// Information preserved (0 to 1).
    pub preservation_ratio: f64,
}

/// Transfer knowledge from source domain to target domain.
pub fn transfer_knowledge(
    morphism: &SheafMorphism,
    source_sections: &[Vec<f64>],
    source_overlaps: &[(usize, usize)],
    target_overlaps: &[(usize, usize)],
) -> TransferResult {
    let transferred = morphism.apply_sections(source_sections);

    // Check if transferred sections are compatible in the target domain
    let integrator = KnowledgeIntegrator::new(morphism.target_dim);
    let result = integrator.integrate(&transferred, target_overlaps);

    let compatible = result.is_success();

    // Compute preservation ratio: how much information survived transfer
    let source_norm: f64 = source_sections
        .iter()
        .map(|s| s.iter().map(|x| x * x).sum::<f64>())
        .sum::<f64>()
        .sqrt()
        .max(1e-10);
    let target_norm: f64 = transferred
        .iter()
        .map(|s| s.iter().map(|x| x * x).sum::<f64>())
        .sum::<f64>()
        .sqrt()
        .max(1e-10);

    let preservation_ratio = (target_norm / source_norm).min(1.0);

    TransferResult {
        source_sections: source_sections.to_vec(),
        transferred_sections: transferred,
        compatible,
        preservation_ratio,
    }
}

/// Find the optimal morphism between two domains given corresponding observations.
pub fn learn_morphism(
    source_sections: &[Vec<f64>],
    target_sections: &[Vec<f64>],
    source_dim: usize,
    target_dim: usize,
) -> SheafMorphism {
    // Least-squares: find M such that M * S ≈ T
    // S is source_dim × n, T is target_dim × n
    let n = source_sections.len().min(target_sections.len());
    if n == 0 {
        return SheafMorphism::new(
            "source",
            "target",
            DMatrix::zeros(target_dim, source_dim),
            vec![],
            source_dim,
            target_dim,
        );
    }

    let s_matrix = DMatrix::from_columns(
        &source_sections[..n]
            .iter()
            .map(|s| DVector::from_vec(s.clone()))
            .collect::<Vec<_>>(),
    );
    let t_matrix = DMatrix::from_columns(
        &target_sections[..n]
            .iter()
            .map(|s| DVector::from_vec(s.clone()))
            .collect::<Vec<_>>(),
    );

    // M = T S⁺ (pseudoinverse)
    let s_pinv = s_matrix.clone().pseudo_inverse(1e-10).unwrap_or_else(|_| {
        DMatrix::zeros(source_dim, n)
    });
    let m = &t_matrix * &s_pinv;

    let mut open_set_map = Vec::new();
    for i in 0..n {
        open_set_map.push((i, i));
    }

    SheafMorphism::new("source", "target", m, open_set_map, source_dim, target_dim)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identity_morphism() {
        let m = SheafMorphism::identity("test", 2, 3);
        let v = DVector::from_vec(vec![1.0, 2.0]);
        let result = m.apply_section(&v).unwrap();
        assert_eq!(result[0], 1.0);
        assert_eq!(result[1], 2.0);
    }

    #[test]
    fn test_morphism_apply_sections() {
        let m = SheafMorphism::new(
            "a",
            "b",
            DMatrix::from_row_slice(1, 2, &[1.0, 1.0]),
            vec![(0, 0)],
            2,
            1,
        );
        let sections = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let mapped = m.apply_sections(&sections);
        assert_eq!(mapped[0][0], 3.0); // 1+2
        assert_eq!(mapped[1][0], 7.0); // 3+4
    }

    #[test]
    fn test_compose_morphisms() {
        let f = SheafMorphism::new(
            "a",
            "b",
            DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]),
            vec![(0, 0)],
            2,
            2,
        );
        let g = SheafMorphism::new(
            "b",
            "c",
            DMatrix::from_row_slice(2, 2, &[3.0, 0.0, 0.0, 3.0]),
            vec![(0, 0)],
            2,
            2,
        );
        let composed = f.compose(&g).unwrap();
        let v = DVector::from_vec(vec![1.0, 1.0]);
        let result = composed.apply_section(&v).unwrap();
        assert!((result[0] - 6.0).abs() < 1e-10); // 2*3
    }

    #[test]
    fn test_transfer_knowledge_identity() {
        let m = SheafMorphism::identity("test", 1, 2);
        let sections = vec![vec![5.0], vec![5.0]];
        let result = transfer_knowledge(&m, &sections, &[(0, 1)], &[(0, 1)]);
        assert!(result.compatible);
        assert!((result.preservation_ratio - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_learn_morphism() {
        let source = vec![vec![1.0], vec![2.0], vec![3.0]];
        let target = vec![vec![2.0], vec![4.0], vec![6.0]]; // y = 2x
        let m = learn_morphism(&source, &target, 1, 1);
        let test = DVector::from_vec(vec![5.0]);
        let result = m.apply_section(&test).unwrap();
        assert!((result[0] - 10.0).abs() < 0.1);
    }

    #[test]
    fn test_learn_morphism_empty() {
        let m = learn_morphism(&[], &[], 2, 2);
        assert_eq!(m.section_map.nrows(), 2);
        assert_eq!(m.section_map.ncols(), 2);
    }

    #[test]
    fn test_transfer_incompatible() {
        // Morphism that maps to inconsistent sections
        let m = SheafMorphism::new(
            "a",
            "b",
            DMatrix::from_row_slice(1, 1, &[1.0]),
            vec![(0, 0), (1, 1)],
            1,
            1,
        );
        let sections = vec![vec![1.0], vec![2.0]];
        let result = transfer_knowledge(&m, &sections, &[(0, 1)], &[(0, 1)]);
        assert!(!result.compatible);
    }
}
