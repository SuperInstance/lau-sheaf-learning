//! Sheaf Laplacian for learning: Δ_F s = 0 ⟹ s is learnable.

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// The sheaf Laplacian Δ_F, analogous to the graph Laplacian but generalized to sheaves.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SheafLaplacian {
    /// The Laplacian matrix L = δᵀ δ (simplified).
    pub matrix: DMatrix<f64>,
    /// Dimension of the space (number of open sets × section dim).
    pub dimension: usize,
    /// Section dimension per open set.
    pub section_dim: usize,
    /// Number of open sets.
    pub n_open_sets: usize,
}

impl SheafLaplacian {
    /// Build from coboundary matrix: L = δᵀ δ.
    pub fn from_coboundary(delta: &DMatrix<f64>, n_open_sets: usize, section_dim: usize) -> Self {
        let l = delta.transpose() * delta;
        Self {
            matrix: l,
            dimension: delta.ncols(),
            section_dim,
            n_open_sets,
        }
    }

    /// Build from overlap structure with identity restriction maps.
    pub fn from_overlaps(
        n_open_sets: usize,
        overlaps: &[(usize, usize)],
        section_dim: usize,
    ) -> Self {
        let dim = n_open_sets * section_dim;
        let n_edges = overlaps.len();

        // Build coboundary: for each overlap (i,j), the row encodes (e_j - e_i)
        let mut delta_data = vec![0.0; n_edges * section_dim * dim];
        for (edge_idx, &(i, j)) in overlaps.iter().enumerate() {
            for d in 0..section_dim {
                let row = edge_idx * section_dim + d;
                delta_data[row * dim + i * section_dim + d] = -1.0;
                delta_data[row * dim + j * section_dim + d] = 1.0;
            }
        }
        let delta = DMatrix::from_row_slice(n_edges * section_dim, dim, &delta_data);
        Self::from_coboundary(&delta, n_open_sets, section_dim)
    }

    /// Apply the Laplacian to a section: Δ_F s = L s.
    pub fn apply(&self, s: &DVector<f64>) -> DVector<f64> {
        &self.matrix * s
    }

    /// Check if a section is learnable: Δ_F s = 0.
    pub fn is_learnable(&self, s: &DVector<f64>, tolerance: f64) -> bool {
        let result = self.apply(s);
        result.norm() < tolerance
    }

    /// Find all learnable sections (kernel of L).
    pub fn learnable_space(&self) -> LearnableSpace {
        let svd = self.matrix.svd(true, true);
        let threshold = 1e-8 * self.dimension.max(1) as f64;

        let mut basis = Vec::new();
        if let Some(vt) = &svd.v_t {
            for i in 0..self.dimension {
                if i < svd.singular_values.len() && svd.singular_values[i] < threshold {
                    let col: Vec<f64> = vt.row(i).iter().copied().collect();
                    basis.push(DVector::from_vec(col));
                }
            }
        }

        let dimension = basis.len();
        LearnableSpace { basis, dimension }
    }

    /// Compute the energy of a section: E(s) = sᵀ L s.
    pub fn energy(&self, s: &DVector<f64>) -> f64 {
        let ls = self.apply(s);
        s.dot(&ls)
    }
}

/// The space of learnable sections (kernel of the sheaf Laplacian).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearnableSpace {
    /// Basis vectors for the learnable space.
    pub basis: Vec<DVector<f64>>,
    /// Dimension of the learnable space (= H⁰).
    pub dimension: usize,
}

impl LearnableSpace {
    pub fn new(basis: Vec<DVector<f64>>) -> Self {
        let dimension = basis.len();
        Self { basis, dimension }
    }

    /// Check if a section belongs to the learnable space.
    pub fn contains(&self, s: &DVector<f64>, tolerance: f64) -> bool {
        if self.dimension == 0 {
            return s.norm() < tolerance;
        }
        // Project onto the learnable space
        let projection = self.project(s);
        let residual = s - &projection;
        residual.norm() < tolerance
    }

    /// Project a section onto the learnable space.
    pub fn project(&self, s: &DVector<f64>) -> DVector<f64> {
        if self.dimension == 0 {
            return DVector::zeros(s.nrows());
        }
        let mut proj = DVector::zeros(s.nrows());
        for b in &self.basis {
            let coeff = b.dot(s);
            proj += coeff * b;
        }
        proj
    }
}

/// Compute the sheaf Laplacian spectrum (eigenvalues).
pub fn laplacian_spectrum(laplacian: &SheafLaplacian) -> Vec<f64> {
    let mut eigenvalues = laplacacian_sym_eigenvalues(&laplacian.matrix);
    eigenvalues.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eigenvalues
}

/// Simple eigenvalue computation for symmetric matrices via power iteration + deflation.
fn laplacacian_sym_eigenvalues(m: &DMatrix<f64>) -> Vec<f64> {
    let n = m.nrows();
    if n == 0 {
        return vec![];
    }
    let mut eigenvalues = Vec::new();
    let mut current = m.clone();
    let max_iter = 100;
    let tol = 1e-10;

    for _ in 0..n {
        // Power iteration for dominant eigenvalue
        let mut v = DVector::from_element(n, 1.0 / (n as f64).sqrt());
        let mut eigenval = 0.0;
        for _ in 0..max_iter {
            let w = &current * &v;
            let norm = w.norm();
            if norm < tol {
                eigenval = 0.0;
                break;
            }
            v = w / norm;
            eigenval = v.dot(&(&current * &v));
        }
        eigenvalues.push(eigenval);

        // Deflate
        if eigenval.abs() > tol {
            current -= eigenval * &v * v.transpose();
        }
    }

    eigenvalues
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sheaf_laplacian_single_set() {
        let lap = SheafLaplacian::from_overlaps(1, &[], 2);
        // No overlaps → L = 0 → everything is learnable
        let s = DVector::from_vec(vec![1.0, 2.0]);
        assert!(lap.is_learnable(&s, 1e-8));
    }

    #[test]
    fn test_sheaf_laplacian_two_sets() {
        let lap = SheafLaplacian::from_overlaps(2, &[(0, 1)], 1);
        // L = [[1, -1], [-1, 1]]
        // Kernel: vectors where s0 = s1
        let s_consistent = DVector::from_vec(vec![1.0, 1.0]);
        assert!(lap.is_learnable(&s_consistent, 1e-8));

        let s_inconsistent = DVector::from_vec(vec![1.0, 2.0]);
        assert!(!lap.is_learnable(&s_inconsistent, 1e-8));
    }

    #[test]
    fn test_learnable_space_dimension() {
        let lap = SheafLaplacian::from_overlaps(2, &[(0, 1)], 1);
        let space = lap.learnable_space();
        // Should have dimension 1 (constant sections)
        assert_eq!(space.dimension, 1);
    }

    #[test]
    fn test_learnable_space_contains() {
        let lap = SheafLaplacian::from_overlaps(2, &[(0, 1)], 1);
        let space = lap.learnable_space();
        let s = DVector::from_vec(vec![3.0, 3.0]);
        assert!(space.contains(&s, 1e-6));
    }

    #[test]
    fn test_learnable_space_project() {
        let lap = SheafLaplacian::from_overlaps(2, &[(0, 1)], 1);
        let space = lap.learnable_space();
        let s = DVector::from_vec(vec![1.0, 3.0]);
        let proj = space.project(&s);
        // Projection onto constant sections should be [2, 2]
        assert!((proj[0] - 2.0).abs() < 1e-6);
        assert!((proj[1] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_laplacian_energy() {
        let lap = SheafLaplacian::from_overlaps(2, &[(0, 1)], 1);
        let s_learnable = DVector::from_vec(vec![5.0, 5.0]);
        let s_unlearnable = DVector::from_vec(vec![5.0, 0.0]);
        assert!(lap.energy(&s_learnable) < lap.energy(&s_unlearnable));
    }

    #[test]
    fn test_laplacian_spectrum() {
        let lap = SheafLaplacian::from_overlaps(2, &[(0, 1)], 1);
        let spectrum = laplacian_spectrum(&lap);
        assert!(!spectrum.is_empty());
        // Smallest eigenvalue should be ~0 (learnable space)
        assert!(spectrum[0].abs() < 0.5);
    }

    #[test]
    fn test_laplacian_no_overlaps() {
        let lap = SheafLaplacian::from_overlaps(3, &[], 2);
        let space = lap.learnable_space();
        // Everything is learnable when no overlaps
        assert_eq!(space.dimension, 6);
    }
}
