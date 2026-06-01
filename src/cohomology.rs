//! Sheaf cohomology computation for knowledge spaces.

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Cohomology group dimension result.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CohomologyResult {
    /// Dimension of H⁰ (global sections).
    pub h0: usize,
    /// Dimension of H¹ (first cohomology / obstructions).
    pub h1: usize,
    /// Dimension of H² (second cohomology / higher failures).
    pub h2: usize,
}

impl CohomologyResult {
    pub fn new(h0: usize, h1: usize, h2: usize) -> Self {
        Self { h0, h1, h2 }
    }

    /// Are there learnability obstructions?
    pub fn has_obstructions(&self) -> bool {
        self.h1 > 0
    }

    /// Is all knowledge globally integrable?
    pub fn is_globally_learnable(&self) -> bool {
        self.h1 == 0 && self.h2 == 0
    }
}

/// A cochain complex for computing sheaf cohomology.
/// C⁰ → C¹ → C² with coboundary maps δ⁰, δ¹.
#[derive(Debug, Clone)]
pub struct CochainComplex {
    /// Dimension of C⁰ (0-cochains = sections on each open set).
    pub dim0: usize,
    /// Dimension of C¹ (1-cochains = sections on pairwise overlaps).
    pub dim1: usize,
    /// Dimension of C² (2-cochains = sections on triple overlaps).
    pub dim2: usize,
    /// Coboundary δ⁰: C⁰ → C¹ as a matrix.
    pub delta0: DMatrix<f64>,
    /// Coboundary δ¹: C¹ → C² as a matrix.
    pub delta1: DMatrix<f64>,
}

impl CochainComplex {
    pub fn new(
        dim0: usize,
        dim1: usize,
        dim2: usize,
        delta0: DMatrix<f64>,
        delta1: DMatrix<f64>,
    ) -> Self {
        Self {
            dim0,
            dim1,
            dim2,
            delta0,
            delta1,
        }
    }

    /// Compute cohomology via rank computation.
    /// H⁰ = ker(δ⁰), H¹ = ker(δ¹)/im(δ⁰), H² = C²/im(δ¹).
    pub fn compute_cohomology(&self) -> CohomologyResult {
        let rank_d0 = compute_rank(&self.delta0);
        let rank_d1 = compute_rank(&self.delta1);

        let h0 = self.dim0 - rank_d0;
        // ker(δ¹) dimension = dim1 - rank(δ¹)
        let ker_d1 = if self.dim1 > 0 {
            self.dim1.saturating_sub(rank_d1)
        } else {
            0
        };
        let h1 = ker_d1.saturating_sub(rank_d0);
        let h2 = self.dim2.saturating_sub(rank_d1);

        CohomologyResult::new(h0, h1, h2)
    }

    /// Compute δ⁰(s) for a 0-cochain.
    pub fn apply_delta0(&self, s: &DVector<f64>) -> DVector<f64> {
        &self.delta0 * s
    }

    /// Compute δ¹(c) for a 1-cochain.
    pub fn apply_delta1(&self, c: &DVector<f64>) -> DVector<f64> {
        &self.delta1 * c
    }

    /// Check if a 0-cochain is closed (δ⁰(s) = 0), meaning it's a global section.
    pub fn is_closed_0(&self, s: &DVector<f64>) -> bool {
        let d = self.apply_delta0(s);
        d.norm() < 1e-10
    }
}

/// Compute the (numerical) rank of a matrix via SVD-like thresholding.
fn compute_rank(m: &DMatrix<f64>) -> usize {
    if m.nrows() == 0 || m.ncols() == 0 {
        return 0;
    }
    let svd = m.svd(false, false);
    // Count singular values above threshold
    let threshold = 1e-8 * m.nrows().max(m.ncols()) as f64;
    svd.singular_values
        .iter()
        .filter(|&&s| s > threshold)
        .count()
}

/// Build a Čech cochain complex from open set overlap data.
/// Given n open sets, compute overlap structure and coboundary maps.
pub fn build_cech_complex(
    n_sets: usize,
    overlaps: &[(usize, usize)],
    section_dim: usize,
) -> CochainComplex {
    let dim0 = n_sets * section_dim;
    let dim1 = overlaps.len() * section_dim;

    // For simplicity, compute triple overlaps from pairwise
    let triple: Vec<(usize, usize, usize)> = {
        let mut t = Vec::new();
        let pair_set: std::collections::HashSet<(usize, usize)> =
            overlaps.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
        for &(i, j) in overlaps {
            let ij = (i.min(j), i.max(j));
            for &(k, l) in overlaps {
                let kl = (k.min(l), k.max(l));
                if ij == kl { continue; }
                // Check if {i,j} ∩ {k,l} is non-empty
                let shared = if i == k || i == l { Some(i) } else if j == k || j == l { Some(j) } else { None };
                if let Some(s) = shared {
                    let others: Vec<usize> = [i, j, k, l].iter().filter(|&&x| x != s).copied().collect();
                    if others.len() >= 2 {
                        let triple = sort3(shared, others[0], others[1]);
                        if !t.contains(&triple) {
                            t.push(triple);
                        }
                    }
                }
            }
        }
        t
    };

    let dim2 = triple.len() * section_dim;

    // Build δ⁰: for each overlap (i,j), the coboundary is s_j|_{ij} - s_i|_{ij}
    let mut delta0_data = vec![0.0; dim1 * dim0];
    for (idx, &(i, j)) in overlaps.iter().enumerate() {
        // s_j - s_i on overlap (i,j)
        for d in 0..section_dim {
            let row = idx * section_dim + d;
            // -s_i component
            delta0_data[row * dim0 + i * section_dim + d] = -1.0;
            // +s_j component
            delta0_data[row * dim0 + j * section_dim + d] = 1.0;
        }
    }
    let delta0 = DMatrix::from_row_slice(dim1, dim0, &delta0_data);

    // Build δ¹: for each triple (i,j,k), alternating sum
    let mut delta1_data = vec![0.0; dim2 * dim1];
    for (tidx, &(i, j, k)) in triple.iter().enumerate() {
        // δ¹(c)_{ijk} = c_{jk} - c_{ik} + c_{ij}
        for d in 0..section_dim {
            let row = tidx * section_dim + d;
            if let Some(pidx) = find_overlap_idx(overlaps, i, j) {
                delta1_data[row * dim1 + pidx * section_dim + d] += 1.0;
            }
            if let Some(pidx) = find_overlap_idx(overlaps, i, k) {
                delta1_data[row * dim1 + pidx * section_dim + d] -= 1.0;
            }
            if let Some(pidx) = find_overlap_idx(overlaps, j, k) {
                delta1_data[row * dim1 + pidx * section_dim + d] += 1.0;
            }
        }
    }
    let delta1 = DMatrix::from_row_slice(dim2, dim1, &delta1_data);

    CochainComplex::new(dim0, dim1, dim2, delta0, delta1)
}

fn sort3(a: usize, b: usize, c: usize) -> (usize, usize, usize) {
    let mut v = vec![a, b, c];
    v.sort();
    (v[0], v[1], v[2])
}

fn find_overlap_idx(overlaps: &[(usize, usize)], i: usize, j: usize) -> Option<usize> {
    overlaps
        .iter()
        .position(|&(a, b)| (a == i && b == j) || (a == j && b == i))
}

/// Compute knowledge space cohomology from a sheaf description.
pub fn knowledge_cohomology(
    n_open_sets: usize,
    overlaps: &[(usize, usize)],
    section_dim: usize,
) -> CohomologyResult {
    if n_open_sets == 0 {
        return CohomologyResult::new(0, 0, 0);
    }
    let complex = build_cech_complex(n_open_sets, overlaps, section_dim);
    complex.compute_cohomology()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trivial_cohomology_single_open_set() {
        // One open set, no overlaps → H⁰ = dim, H¹ = 0, H² = 0
        let result = knowledge_cohomology(1, &[], 2);
        assert_eq!(result.h0, 2);
        assert_eq!(result.h1, 0);
        assert_eq!(result.h2, 0);
        assert!(result.is_globally_learnable());
        assert!(!result.has_obstructions());
    }

    #[test]
    fn test_two_overlapping_sets_consistent() {
        // Two open sets that agree on overlap → H¹ = 0
        let result = knowledge_cohomology(2, &[(0, 1)], 1);
        // δ⁰ maps (s0, s1) → s1 - s0, rank 1, so H⁰ = 2-1 = 1
        assert_eq!(result.h0, 1);
    }

    #[test]
    fn test_cohomology_result_helpers() {
        let r = CohomologyResult::new(3, 2, 1);
        assert!(r.has_obstructions());
        assert!(!r.is_globally_learnable());
    }

    #[test]
    fn test_empty_sheaf() {
        let result = knowledge_cohomology(0, &[], 1);
        assert_eq!(result.h0, 0);
        assert_eq!(result.h1, 0);
    }

    #[test]
    fn test_compute_rank_identity() {
        let m = DMatrix::identity(3, 3);
        assert_eq!(compute_rank(&m), 3);
    }

    #[test]
    fn test_compute_rank_zero() {
        let m = DMatrix::zeros(3, 3);
        assert_eq!(compute_rank(&m), 0);
    }

    #[test]
    fn test_cochain_complex_is_closed() {
        let complex = CochainComplex::new(
            2,
            1,
            0,
            DMatrix::from_row_slice(1, 2, &[1.0, -1.0]),
            DMatrix::zeros(0, 1),
        );
        let s = DVector::from_vec(vec![1.0, 1.0]);
        assert!(complex.is_closed_0(&s));
    }

    #[test]
    fn test_cochain_complex_not_closed() {
        let complex = CochainComplex::new(
            2,
            1,
            0,
            DMatrix::from_row_slice(1, 2, &[1.0, -1.0]),
            DMatrix::zeros(0, 1),
        );
        let s = DVector::from_vec(vec![1.0, 2.0]);
        assert!(!complex.is_closed_0(&s));
    }

    #[test]
    fn test_three_sets_with_obstruction() {
        // Three open sets with pairwise overlaps can have H¹ > 0
        let result = knowledge_cohomology(3, &[(0, 1), (1, 2), (0, 2)], 1);
        // This should give meaningful cohomology
        assert!(result.h0 > 0);
    }

    #[test]
    fn test_build_cech_complex_dimensions() {
        let complex = build_cech_complex(3, &[(0, 1), (1, 2)], 2);
        assert_eq!(complex.dim0, 6); // 3 sets × 2 dim
        assert_eq!(complex.dim1, 4); // 2 overlaps × 2 dim
    }
}
