//! Persistent learning: filtration over experience depth, birth/death of knowledge.
//!
//! Analogous to persistent homology: as experience increases, we track when
//! knowledge (H⁰ classes) and obstructions (H¹ classes) are born and die.

use crate::cohomology::knowledge_cohomology;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A bar in the persistence barcode.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PersistenceBar {
    /// Experience depth at which this feature is born.
    pub birth: f64,
    /// Experience depth at which this feature dies (None = never dies).
    pub death: Option<f64>,
    /// The type of feature.
    pub feature_type: FeatureType,
    /// Dimension of the feature.
    pub dimension: usize,
}

/// Type of persistent feature.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum FeatureType {
    /// Knowledge (H⁰ class) — global section.
    Knowledge,
    /// Obstruction (H¹ class) — learning obstacle.
    Obstruction,
    /// Higher-order failure (H²).
    HigherFailure,
}

impl PersistenceBar {
    /// Persistence length (infinity if never dies).
    pub fn persistence(&self) -> Option<f64> {
        self.death.map(|d| d - self.birth)
    }

    /// Is this bar still alive at the given depth?
    pub fn alive_at(&self, depth: f64) -> bool {
        depth >= self.birth && self.death.map_or(true, |d| depth < d)
    }
}

/// A persistence diagram.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistenceDiagram {
    pub bars: Vec<PersistenceBar>,
    /// Maximum experience depth.
    pub max_depth: f64,
}

impl PersistenceDiagram {
    pub fn new(bars: Vec<PersistenceBar>, max_depth: f64) -> Self {
        Self { bars, max_depth }
    }

    /// Number of alive knowledge features at a given depth.
    pub fn alive_knowledge(&self, depth: f64) -> usize {
        self.bars
            .iter()
            .filter(|b| b.alive_at(depth) && b.feature_type == FeatureType::Knowledge)
            .count()
    }

    /// Number of alive obstructions at a given depth.
    pub fn alive_obstructions(&self, depth: f64) -> usize {
        self.bars
            .iter()
            .filter(|b| b.alive_at(depth) && b.feature_type == FeatureType::Obstruction)
            .count()
    }

    /// Betti curve: Betti number as a function of experience depth.
    pub fn betti_curve(&self, feature_type: &FeatureType, n_samples: usize) -> Vec<(f64, usize)> {
        (0..=n_samples)
            .map(|i| {
                let depth = self.max_depth * i as f64 / n_samples as f64;
                let count = self
                    .bars
                    .iter()
                    .filter(|b| b.alive_at(depth) && b.feature_type == *feature_type)
                    .count();
                (depth, count)
            })
            .collect()
    }

    /// The most persistent features (by persistence length).
    pub fn most_persistent(&self, n: usize) -> Vec<&PersistenceBar> {
        let mut bars: Vec<&PersistenceBar> = self.bars.iter().collect();
        bars.sort_by(|a, b| {
            let pa = a.persistence().unwrap_or(f64::INFINITY);
            let pb = b.persistence().unwrap_or(f64::INFINITY);
            pb.partial_cmp(&pa).unwrap()
        });
        bars.into_iter().take(n).collect()
    }
}

/// A filtration of experience data: ordered by depth parameter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperienceFiltration {
    /// Depth levels in increasing order.
    pub depths: Vec<f64>,
    /// At each depth, which open sets and overlaps exist.
    pub layers: Vec<FiltrationLayer>,
}

/// One layer of the filtration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FiltrationLayer {
    pub depth: f64,
    pub n_open_sets: usize,
    pub overlaps: Vec<(usize, usize)>,
    pub section_dim: usize,
}

impl ExperienceFiltration {
    pub fn new() -> Self {
        Self {
            depths: Vec::new(),
            layers: Vec::new(),
        }
    }

    /// Add a layer to the filtration.
    pub fn add_layer(
        &mut self,
        depth: f64,
        n_open_sets: usize,
        overlaps: Vec<(usize, usize)>,
        section_dim: usize,
    ) {
        self.depths.push(depth);
        self.layers.push(FiltrationLayer {
            depth,
            n_open_sets,
            overlaps,
            section_dim,
        });
    }

    /// Compute persistent cohomology from this filtration.
    pub fn compute_persistence(&self) -> PersistenceDiagram {
        let mut bars: Vec<PersistenceBar> = Vec::new();
        let mut prev_h0 = 0;
        let mut prev_h1 = 0;
        let mut prev_h2 = 0;

        // Track active bars
        let mut active_knowledge: Vec<usize> = Vec::new(); // indices into bars
        let mut active_obstructions: Vec<usize> = Vec::new();
        let mut active_higher: Vec<usize> = Vec::new();

        for layer in &self.layers {
            let cohom = knowledge_cohomology(layer.n_open_sets, &layer.overlaps, layer.section_dim);

            // Handle H⁰ changes
            if cohom.h0 > prev_h0 {
                // New knowledge born
                for _ in 0..(cohom.h0 - prev_h0) {
                    let idx = bars.len();
                    bars.push(PersistenceBar {
                        birth: layer.depth,
                        death: None,
                        feature_type: FeatureType::Knowledge,
                        dimension: 0,
                    });
                    active_knowledge.push(idx);
                }
            } else if cohom.h0 < prev_h0 {
                // Knowledge died
                for _ in 0..(prev_h0 - cohom.h0) {
                    if let Some(idx) = active_knowledge.pop() {
                        bars[idx].death = Some(layer.depth);
                    }
                }
            }

            // Handle H¹ changes
            if cohom.h1 > prev_h1 {
                for _ in 0..(cohom.h1 - prev_h1) {
                    let idx = bars.len();
                    bars.push(PersistenceBar {
                        birth: layer.depth,
                        death: None,
                        feature_type: FeatureType::Obstruction,
                        dimension: 1,
                    });
                    active_obstructions.push(idx);
                }
            } else if cohom.h1 < prev_h1 {
                for _ in 0..(prev_h1 - cohom.h1) {
                    if let Some(idx) = active_obstructions.pop() {
                        bars[idx].death = Some(layer.depth);
                    }
                }
            }

            // Handle H² changes
            if cohom.h2 > prev_h2 {
                for _ in 0..(cohom.h2 - prev_h2) {
                    let idx = bars.len();
                    bars.push(PersistenceBar {
                        birth: layer.depth,
                        death: None,
                        feature_type: FeatureType::HigherFailure,
                        dimension: 2,
                    });
                    active_higher.push(idx);
                }
            } else if cohom.h2 < prev_h2 {
                for _ in 0..(prev_h2 - cohom.h2) {
                    if let Some(idx) = active_higher.pop() {
                        bars[idx].death = Some(layer.depth);
                    }
                }
            }

            prev_h0 = cohom.h0;
            prev_h1 = cohom.h1;
            prev_h2 = cohom.h2;
        }

        let max_depth = self.depths.last().copied().unwrap_or(0.0);
        PersistenceDiagram::new(bars, max_depth)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_persistence_bar_alive() {
        let bar = PersistenceBar {
            birth: 0.0,
            death: Some(5.0),
            feature_type: FeatureType::Knowledge,
            dimension: 0,
        };
        assert!(bar.alive_at(2.5));
        assert!(!bar.alive_at(6.0));
        assert!(!bar.alive_at(-1.0));
    }

    #[test]
    fn test_persistence_bar_eternal() {
        let bar = PersistenceBar {
            birth: 0.0,
            death: None,
            feature_type: FeatureType::Obstruction,
            dimension: 1,
        };
        assert!(bar.alive_at(100.0));
        assert_eq!(bar.persistence(), None);
    }

    #[test]
    fn test_persistence_bar_length() {
        let bar = PersistenceBar {
            birth: 1.0,
            death: Some(4.0),
            feature_type: FeatureType::Knowledge,
            dimension: 0,
        };
        assert_eq!(bar.persistence(), Some(3.0));
    }

    #[test]
    fn test_persistence_diagram_alive_counts() {
        let diagram = PersistenceDiagram::new(
            vec![
                PersistenceBar {
                    birth: 0.0,
                    death: Some(3.0),
                    feature_type: FeatureType::Knowledge,
                    dimension: 0,
                },
                PersistenceBar {
                    birth: 1.0,
                    death: None,
                    feature_type: FeatureType::Knowledge,
                    dimension: 0,
                },
            ],
            5.0,
        );
        assert_eq!(diagram.alive_knowledge(0.5), 1);
        assert_eq!(diagram.alive_knowledge(2.0), 2);
        assert_eq!(diagram.alive_knowledge(4.0), 1);
    }

    #[test]
    fn test_betti_curve() {
        let diagram = PersistenceDiagram::new(
            vec![PersistenceBar {
                birth: 0.0,
                death: Some(2.0),
                feature_type: FeatureType::Knowledge,
                dimension: 0,
            }],
            4.0,
        );
        let curve = diagram.betti_curve(&FeatureType::Knowledge, 4);
        assert_eq!(curve[0].1, 1); // at depth 0
        assert_eq!(curve[4].1, 0); // at depth 4
    }

    #[test]
    fn test_filtration_persistence_growing_cover() {
        let mut filt = ExperienceFiltration::new();
        // Start with 1 open set, then add more
        filt.add_layer(0.0, 1, &[], 1);
        filt.add_layer(1.0, 2, &[(0, 1)], 1);
        filt.add_layer(2.0, 3, &[(0, 1), (1, 2), (0, 2)], 1);

        let diagram = filt.compute_persistence();
        assert!(!diagram.bars.is_empty());
    }

    #[test]
    fn test_filtration_single_layer() {
        let mut filt = ExperienceFiltration::new();
        filt.add_layer(0.0, 2, &[], 1);
        let diagram = filt.compute_persistence();
        assert_eq!(diagram.alive_knowledge(0.0), 2); // 2 independent sections
    }

    #[test]
    fn test_most_persistent() {
        let diagram = PersistenceDiagram::new(
            vec![
                PersistenceBar {
                    birth: 0.0,
                    death: Some(1.0),
                    feature_type: FeatureType::Knowledge,
                    dimension: 0,
                },
                PersistenceBar {
                    birth: 0.0,
                    death: Some(5.0),
                    feature_type: FeatureType::Knowledge,
                    dimension: 0,
                },
            ],
            5.0,
        );
        let top = diagram.most_persistent(1);
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].persistence(), Some(5.0));
    }
}
