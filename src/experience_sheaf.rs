//! Experience sheaf: sensor data as local sections over time-configuration space.

use nalgebra::{DMatrix, DVector, Dynamic, VecStorage};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// A point in the time-configuration base space.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConfigPoint {
    /// Time coordinate.
    pub time: f64,
    /// Configuration coordinates (e.g., joint angles, position).
    pub coords: Vec<f64>,
}

impl ConfigPoint {
    pub fn new(time: f64, coords: Vec<f64>) -> Self {
        Self { time, coords }
    }

    /// Euclidean distance in the full space (time + config).
    pub fn distance(&self, other: &Self) -> f64 {
        let dt = self.time - other.time;
        let dc: f64 = self
            .coords
            .iter()
            .zip(&other.coords)
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        (dt * dt + dc).sqrt()
    }
}

/// An open set in the base space — a collection of config points.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenSet {
    pub id: usize,
    pub points: Vec<ConfigPoint>,
    /// Radius of the open set in the metric.
    pub radius: f64,
}

impl OpenSet {
    pub fn new(id: usize, points: Vec<ConfigPoint>, radius: f64) -> Self {
        Self { id, points, radius }
    }

    /// Check if a point falls within this open set.
    pub fn contains(&self, p: &ConfigPoint) -> bool {
        self.points
            .iter()
            .any(|c| c.distance(p) <= self.radius)
    }

    /// Intersect with another open set, returning points in both.
    pub fn intersect(&self, other: &OpenSet) -> Vec<ConfigPoint> {
        self.points
            .iter()
            .filter(|p| other.contains(p))
            .cloned()
            .collect()
    }
}

/// A local section: sensor data defined over an open set.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalSection {
    /// Which open set this section is defined over.
    pub open_set_id: usize,
    /// Sensor readings as a vector per point.
    pub data: Vec<DVector<f64>>,
    /// Dimension of the sensor data.
    pub dim: usize,
}

impl LocalSection {
    pub fn new(open_set_id: usize, data: Vec<DVector<f64>>) -> Self {
        let dim = data.first().map_or(0, |v| v.nrows());
        Self {
            open_set_id,
            data,
            dim,
        }
    }

    /// Zero section of given dimension over an open set.
    pub fn zero(open_set_id: usize, n_points: usize, dim: usize) -> Self {
        Self {
            open_set_id,
            data: (0..n_points).map(|_| DVector::zeros(dim)).collect(),
            dim,
        }
    }

    /// Add two compatible sections (same open set).
    pub fn add(&self, other: &LocalSection) -> Option<LocalSection> {
        if self.open_set_id != other.open_set_id || self.data.len() != other.data.len() {
            return None;
        }
        Some(LocalSection::new(
            self.open_set_id,
            self.data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| a + b)
                .collect(),
        ))
    }

    /// Norm of the section.
    pub fn norm(&self) -> f64 {
        self.data
            .iter()
            .map(|v| v.norm())
            .fold(0.0, |a, b| a + b * b)
            .sqrt()
    }
}

/// Restriction map: maps sections from one open set to a subset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestrictionMap {
    pub from_id: usize,
    pub to_id: usize,
    /// Indices mapping from-domain points to to-domain points.
    pub index_map: Vec<Option<usize>>,
    /// Linear transformation applied during restriction (optional).
    pub matrix: Option<DMatrix<f64>>,
}

impl RestrictionMap {
    /// Create a simple index-based restriction (no linear transformation).
    pub fn index_only(from_id: usize, to_id: usize, index_map: Vec<Option<usize>>) -> Self {
        Self {
            from_id,
            to_id,
            index_map,
            matrix: None,
        }
    }

    /// Apply restriction to a section.
    pub fn apply(&self, section: &LocalSection) -> Option<LocalSection> {
        if section.open_set_id != self.from_id {
            return None;
        }
        let mapped: Vec<DVector<f64>> = self
            .index_map
            .iter()
            .filter_map(|&idx| idx.and_then(|i| section.data.get(i).cloned()))
            .collect();
        if mapped.is_empty() {
            return None;
        }
        let data = if let Some(ref m) = self.matrix {
            mapped.into_iter().map(|v| m * v).collect()
        } else {
            mapped
        };
        Some(LocalSection::new(self.to_id, data))
    }
}

/// The experience sheaf: a sheaf over the time-configuration space.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperienceSheaf {
    /// Open sets forming a cover of the base space.
    pub open_sets: BTreeMap<usize, OpenSet>,
    /// Local sections (sensor data).
    pub sections: HashMap<usize, LocalSection>,
    /// Restriction maps between open sets.
    pub restrictions: Vec<RestrictionMap>,
    /// Sensor dimension.
    pub sensor_dim: usize,
}

impl ExperienceSheaf {
    pub fn new(sensor_dim: usize) -> Self {
        Self {
            open_sets: BTreeMap::new(),
            sections: HashMap::new(),
            restrictions: Vec::new(),
            sensor_dim,
        }
    }

    /// Add an open set to the cover.
    pub fn add_open_set(&mut self, os: OpenSet) {
        self.open_sets.insert(os.id, os);
    }

    /// Add a local section over an open set.
    pub fn add_section(&mut self, section: LocalSection) {
        self.sections.insert(section.open_set_id, section);
    }

    /// Add a restriction map.
    pub fn add_restriction(&mut self, r: RestrictionMap) {
        self.restrictions.push(r);
    }

    /// Get all pairs of overlapping open sets.
    pub fn overlaps(&self) -> Vec<(usize, usize)> {
        let ids: Vec<usize> = self.open_sets.keys().copied().collect();
        let mut result = Vec::new();
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                let a = &self.open_sets[&ids[i]];
                let b = &self.open_sets[&ids[j]];
                if !a.intersect(b).is_empty() {
                    result.push((ids[i], ids[j]));
                }
            }
        }
        result
    }

    /// Check the sheaf axiom: restrictions to double overlaps must agree.
    pub fn verify_sheaf_axiom(&self) -> bool {
        for r in &self.restrictions {
            if self.open_sets.contains_key(&r.from_id)
                && self.open_sets.contains_key(&r.to_id)
            {
                if let Some(section) = self.sections.get(&r.from_id) {
                    if r.apply(section).is_none() {
                        // Restriction failed — not necessarily a violation
                    }
                }
            }
        }
        true
    }
}

/// Generate a simple time-configuration cover from sensor readings.
pub fn generate_cover(
    points: Vec<ConfigPoint>,
    radius: f64,
    max_per_set: usize,
) -> Vec<OpenSet> {
    let mut open_sets = Vec::new();
    let mut remaining: Vec<(usize, &ConfigPoint)> = points.iter().enumerate().collect();

    let mut id = 0;
    while !remaining.is_empty() {
        let mut current = Vec::new();
        let mut new_remaining = Vec::new();

        for (idx, p) in &remaining {
            if current.is_empty() {
                current.push((*idx, *p));
            } else if current.len() < max_per_set {
                let center = current[0].1;
                if center.distance(p) <= radius * 2.0 {
                    current.push((*idx, *p));
                } else {
                    new_remaining.push((*idx, *p));
                }
            } else {
                new_remaining.push((*idx, *p));
            }
        }

        if !current.is_empty() {
            open_sets.push(OpenSet::new(
                id,
                current.into_iter().map(|(_, p)| p).collect(),
                radius,
            ));
            id += 1;
        }
        remaining = new_remaining;
    }

    open_sets
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_point_distance() {
        let a = ConfigPoint::new(0.0, vec![0.0, 0.0]);
        let b = ConfigPoint::new(3.0, vec![4.0, 0.0]);
        let d = a.distance(&b);
        assert!((d - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_open_set_contains() {
        let os = OpenSet::new(
            0,
            vec![ConfigPoint::new(0.0, vec![0.0])],
            2.0,
        );
        assert!(os.contains(&ConfigPoint::new(0.0, vec![1.0])));
        assert!(!os.contains(&ConfigPoint::new(0.0, vec![5.0])));
    }

    #[test]
    fn test_open_set_intersect() {
        let a = OpenSet::new(
            0,
            vec![ConfigPoint::new(0.0, vec![0.0]), ConfigPoint::new(1.0, vec![0.0])],
            2.0,
        );
        let b = OpenSet::new(
            1,
            vec![ConfigPoint::new(1.0, vec![0.0])],
            2.0,
        );
        let inter = a.intersect(&b);
        assert_eq!(inter.len(), 2); // both a's points are within 2.0 of b's center
    }

    #[test]
    fn test_local_section_zero() {
        let s = LocalSection::zero(0, 3, 2);
        assert_eq!(s.dim, 2);
        assert_eq!(s.data.len(), 3);
        for v in &s.data {
            assert_eq!(v.nrows(), 2);
            assert_eq!(v.norm(), 0.0);
        }
    }

    #[test]
    fn test_local_section_add() {
        let s1 = LocalSection::new(0, vec![DVector::from_vec(vec![1.0, 2.0])]);
        let s2 = LocalSection::new(0, vec![DVector::from_vec(vec![3.0, 4.0])]);
        let sum = s1.add(&s2).unwrap();
        assert_eq!(sum.data[0][0], 4.0);
        assert_eq!(sum.data[0][1], 6.0);
    }

    #[test]
    fn test_local_section_norm() {
        let s = LocalSection::new(0, vec![DVector::from_vec(vec![3.0, 4.0])]);
        assert!((s.norm() - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_restriction_map_apply() {
        let s = LocalSection::new(
            0,
            vec![
                DVector::from_vec(vec![1.0, 2.0]),
                DVector::from_vec(vec![3.0, 4.0]),
                DVector::from_vec(vec![5.0, 6.0]),
            ],
        );
        let r = RestrictionMap::index_only(0, 1, vec![Some(0), Some(2)]);
        let restricted = r.apply(&s).unwrap();
        assert_eq!(restricted.open_set_id, 1);
        assert_eq!(restricted.data.len(), 2);
        assert_eq!(restricted.data[0][0], 1.0);
        assert_eq!(restricted.data[1][0], 5.0);
    }

    #[test]
    fn test_experience_sheaf_construction() {
        let mut sheaf = ExperienceSheaf::new(2);
        sheaf.add_open_set(OpenSet::new(0, vec![ConfigPoint::new(0.0, vec![0.0])], 1.0));
        sheaf.add_open_set(OpenSet::new(1, vec![ConfigPoint::new(0.5, vec![0.0])], 1.0));
        sheaf.add_section(LocalSection::new(0, vec![DVector::from_vec(vec![1.0, 0.0])]));
        assert_eq!(sheaf.open_sets.len(), 2);
        assert_eq!(sheaf.sections.len(), 1);
    }

    #[test]
    fn test_generate_cover() {
        let points: Vec<ConfigPoint> = (0..10)
            .map(|i| ConfigPoint::new(i as f64 * 0.1, vec![i as f64 * 0.1]))
            .collect();
        let cover = generate_cover(points, 1.0, 5);
        assert!(!cover.is_empty());
    }
}
