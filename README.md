# lau-sheaf-learning

**Sheaf-theoretic learning — knowledge as sheaf sections, learnability via cohomology, active learning to minimize obstructions.**

`lau-sheaf-learning` frames machine learning as a sheaf-theoretic problem. An agent accumulates experience as *local sections* over a time-configuration base space. Whether those experiences can be integrated into a coherent global model depends on the sheaf cohomology of the resulting structure. When cohomology is trivial (H¹ = 0), all local knowledge glues into a global picture. When it isn't, the agent knows *exactly where* learning is obstructed and can act to resolve it.

## Key Idea

In classical topology, a **sheaf** assigns data to open sets and **restriction maps** govern how that data behaves under inclusion. Two local sections that agree on every overlap can be *glued* into a global section. Sheaf cohomology measures the failure of this gluing.

This crate treats learning through that lens:

| Topological concept | Learning analogue |
|---|---|
| Open sets | Regions of experience (sensor data over time/configuration) |
| Local sections | Observations within each region |
| Restriction maps | How observations relate across overlapping experience |
| H⁰ (global sections) | Knowledge the agent *can* integrate globally |
| H¹ (first cohomology) | **Learnability obstructions** — conflicts that prevent integration |
| Sheaf Laplacian Δ_F | Operator whose kernel = learnable sections |

The sheaf Laplacian Δ_F s = 0 characterizes which sections are learnable. Persistent cohomology tracks how knowledge and obstructions evolve as experience deepens. Transfer learning maps knowledge between domains via sheaf morphisms. Multi-modal learning combines sensor modalities as tensor products of sheaves.

## Install

Add to your `Cargo.toml`:

```toml
[dependencies]
lau-sheaf-learning = "0.1.0"
```

Requires **Rust 2021 edition**. Dependencies:

- [`nalgebra`](https://crates.io/crates/nalgebra) 0.33 — linear algebra
- [`serde`](https://crates.io/crates/serde) 1 + [`serde_json`](https://crates.io/crates/serde_json) 1 — serialization

## Quick Start

### Check if observations are globally integrable

```rust
use lau_sheaf_learning::{knowledge_cohomology, CohomologyResult};

// 3 regions of experience, pairwise overlapping, 2D sensor data
let cohomology = knowledge_cohomology(
    3,                              // 3 open sets
    &[(0, 1), (1, 2), (0, 2)],     // pairwise overlaps
    2,                              // 2D sensor data
);

println!("H⁰ (learnable) = {}", cohomology.h0);
println!("H¹ (obstructions) = {}", cohomology.h1);

if cohomology.is_globally_learnable() {
    println!("All knowledge integrates cleanly!");
} else {
    println!("There are {} obstruction(s) to resolve.", cohomology.h1);
}
```

### Build an experience sheaf and check learnability

```rust
use lau_sheaf_learning::{
    ExperienceSheaf, OpenSet, ConfigPoint, LocalSection,
    SheafLaplacian, RestrictionMap,
};
use nalgebra::DVector;

let mut sheaf = ExperienceSheaf::new(2); // 2D sensor data

// Add open sets (regions of experience)
sheaf.add_open_set(OpenSet::new(0, vec![
    ConfigPoint::new(0.0, vec![0.0, 0.0]),
], 1.0));
sheaf.add_open_set(OpenSet::new(1, vec![
    ConfigPoint::new(0.5, vec![0.0, 0.0]),
], 1.0));

// Add local sections (sensor readings)
sheaf.add_section(LocalSection::new(0, vec![DVector::from_vec(vec![1.0, 0.0])]));
sheaf.add_sections(LocalSection::new(1, vec![DVector::from_vec(vec![1.0, 0.0])]));

// Compute overlaps and Laplacian
let overlaps = sheaf.overlaps();
let laplacian = SheafLaplacian::from_overlaps(2, &overlaps, 2);

// Check if a section is learnable (in kernel of Δ_F)
let section = DVector::from_vec(vec![1.0, 0.0, 1.0, 0.0]);
println!("Learnable: {}", laplacian.is_learnable(&section, 1e-8));
```

### Integrate local sections into global knowledge

```rust
use lau_sheaf_learning::{KnowledgeIntegrator, IntegrationResult};

let integrator = KnowledgeIntegrator::new(2);
let observations = vec![
    vec![1.0, 2.0],  // Region 0 sees [1, 2]
    vec![1.0, 2.0],  // Region 1 agrees → gluable
];

match integrator.integrate(&observations, &[(0, 1)]) {
    IntegrationResult::Success { global, n_integrated } => {
        println!("Integrated {} regions into {:?}", n_integrated, global);
    }
    IntegrationResult::Obstructed { residual, cohomology, .. } => {
        println!("Obstructed! H¹ = {}, residual = {:.4}", cohomology.h1, residual);
    }
}
```

### Transfer learning via sheaf morphisms

```rust
use lau_sheaf_learning::{SheafMorphism, transfer_knowledge, learn_morphism};
use nalgebra::DMatrix;

// Learn a morphism from paired observations
let source = vec![vec![1.0], vec![2.0], vec![3.0]];
let target = vec![vec![2.0], vec![4.0], vec![6.0]]; // y = 2x
let morphism = learn_morphism(&source, &target, 1, 1);

// Transfer new knowledge
let result = transfer_knowledge(
    &morphism,
    &[vec![5.0]],
    &[],  // source overlaps
    &[],  // target overlaps
);
println!("Compatible: {}, preserved: {:.0}%", result.compatible, result.preservation_ratio * 100.0);
```

### Persistent learning (track knowledge birth/death)

```rust
use lau_sheaf_learning::{ExperienceFiltration, FeatureType};

let mut filt = ExperienceFiltration::new();
filt.add_layer(0.0, 1, &[], 1);                                  // 1 region, isolated
filt.add_layer(1.0, 2, &[(0, 1)], 1);                           // 2 regions, overlapping
filt.add_layer(2.0, 3, &[(0, 1), (1, 2), (0, 2)], 1);          // 3 regions, fully connected

let diagram = filt.compute_persistence();
println!("Alive knowledge at t=1.5: {}", diagram.alive_knowledge(1.5));
println!("Alive obstructions at t=2.0: {}", diagram.alive_obstructions(2.0));

// Most persistent features survive the longest
for bar in diagram.most_persistent(3) {
    println!("{:?}: born {:.1}, persistence {:?}", bar.feature_type, bar.birth, bar.persistence());
}
```

## API Reference

### Core Types

| Type | Module | Description |
|---|---|---|
| `CohomologyResult` | `cohomology` | H⁰, H¹, H² dimensions + helper methods |
| `CochainComplex` | `cohomology` | Čech cochain complex C⁰ → C¹ → C² |
| `ExperienceSheaf` | `experience_sheaf` | Sheaf over time-configuration space |
| `OpenSet` | `experience_sheaf` | Region of experience with radius |
| `LocalSection` | `experience_sheaf` | Sensor data defined over an open set |
| `RestrictionMap` | `experience_sheaf` | Maps sections between open sets |
| `ConfigPoint` | `experience_sheaf` | Point in time-configuration space |
| `SheafLaplacian` | `laplacian` | Δ_F = δᵀδ, kernel = learnable sections |
| `LearnableSpace` | `laplacian` | Kernel basis of the sheaf Laplacian |
| `KnowledgeIntegrator` | `integration` | Glues local sections → global |
| `IntegrationResult` | `integration` | Success or Obstructed with residual |
| `Learnability` | `obstruction` | GloballyLearnable / PartiallyObstructed / CompletelyObstructed |
| `ObstructionClass` | `obstruction` | A specific learning obstacle |
| `ObstructionAnalysis` | `obstruction` | Full obstruction report |
| `ExperienceFiltration` | `persistent` | Ordered layers of experience depth |
| `PersistenceDiagram` | `persistent` | Barcode of knowledge/obstruction birth-death |
| `PersistenceBar` | `persistent` | Single bar: birth, death, feature type |
| `Modality` | `multimodal` | Single sensor type with its own sheaf |
| `TensorProductSheaf` | `multimodal` | Joint sheaf from tensor product of modalities |
| `MultiModalLearner` | `multimodal` | Combines multiple sensor modalities |
| `SheafMorphism` | `transfer` | Structure-preserving map between sheaves |
| `TransferResult` | `transfer` | Outcome of knowledge transfer |

### Key Functions

| Function | Description |
|---|---|
| `knowledge_cohomology(n, overlaps, dim)` | Compute H⁰, H¹, H² for a sheaf configuration |
| `build_cech_complex(n, overlaps, dim)` | Build a Čech cochain complex from overlap data |
| `analyze_obstructions(n, overlaps, dim)` | Full obstruction analysis with problematic regions |
| `is_section_learnable(sections, overlaps)` | Check if specific sections are compatible |
| `obstruction_dimension(n, overlaps, dim)` | Just the H¹ dimension |
| `transfer_knowledge(morphism, sections, ...)` | Apply morphism and check compatibility |
| `learn_morphism(source, target, dims)` | Learn optimal morphism from paired data |
| `weighted_integrate(sections, weights, ...)` | Confidence-weighted integration |
| `generate_cover(points, radius, max)` | Auto-generate open set cover from sensor data |

## How It Works

### 1. Experience as a Sheaf

Sensor readings are *local sections* over open sets in a time-configuration base space. Each `OpenSet` covers a cluster of `ConfigPoint`s within a radius. `RestrictionMap`s connect sections across overlapping regions.

### 2. Čech Cohomology Detects Obstructions

From the open cover, a **Čech cochain complex** is built:

```
C⁰ ──δ⁰──→ C¹ ──δ¹──→ C²
```

- `δ⁰`: For each overlap (i,j), computes s_j − s_i (disagreement)
- `δ¹`: Alternating sums over triple overlaps

Cohomology groups are computed via matrix rank:
- **H⁰ = ker(δ⁰)**: Sections that agree everywhere → global knowledge
- **H¹ = ker(δ¹)/im(δ⁰)**: Failures that aren't explained by local disagreement
- **H² = C²/im(δ¹)**: Higher-order inconsistencies

### 3. Sheaf Laplacian Classifies Learnability

The **sheaf Laplacian** L = δᵀδ is a positive semi-definite matrix. Its kernel consists exactly of the learnable (globally consistent) sections. The `LearnableSpace` provides an orthonormal basis for this kernel and projection operators.

### 4. Knowledge Integration

`KnowledgeIntegrator` attempts to glue local sections:
- **Compatible sections** → average into a global section
- **Incompatible sections** → least-squares approximation + residual report showing *where* agreement fails

### 5. Obstruction Theory

`ObstructionAnalysis` classifies the learning situation:
- `GloballyLearnable`: H¹ = 0, no obstacles
- `PartiallyObstructed { obstruction_dim }`: Some knowledge works, some doesn't
- `CompletelyObstructed`: No global knowledge possible

`ObstructionClass` represents individual obstacles — cocycles that detect whether a specific section's failure is due to a particular obstruction.

### 6. Persistent Learning

An `ExperienceFiltration` orders experience by depth (amount of data). As depth increases:
- New knowledge (H⁰ classes) is **born**
- Obstructions (H¹ classes) can be **resolved** (die)
- The **persistence barcode** tracks this evolution

Long-lived features represent robust knowledge; short-lived ones are noise.

### 7. Multi-Modal Learning

Different sensors = different sheaves. Joint learning uses the **tensor product sheaf**:
- Section dimension: d_A × d_B
- Open sets: product of covers
- Overlaps: product of overlaps

The `MultiModalLearner` iteratively tensors modalities and computes joint cohomology.

### 8. Transfer Learning

A `SheafMorphism` maps sections from a source domain to a target domain via a linear section map and open set correspondence. `learn_morphism` finds the optimal map via least-squares (pseudoinverse). `transfer_knowledge` applies the map and checks if the transferred sections are compatible in the target.

## The Math

### Sheaves and Cohomology (Background)

A **presheaf** F on a topological space X assigns:
- A set F(U) to each open set U
- A restriction map ρ_V^U: F(U) → F(V) for each inclusion V ⊆ U

A **sheaf** satisfies the gluing axiom: compatible local sections extend uniquely to global sections.

**Čech cohomology** Ȟᵏ(U, F) measures the failure of the gluing axiom for an open cover U. For the constant sheaf Rⁿ:
- H⁰ = Rⁿ^c (c = number of connected components)
- H¹ detects "twists" that prevent gluing

### Sheaf Laplacian

Given a coboundary operator δ (the oriented incidence of the open cover), the **sheaf Laplacian** is:

```
Δ_F = δᵀδ
```

This is a generalization of the graph Laplacian. For the constant sheaf with d=1, it reduces to the standard graph Laplacian L = BᵀB (where B is the incidence matrix).

**Key property**: ker(Δ_F) ≅ H⁰(F). The learnable sections are exactly the harmonic sections.

### Hodge Decomposition

The space of 0-cochains splits orthogonally:

```
C⁰(F) = ker(Δ_F) ⊕ im(δᵀ) = H⁰(F) ⊕ im(δᵀ)
```

This means any section decomposes into a learnable part (harmonic) and an unlearnable part (coboundary image).

### Tensor Product of Sheaves

For modalities A and B with stalks F_A(U_i) = R^{d_A} and F_B(V_j) = R^{d_B}:

```
(F_A ⊗ F_B)(U_i × V_j) = R^{d_A · d_B}
```

The joint cohomology is computed from the product cover.

### Persistence

For a filtration {F_t} parameterized by experience depth t:

```
H⁰(F_t) → H⁰(F_{t+1})    (natural maps)
```

A **birth** occurs when a new cohomology class appears; a **death** when it merges with an existing class. The persistence barcode encodes the stability of knowledge.

## Test Suite

**63 tests** covering:

- Cohomology computation (9 tests): trivial, overlapping, empty sheaves, rank computation, closed cochains
- Experience sheaf construction (8 tests): distance, containment, intersection, sections, covers
- Knowledge integration (8 tests): compatible/incompatible sections, weighted integration, empty cases
- Sheaf Laplacian (8 tests): PSD property, kernel dimension, learnable space, spectrum, energy
- Multi-modal learning (7 tests): tensor products, joint cohomology, integration across modalities
- Obstruction theory (8 tests): learnability classification, obstruction classes, analysis
- Persistent learning (8 tests): barcodes, betti curves, filtrations, most-persistent features
- Transfer learning (7 tests): morphisms, composition, learning from data, compatibility

Run with:

```bash
cargo test
```

## License

MIT
