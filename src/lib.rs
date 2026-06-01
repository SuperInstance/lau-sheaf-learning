//! # lau-sheaf-learning
//!
//! Sheaf-theoretic learning — agents learn by building sheaves over their experience.
//! Sheaf cohomology determines what can and cannot be learned.
//!
//! - H⁰ = global knowledge (sections that extend globally)
//! - H¹ ≠ 0 means learnability obstructions exist
//! - H² = higher-order learning failures
//!
//! The sheaf Laplacian Δ_F s = 0 characterizes learnable sections.

mod experience_sheaf;
mod cohomology;
mod obstruction;
mod integration;
mod laplacian;
mod persistent;
mod multimodal;
mod transfer;
mod active;
mod plato;

pub use experience_sheaf::*;
pub use cohomology::*;
pub use obstruction::*;
pub use integration::*;
pub use laplacian::*;
pub use persistent::*;
pub use multimodal::*;
pub use transfer::*;
pub use active::*;
pub use plato::*;
