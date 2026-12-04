//! frds Pro's Data check: what a dataset is, and what in it to look at.
//!
//! Source-available under `pro/LICENSE`; frds runs it only with a licence key.
//! The checks were written first in TypeScript; this is that engine, made to
//! say the same (tests/oracle holds what the TypeScript engine said), and to
//! read a file of any size once, on all of a computer's processors.

// Kept as the checks were first written, so the two engines can be read side
// by side: `!(x > cut)` skips NaN on purpose, orders stay one branch each, and
// loops index several arrays at once.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::needless_range_loop, clippy::if_same_then_else, clippy::unnecessary_sort_by, clippy::too_many_arguments)]

pub mod analyse;
pub mod cells;
pub mod checks;
pub mod context;
pub mod examine;
pub mod forest;
pub mod plan;
pub mod rules;
pub mod stats;
pub mod stream;

pub use analyse::{Level, Options};
pub use examine::{examine_all, Examined, Settings};
pub use plan::{plan_of, Column, Data, Plan, Role, Values};
