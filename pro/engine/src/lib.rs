//! frds Pro's Data check: what a dataset is, and what in it to look at.
//!
//! Source-available under `pro/LICENSE`; frds runs it only with a licence key.
//! The checks were written first in TypeScript; this is that engine, made to
//! say the same (tests/oracle holds what the TypeScript engine said), and to
//! read a file of any size once, on all of a computer's processors.

pub mod analyse;
pub mod cells;
pub mod checks;
pub mod examine;
pub mod forest;
pub mod plan;
pub mod stats;

pub use analyse::{Level, Options};
pub use examine::{examine_all, Examined, Settings};
pub use plan::{plan_of, Column, Data, Plan, Role, Values};
