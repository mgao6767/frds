//! The engine's thresholds, in one place. They are set by the engine's
//! authors against the bench suite; they are not knowledge about firms, and
//! users do not learn them.

/// Thresholds the self-configuration and helpers use.
#[derive(Debug, Clone, Copy)]
pub struct Tuning {
    /// Anchors (exact names unique on both sides) needed to judge which
    /// columns correspond.
    pub min_anchors: usize,
    /// Anchors enough to test columns of one known meaning.
    pub min_anchors_known: usize,
    /// A column pair is kept when it agrees on at least this share of anchors...
    pub field_min_agree: f64,
    /// ...and the odds of agreeing among anchors are this many times the odds
    /// among random pairs.
    pub field_odds: f64,
    /// A helper's names flow to a table when they resemble its names this
    /// often...
    pub names_min_agree: f64,
    /// ...and this many times as often as by chance.
    pub names_over_chance: f64,
    /// Other names kept for one record, at most.
    pub max_aliases: usize,
    /// Group names (parents and subsidiaries) kept for one record, at most.
    pub max_group: usize,
    /// A chain of links is left out when this share of its pairs only repeat
    /// a compared column.
    pub chain_echo: f64,
    /// Two chains are one when their pairs overlap this much.
    pub chain_same: f64,
    /// A route's first step is sure from this probability.
    pub route_sure: f64,
    /// The firm shape of name agreement weighs nothing at this firm score
    /// (the share of names with a legal form or descriptor)...
    pub firm_none: f64,
    /// ...and fully from this one.
    pub firm_full: f64,
    /// Two columns of one identifier join when this share of the smaller
    /// one's values are in the other, however few.
    pub key_join_share: f64,
    /// A memory applies to a task whose A shares this share of its headers.
    pub memory_alike: f64,
    /// The firm shape of name agreement weighs this many times |A| times the
    /// firm score (1 lost on firm tasks; 2 did not).
    pub name_alpha0: f64,
    /// Numbers in names are compared when this share of both sides' names
    /// hold one.
    pub numbers_min_share: f64,
    /// The weight, in links, of a known pair's usual shape as a prior on m.
    pub alpha0: f64,
    /// A route tries every entity within this many bits of the best.
    pub route_near_bits: f64,
}

/// The engine's thresholds.
pub const TUNING: Tuning = Tuning {
    min_anchors: 30,
    min_anchors_known: 5,
    field_min_agree: 0.25,
    field_odds: 2.0,
    names_min_agree: 0.2,
    names_over_chance: 3.0,
    max_aliases: 100,
    max_group: 200,
    chain_echo: 0.9,
    chain_same: 0.8,
    route_sure: 0.8,
    route_near_bits: 2.0,
    key_join_share: 0.8,
    memory_alike: 0.8,
    name_alpha0: 2.0,
    numbers_min_share: 0.3,
    alpha0: 15.0,
    firm_none: 0.1,
    firm_full: 0.5,
};
