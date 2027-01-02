//! Deterministic simulation, DB/file recovery and component tests.
//! Individual test groups live in sibling files to stay under hygiene limits.

#[path = "tests_model.rs"]
mod model_tests;

#[path = "tests_db.rs"]
mod db_tests;

#[path = "tests_tail.rs"]
mod tail_tests;

#[path = "tests_legacy.rs"]
mod legacy_tests;

#[path = "tests_regression.rs"]
mod regression_tests;

#[path = "tests_recovery_ports.rs"]
mod recovery_port_tests;

#[path = "tests_live_fixes.rs"]
mod live_fixes_tests;

#[path = "tests_invariants.rs"]
mod invariant_tests;
