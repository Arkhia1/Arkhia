pub mod error;
pub mod frames;
pub mod likelihood;
pub mod materials;
pub mod measurement;
pub mod numbers;
pub mod outcome;
pub mod petrophysics;
pub mod prior_map;
pub mod rng;
pub mod scene;
pub mod simulator;
pub mod storage;
pub mod traceability;
pub mod units;

pub use error::GprError;

pub const CONTRACT_VERSION: &str = "1.0";

pub const NAME: &str = "base";

pub const NUMBER: &str = "N0";

pub fn hello() -> String {
    format!("hello from crate {NAME} ({NUMBER})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hello_names_the_module_and_its_number() {
        assert_eq!(hello(), "hello from crate base (N0)");
    }

    #[test]
    fn contract_version_is_stated() {
        assert_eq!(CONTRACT_VERSION, "1.0");
    }
}
