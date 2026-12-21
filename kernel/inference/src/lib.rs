pub mod bench;
pub mod bound;
pub mod budget;
pub mod delayed;
pub mod direct;
pub mod emulator;
pub mod evidence;
pub mod fusion;
pub mod jumps;
pub mod mcmc;
pub mod objects;
pub mod objects_bench;
pub mod parameters;
pub mod proposer;
pub mod proposer_bench;
pub mod reading;
pub mod resolution;
pub mod score;

#[cfg(test)]
mod experiments;

pub const NAME: &str = "inference";

pub const NUMBER: &str = "N4";

pub fn hello() -> String {
    format!("hello from crate {NAME} ({NUMBER})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hello_names_the_module_and_its_number() {
        assert_eq!(hello(), "hello from crate inference (N4)");
    }
}
