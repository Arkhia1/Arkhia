pub mod batches;
pub mod calibration;
pub mod convergence;
pub mod threads;
pub mod verdict;

pub const NAME: &str = "control";

pub const NUMBER: &str = "N6";

pub fn hello() -> String {
    format!("hello from crate {NAME} ({NUMBER})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hello_names_the_module_and_its_number() {
        assert_eq!(hello(), "hello from crate control (N6)");
    }
}
