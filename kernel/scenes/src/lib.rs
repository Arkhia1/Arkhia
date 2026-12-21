pub mod dataset;
pub mod generator;
pub mod measurements;
pub mod noise;
pub mod sampler;
pub mod truth;

pub const NAME: &str = "scenes";

pub const NUMBER: &str = "N12";

pub fn hello() -> String {
    format!("hello from crate {NAME} ({NUMBER})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hello_names_the_module_and_its_number() {
        assert_eq!(hello(), "hello from crate scenes (N12)");
    }
}
