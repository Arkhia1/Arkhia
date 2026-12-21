pub mod choice;
pub mod decision_bench;
pub mod doubt;

pub const NAME: &str = "decision";

pub const NUMBER: &str = "N7";

pub fn hello() -> String {
    format!("hello from crate {NAME} ({NUMBER})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hello_names_the_module_and_its_number() {
        assert_eq!(hello(), "hello from crate decision (N7)");
    }
}
