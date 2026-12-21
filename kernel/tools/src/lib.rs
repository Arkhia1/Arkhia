pub const NAME: &str = "tools";

pub const NUMBER: &str = "N8";

pub fn hello() -> String {
    format!("hello from crate {NAME} ({NUMBER})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hello_names_the_module_and_its_number() {
        assert_eq!(hello(), "hello from crate tools (N8)");
    }
}
