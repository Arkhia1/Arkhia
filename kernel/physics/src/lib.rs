pub mod croque_monsieur;
pub mod fdtd2d;
pub mod fdtd3d;
pub mod muons;
pub mod radar_reflection;
pub mod rays;
pub mod xrays;

pub const NAME: &str = "physics";

pub const NUMBER: &str = "N2";

pub fn hello() -> String {
    format!("hello from crate {NAME} ({NUMBER})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hello_names_the_module_and_its_number() {
        assert_eq!(hello(), "hello from crate physics (N2)");
    }
}
