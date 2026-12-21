use serde::{Deserialize, Serialize};

use crate::error::{check_positive, GprError};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Point3 {
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Point3 { x, y, z }
    }

    pub fn origin() -> Self {
        Point3::new(0.0, 0.0, 0.0)
    }

    pub fn distance(&self, other: &Point3) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Vector3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vector3 {
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Vector3 { x, y, z }
    }

    pub fn norm(&self) -> f64 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    pub fn normalize(&self) -> Result<Vector3, GprError> {
        let norm = self.norm();
        if norm <= 0.0 || !norm.is_finite() {
            return Err(GprError::out_of_domain(
                "vector norm",
                norm,
                "finite and > 0",
            ));
        }
        Ok(Vector3::new(self.x / norm, self.y / norm, self.z / norm))
    }

    pub fn dot_product(&self, other: &Vector3) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub epsg_horizontal: u32,
    pub epsg_vertical: u32,
    pub horizontal_label: String,
    pub vertical_label: String,
    pub local_origin: Point3,
    pub local_rotation_rad: f64,
}

impl Frame {
    pub fn from_epsg(epsg_horizontal: u32, epsg_vertical: u32) -> Self {
        Frame {
            epsg_horizontal,
            epsg_vertical,
            horizontal_label: format!("EPSG:{epsg_horizontal}"),
            vertical_label: format!("EPSG:{epsg_vertical}"),
            local_origin: Point3::origin(),
            local_rotation_rad: 0.0,
        }
    }

    pub fn france_example() -> Self {
        Frame {
            epsg_horizontal: 2154,
            epsg_vertical: 5720,
            horizontal_label: "RGF93 v1 / Lambert-93".to_string(),
            vertical_label: "NGF-IGN69".to_string(),
            local_origin: Point3::origin(),
            local_rotation_rad: 0.0,
        }
    }

    pub fn with_local_frame(mut self, origin: Point3, rotation_rad: f64) -> Self {
        self.local_origin = origin;
        self.local_rotation_rad = rotation_rad;
        self
    }

    pub fn check(&self) -> Result<(), GprError> {
        for (name, code) in [
            ("epsg_horizontal", self.epsg_horizontal),
            ("epsg_vertical", self.epsg_vertical),
        ] {
            if code == 0 || code > 999_999 {
                return Err(GprError::out_of_domain(
                    name,
                    code as f64,
                    "EPSG code from 1 to 999999",
                ));
            }
        }
        if !self.local_rotation_rad.is_finite() {
            return Err(GprError::out_of_domain(
                "local_rotation_rad",
                self.local_rotation_rad,
                "finite",
            ));
        }
        Ok(())
    }

    pub fn local_to_global(&self, point: Point3) -> Point3 {
        let (sine, cosine) = self.local_rotation_rad.sin_cos();
        Point3 {
            x: self.local_origin.x + point.x * cosine - point.y * sine,
            y: self.local_origin.y + point.x * sine + point.y * cosine,
            z: self.local_origin.z + point.z,
        }
    }

    pub fn global_to_local(&self, point: Point3) -> Point3 {
        let (sine, cosine) = self.local_rotation_rad.sin_cos();
        let dx = point.x - self.local_origin.x;
        let dy = point.y - self.local_origin.y;
        Point3 {
            x: dx * cosine + dy * sine,
            y: -dx * sine + dy * cosine,
            z: point.z - self.local_origin.z,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Exposure {
    pub position: Point3,
    pub azimuth_rad: f64,
    pub site_rad: f64,
    pub instant_s: f64,
    pub position_uncertainty_m: f64,
}

impl Exposure {
    pub fn from_position(position: Point3) -> Self {
        Exposure {
            position,
            azimuth_rad: 0.0,
            site_rad: 0.0,
            instant_s: 0.0,
            position_uncertainty_m: 0.0,
        }
    }

    pub fn check(&self) -> Result<(), GprError> {
        for (name, value) in [
            ("position.x", self.position.x),
            ("position.y", self.position.y),
            ("position.z", self.position.z),
            ("azimuth_rad", self.azimuth_rad),
            ("site_rad", self.site_rad),
        ] {
            if !value.is_finite() {
                return Err(GprError::out_of_domain(name, value, "finite"));
            }
        }
        check_positive("instant_s", self.instant_s)?;
        check_positive("position_uncertainty_m", self.position_uncertainty_m)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Extent {
    pub minimum: Point3,
    pub maximum: Point3,
}

impl Extent {
    pub fn new(minimum: Point3, maximum: Point3) -> Result<Self, GprError> {
        let extent = Extent { minimum, maximum };
        extent.check()?;
        Ok(extent)
    }

    pub fn check(&self) -> Result<(), GprError> {
        for (name, low, high) in [
            ("x", self.minimum.x, self.maximum.x),
            ("y", self.minimum.y, self.maximum.y),
            ("z", self.minimum.z, self.maximum.z),
        ] {
            let ordinate = low.is_finite() && high.is_finite() && low < high;
            if !ordinate {
                return Err(GprError::out_of_domain(
                    &format!("extent on {name}"),
                    low,
                    "finite and strictly below the maximum",
                ));
            }
        }
        Ok(())
    }

    pub fn contains(&self, point: &Point3) -> bool {
        (self.minimum.x..=self.maximum.x).contains(&point.x)
            && (self.minimum.y..=self.maximum.y).contains(&point.y)
            && (self.minimum.z..=self.maximum.z).contains(&point.z)
    }

    pub fn volume_m3(&self) -> f64 {
        (self.maximum.x - self.minimum.x)
            * (self.maximum.y - self.minimum.y)
            * (self.maximum.z - self.minimum.z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOLERANCE: f64 = 1e-12;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= TOLERANCE * b.abs().max(1.0)
    }

    #[test]
    fn point_at_known_distance() {
        let a = Point3::new(0.0, 0.0, 0.0);
        let b = Point3::new(3.0, 4.0, 0.0);
        assert!(close(a.distance(&b), 5.0));
    }

    #[test]
    fn normalization_gives_unit_norm() {
        let v = Vector3::new(1.0, 2.0, -2.0).normalize().unwrap();
        assert!(close(v.norm(), 1.0));
        assert!(close(v.x, 1.0 / 3.0));
    }

    #[test]
    fn zero_vector_does_not_normalize() {
        assert!(Vector3::new(0.0, 0.0, 0.0).normalize().is_err());
    }

    #[test]
    fn dot_product_of_perpendicular_vectors_is_zero() {
        let a = Vector3::new(1.0, 0.0, 0.0);
        let b = Vector3::new(0.0, 1.0, 0.0);
        assert!(close(a.dot_product(&b), 0.0));
    }

    #[test]
    fn france_example_carries_correct_codes() {
        let frame = Frame::france_example();
        assert_eq!(frame.epsg_horizontal, 2154);
        assert_eq!(frame.epsg_vertical, 5720);
        assert!(frame.check().is_ok());
    }

    #[test]
    fn site_outside_france_works_the_same() {
        let frame = Frame::from_epsg(27700, 5701);
        assert!(frame.check().is_ok());
        assert_eq!(frame.horizontal_label, "EPSG:27700");
        assert!(Frame::from_epsg(32633, 5773).check().is_ok());
    }

    #[test]
    fn absurd_epsg_code_is_rejected() {
        assert!(Frame::from_epsg(0, 5720).check().is_err());
        assert!(Frame::from_epsg(2154, 0).check().is_err());
        assert!(Frame::from_epsg(1_000_000, 5720).check().is_err());
    }

    #[test]
    fn without_rotation_or_offset_local_is_global() {
        let frame = Frame::from_epsg(2154, 5720);
        let point = Point3::new(12.5, -3.25, 1.75);
        assert_eq!(frame.local_to_global(point), point);
    }

    #[test]
    fn quarter_turn_rotation_sends_x_to_y() {
        let frame = Frame::from_epsg(2154, 5720)
            .with_local_frame(Point3::origin(), std::f64::consts::FRAC_PI_2);
        let global = frame.local_to_global(Point3::new(1.0, 0.0, 0.0));
        assert!(close(global.x, 0.0));
        assert!(close(global.y, 1.0));
    }

    const ROUND_TRIP_TOLERANCE_M: f64 = 1e-9;

    #[test]
    fn local_global_conversion_is_reversible() {
        let frame = Frame::france_example()
            .with_local_frame(Point3::new(652_143.21, 6_862_456.78, 34.56), 0.37);
        let departure = Point3::new(4.25, -1.75, -2.5);
        let reverse = frame.global_to_local(frame.local_to_global(departure));
        for (name, obtained, expected) in [
            ("x", reverse.x, departure.x),
            ("y", reverse.y, departure.y),
            ("z", reverse.z, departure.z),
        ] {
            let gap = (obtained - expected).abs();
            assert!(
                gap < ROUND_TRIP_TOLERANCE_M,
                "on {name}: gap of {gap:.3e} m, beyond the nanometer"
            );
        }
    }

    #[test]
    fn round_trip_is_bit_exact_on_centered_local_frame() {
        let frame = Frame::from_epsg(2154, 5720).with_local_frame(Point3::origin(), 0.37);
        let departure = Point3::new(4.25, -1.75, -2.5);
        let reverse = frame.global_to_local(frame.local_to_global(departure));
        assert!((reverse.x - departure.x).abs() < 1e-15);
        assert!((reverse.y - departure.y).abs() < 1e-15);
        assert_eq!(reverse.z.to_bits(), departure.z.to_bits());
    }

    #[test]
    fn local_altitude_shifts_by_origin_z() {
        let frame = Frame::from_epsg(2154, 5720).with_local_frame(Point3::new(0.0, 0.0, 34.5), 0.0);
        let global = frame.local_to_global(Point3::new(0.0, 0.0, -2.0));
        assert!(close(global.z, 32.5));
    }

    #[test]
    fn minimal_pose_is_valid() {
        let pose = Exposure::from_position(Point3::new(1.0, 2.0, 0.0));
        assert!(pose.check().is_ok());
    }

    #[test]
    fn pose_with_negative_uncertainty_is_rejected() {
        let mut pose = Exposure::from_position(Point3::origin());
        pose.position_uncertainty_m = -0.1;
        assert!(pose.check().is_err());
    }

    #[test]
    fn pose_with_non_finite_position_is_rejected() {
        let mut pose = Exposure::from_position(Point3::origin());
        pose.position.x = f64::NAN;
        assert!(pose.check().is_err());
    }

    #[test]
    fn street_extent_has_right_volume() {
        let extent = Extent::new(Point3::new(0.0, 0.0, -4.0), Point3::new(20.0, 6.0, 0.0)).unwrap();
        assert!(close(extent.volume_m3(), 480.0));
        assert!(extent.contains(&Point3::new(10.0, 3.0, -2.0)));
        assert!(!extent.contains(&Point3::new(10.0, 3.0, -5.0)));
    }

    #[test]
    fn reversed_extent_is_rejected() {
        assert!(Extent::new(Point3::new(10.0, 0.0, -4.0), Point3::new(0.0, 6.0, 0.0)).is_err());
    }

    #[test]
    fn flat_extent_is_rejected() {
        assert!(Extent::new(Point3::origin(), Point3::new(10.0, 6.0, 0.0)).is_err());
    }
}
