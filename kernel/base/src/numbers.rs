use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

pub trait Number:
    Copy
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn constant(value: f64) -> Self;

    fn root(self) -> Self;

    fn power(self, exponent: f64) -> Self;

    fn logarithm(self) -> Self;

    fn exponential(self) -> Self;

    fn value(self) -> f64;

    fn derivative(self) -> f64;
}

impl Number for f64 {
    fn constant(value: f64) -> Self {
        value
    }

    fn root(self) -> Self {
        self.sqrt()
    }

    fn power(self, exponent: f64) -> Self {
        self.powf(exponent)
    }

    fn logarithm(self) -> Self {
        self.ln()
    }

    fn exponential(self) -> Self {
        self.exp()
    }

    fn value(self) -> f64 {
        self
    }

    fn derivative(self) -> f64 {
        0.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dual {
    pub value: f64,
    pub derivative: f64,
}

impl Dual {
    pub fn variable(value: f64) -> Self {
        Dual {
            value,
            derivative: 1.0,
        }
    }

    pub fn fixed(value: f64) -> Self {
        Dual {
            value,
            derivative: 0.0,
        }
    }
}

impl Add for Dual {
    type Output = Dual;

    fn add(self, other: Dual) -> Dual {
        Dual {
            value: self.value + other.value,
            derivative: self.derivative + other.derivative,
        }
    }
}

impl AddAssign for Dual {
    fn add_assign(&mut self, other: Dual) {
        self.value += other.value;
        self.derivative += other.derivative;
    }
}

impl Sub for Dual {
    type Output = Dual;

    fn sub(self, other: Dual) -> Dual {
        Dual {
            value: self.value - other.value,
            derivative: self.derivative - other.derivative,
        }
    }
}

impl Mul for Dual {
    type Output = Dual;

    #[allow(clippy::suspicious_arithmetic_impl)]
    fn mul(self, other: Dual) -> Dual {
        Dual {
            value: self.value * other.value,
            derivative: self.derivative * other.value + self.value * other.derivative,
        }
    }
}

impl Div for Dual {
    type Output = Dual;

    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, other: Dual) -> Dual {
        Dual {
            value: self.value / other.value,
            derivative: (self.derivative * other.value - self.value * other.derivative)
                / (other.value * other.value),
        }
    }
}

impl Neg for Dual {
    type Output = Dual;

    fn neg(self) -> Dual {
        Dual {
            value: -self.value,
            derivative: -self.derivative,
        }
    }
}

impl Number for Dual {
    fn constant(value: f64) -> Self {
        Dual::fixed(value)
    }

    fn root(self) -> Self {
        let root = self.value.sqrt();
        Dual {
            value: root,
            derivative: self.derivative / (2.0 * root),
        }
    }

    fn power(self, exponent: f64) -> Self {
        Dual {
            value: self.value.powf(exponent),
            derivative: exponent * self.value.powf(exponent - 1.0) * self.derivative,
        }
    }

    fn logarithm(self) -> Self {
        Dual {
            value: self.value.ln(),
            derivative: self.derivative / self.value,
        }
    }

    fn exponential(self) -> Self {
        let exponential = self.value.exp();
        Dual {
            value: exponential,
            derivative: self.derivative * exponential,
        }
    }

    fn value(self) -> f64 {
        self.value
    }

    fn derivative(self) -> f64 {
        self.derivative
    }
}

pub fn finite_difference_derivative<F>(function: F, point: f64) -> f64
where
    F: Fn(f64) -> f64,
{
    let step = f64::EPSILON.cbrt() * point.abs().max(1.0);
    (function(point + step) - function(point - step)) / (2.0 * step)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FINITE_DIFFERENCE_TOLERANCE: f64 = 1e-6;

    fn close(a: f64, b: f64, tolerance: f64) -> bool {
        (a - b).abs() <= tolerance * b.abs().max(1.0)
    }

    #[test]
    fn variable_has_derivative_one_and_constant_zero() {
        assert_eq!(Dual::variable(3.0).derivative, 1.0);
        assert_eq!(Dual::fixed(3.0).derivative, 0.0);
        assert_eq!(<f64 as Number>::derivative(3.0), 0.0);
    }

    #[test]
    fn sum_differentiates_term_by_term() {
        let x = Dual::variable(2.0);
        let sum = x + x + Dual::fixed(5.0);
        assert_eq!(sum.value, 9.0);
        assert_eq!(sum.derivative, 2.0);
    }

    #[test]
    fn difference_differentiates_term_by_term() {
        let x = Dual::variable(2.0);
        let difference = Dual::fixed(10.0) - x;
        assert_eq!(difference.value, 8.0);
        assert_eq!(difference.derivative, -1.0);
    }

    #[test]
    fn product_follows_product_rule() {
        let x = Dual::variable(3.0);
        let square = x * x;
        assert_eq!(square.value, 9.0);
        assert_eq!(square.derivative, 6.0);
    }

    #[test]
    fn quotient_follows_quotient_rule() {
        let x = Dual::variable(4.0);
        let inverse = Dual::fixed(1.0) / x;
        assert_eq!(inverse.value, 0.25);
        assert!(close(inverse.derivative, -1.0 / 16.0, 1e-15));
    }

    #[test]
    fn negation_flips_derivative_sign() {
        let x = Dual::variable(2.0);
        assert_eq!((-x).value, -2.0);
        assert_eq!((-x).derivative, -1.0);
    }

    #[test]
    fn square_root_differentiates_to_one_over_two_roots() {
        let x = Dual::variable(4.0);
        let root = x.root();
        assert_eq!(root.value, 2.0);
        assert!(close(root.derivative, 0.25, 1e-15));
    }

    #[test]
    fn power_differentiates_to_p_times_u_to_p_minus_one() {
        let x = Dual::variable(2.0);
        let power = x.power(1.4);
        assert!(close(power.value, 2.0_f64.powf(1.4), 1e-15));
        assert!(close(power.derivative, 1.4 * 2.0_f64.powf(0.4), 1e-15));
    }

    #[test]
    fn logarithm_and_exponential_differentiate_correctly() {
        let x = Dual::variable(3.0);
        assert!(close(x.logarithm().derivative, 1.0 / 3.0, 1e-15));
        assert!(close(x.exponential().derivative, 3.0_f64.exp(), 1e-15));
    }

    #[test]
    fn composite_formula_matches_finite_difference() {
        fn formula<N: Number>(x: N) -> N {
            (N::constant(1.0) + N::constant(3.0) * x * x).root() / (N::constant(2.0) + x)
        }
        for point in [0.1, 0.5, 1.0, 3.0, 17.5] {
            let dual = formula(Dual::variable(point)).derivative;
            let finite = finite_difference_derivative(formula::<f64>, point);
            assert!(
                close(dual, finite, FINITE_DIFFERENCE_TOLERANCE),
                "at {point}: dual {dual} versus finite difference {finite}"
            );
        }
    }

    #[test]
    fn same_formula_gives_same_value_as_float_and_dual() {
        fn formula<N: Number>(x: N) -> N {
            N::constant(2.0) * x.root() + x.power(1.9)
        }
        for point in [0.25, 1.0, 4.0] {
            let as_float = formula(point);
            let as_dual = formula(Dual::variable(point)).value;
            assert_eq!(as_float.to_bits(), as_dual.to_bits());
        }
    }

    #[test]
    fn finite_difference_recovers_known_derivative() {
        let obtained = finite_difference_derivative(f64::sin, 0.0);
        assert!(close(obtained, 1.0, 1e-9), "{obtained}");
    }
}
