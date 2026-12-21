use base::error::GprError;

const C0: f64 = 299_792_458.0;
const MU0: f64 = 1.256_637_062_12e-6;
const EPS0: f64 = 8.854_187_812_8e-12;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Medium {
    pub permittivity: f64,
    pub conductivity: f64,
}

pub const AIR: Medium = Medium {
    permittivity: 1.0,
    conductivity: 0.0,
};

#[derive(Debug, Clone)]
pub struct Grid {
    nx: usize,
    ny: usize,
    step_m: f64,
    media: Vec<Medium>,
}

impl Grid {
    pub fn new(width_m: f64, height_m: f64, step_m: f64) -> Result<Self, GprError> {
        base::error::check_strictly_positive("step_m", step_m)?;
        let (nx, ny) = (
            (width_m / step_m).round() as usize + 1,
            (height_m / step_m).round() as usize + 1,
        );
        if nx < 3 || ny < 3 {
            return Err(GprError::MalformedFile("FDTD grid too small".to_string()));
        }
        Ok(Grid {
            nx,
            ny,
            step_m,
            media: vec![AIR; nx * ny],
        })
    }

    pub fn rectangle(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, medium: Medium) {
        for j in 0..self.ny {
            for i in 0..self.nx {
                let (x, y) = (i as f64 * self.step_m, j as f64 * self.step_m);
                if x >= x0 - 1e-9 && x <= x1 + 1e-9 && y >= y0 - 1e-9 && y <= y1 + 1e-9 {
                    self.media[j * self.nx + i] = medium;
                }
            }
        }
    }

    pub fn disk(&mut self, x: f64, y: f64, radius_m: f64, medium: Medium) {
        for j in 0..self.ny {
            for i in 0..self.nx {
                let (dx, dy) = (i as f64 * self.step_m - x, j as f64 * self.step_m - y);
                if dx * dx + dy * dy <= radius_m * radius_m + 1e-12 {
                    self.media[j * self.nx + i] = medium;
                }
            }
        }
    }

    pub fn time_step_s(&self) -> f64 {
        1.0 / (C0 * (2.0 / (self.step_m * self.step_m)).sqrt())
    }

    pub fn trace(
        &self,
        source: (f64, f64),
        receiver: (f64, f64),
        frequency_hz: f64,
        window_s: f64,
    ) -> Result<Vec<f64>, GprError> {
        let slowest = self
            .media
            .iter()
            .map(|m| m.permittivity)
            .fold(1.0, f64::max)
            .sqrt();
        let shortest = C0 / slowest / (2.0 * frequency_hz);
        if self.step_m > shortest / 10.0 {
            return Err(GprError::out_of_domain(
                "FDTD grid step",
                self.step_m,
                "at most a tenth of the shortest wavelength (numerical dispersion)",
            ));
        }
        let (nx, ny, h) = (self.nx, self.ny, self.step_m);
        let dt = self.time_step_s();
        let grid_cell = |(x, y): (f64, f64)| -> Result<usize, GprError> {
            let (i, j) = ((x / h).round() as isize, (y / h).round() as isize);
            if i <= 0 || j <= 0 || i >= nx as isize - 1 || j >= ny as isize - 1 {
                return Err(GprError::MalformedFile(
                    "point outside the FDTD grid".to_string(),
                ));
            }
            Ok(j as usize * nx + i as usize)
        };
        let (s, r) = (grid_cell(source)?, grid_cell(receiver)?);
        let (ca, cb): (Vec<f64>, Vec<f64>) = self
            .media
            .iter()
            .map(|m| {
                let eps = EPS0 * m.permittivity;
                let loss = m.conductivity * dt / (2.0 * eps);
                ((1.0 - loss) / (1.0 + loss), dt / eps / (1.0 + loss))
            })
            .unzip();
        let (mut ez, mut hx, mut hy) = (vec![0.0; nx * ny], vec![0.0; nx * ny], vec![0.0; nx * ny]);
        let ch = dt / (MU0 * h);
        let step = (window_s / dt).ceil() as usize;
        let chi = 2f64.sqrt() / frequency_hz;
        let zeta = std::f64::consts::PI.powi(2) * frequency_hz * frequency_hz;
        let mut output = Vec::with_capacity(step);
        let wall = |k: usize| {
            let v = C0 / self.media[k].permittivity.sqrt();
            (v * dt - h) / (v * dt + h)
        };
        for n in 0..step {
            output.push(ez[r]);
            for j in 0..ny - 1 {
                for i in 0..nx {
                    let k = j * nx + i;
                    hx[k] -= ch * (ez[k + nx] - ez[k]);
                }
            }
            for j in 0..ny {
                for i in 0..nx - 1 {
                    let k = j * nx + i;
                    hy[k] += ch * (ez[k + 1] - ez[k]);
                }
            }
            let old = ez.clone();
            for j in 1..ny - 1 {
                for i in 1..nx - 1 {
                    let k = j * nx + i;
                    let rot = (hy[k] - hy[k - 1]) / h - (hx[k] - hx[k - nx]) / h;
                    ez[k] = ca[k] * ez[k] + cb[k] * rot;
                }
            }
            let t = n as f64 * dt;
            let d = t - chi;
            let ricker = -((2.0 * zeta * d * d - 1.0) * (-zeta * d * d).exp());
            ez[s] -= cb[s] * ricker / (h * h);
            for i in 0..nx {
                let (low, high) = (i, (ny - 1) * nx + i);
                ez[low] = old[low + nx] + wall(low) * (ez[low + nx] - old[low]);
                ez[high] = old[high - nx] + wall(high) * (ez[high - nx] - old[high]);
            }
            for j in 0..ny {
                let (left, right) = (j * nx, j * nx + nx - 1);
                ez[left] = old[left + 1] + wall(left) * (ez[left + 1] - old[left]);
                ez[right] = old[right - 1] + wall(right) * (ez[right - 1] - old[right]);
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod common_tests {
    pub use super::*;

    pub const FILL: Medium = Medium {
        permittivity: 10.206,
        conductivity: 1.6701e-3,
    };

    pub fn empty_cylinder() -> Grid {
        let mut grid = Grid::new(2.0, 1.6, 0.005).unwrap();
        grid.rectangle(0.0, 0.0, 2.0, 1.3, FILL);
        grid.disk(1.0, 0.5, 0.15, AIR);
        grid
    }

    pub fn reference() -> (f64, Vec<Vec<f64>>) {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../lab/gprmax/empty_cylinder_ez.txt");
        let text = std::fs::read_to_string(path).expect("reference gprMax");
        let mut rows = text.lines();
        rows.next();
        let header: Vec<&str> = rows.next().unwrap().split_whitespace().collect();
        let step: f64 = header[2].parse().unwrap();
        let traces = rows
            .map(|l| l.split_whitespace().map(|v| v.parse().unwrap()).collect())
            .collect();
        (step, traces)
    }
}

#[cfg(test)]
mod tests {
    use super::common_tests::*;

    #[test]
    fn time_step_is_gprmax_one() {
        let dt = empty_cylinder().time_step_s();
        assert!((dt - 1.179_327_168_374_841_9e-11).abs() < 1e-20, "{dt}");
    }

    #[test]
    fn too_coarse_grid_is_rejected() {
        let mut grid = Grid::new(2.0, 1.6, 0.02).unwrap();
        grid.rectangle(0.0, 0.0, 2.0, 1.3, FILL);
        assert!(grid.trace((0.3, 1.35), (0.35, 1.35), 400e6, 5e-9).is_err());
    }

    pub fn correlation(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let (its, sb, sab) = (0..n).fold((0.0, 0.0, 0.0), |(x, y, z), k| {
            (x + a[k] * a[k], y + b[k] * b[k], z + a[k] * b[k])
        });
        sab / (its * sb).sqrt()
    }
}

#[cfg(test)]
mod comparison {
    use super::common_tests::*;
    use super::tests::correlation;

    fn gap_to_gprmax(traces: &[usize]) -> Vec<(f64, f64)> {
        let (step, reference) = reference();
        let grid = empty_cylinder();
        let under = (step / grid.time_step_s()).round() as usize;
        let trace = |k: usize| -> Vec<f64> {
            let x = 0.30 + 0.05 * k as f64;
            grid.trace((x, 1.35), (x + 0.05, 1.35), 400e6, 30e-9)
                .unwrap()
                .iter()
                .step_by(under)
                .copied()
                .collect()
        };
        let background = trace(0);
        let peak = |v: &[f64]| {
            (0..v.len())
                .max_by(|a, b| v[*a].abs().total_cmp(&v[*b].abs()))
                .unwrap() as f64
                * step
                * 1e9
        };
        traces
            .iter()
            .map(|k| {
                let we: Vec<f64> = trace(*k)
                    .iter()
                    .zip(&background)
                    .map(|(a, b)| a - b)
                    .collect();
                let them: Vec<f64> = reference[*k]
                    .iter()
                    .zip(&reference[0])
                    .map(|(a, b)| a - b)
                    .collect();
                (correlation(&we, &them), (peak(&we) - peak(&them)).abs())
            })
            .collect()
    }

    #[test]
    fn void_echo_directly_above_agrees_with_gprmax() {
        let [(r, gap)] = gap_to_gprmax(&[14])[..] else {
            unreachable!()
        };
        assert!(r > 0.97, "{r}");
        assert!(gap < 0.06, "{gap} ns");
    }

    #[test]
    #[ignore = "slow: run every night by the CI, or by check -SlowTests"]
    fn void_hyperbola_agrees_with_gprmax() {
        for (r, gap) in gap_to_gprmax(&[6, 10, 14, 18]) {
            assert!(r > 0.97, "{r}");
            assert!(gap < 0.06, "{gap} ns");
        }
    }
}
