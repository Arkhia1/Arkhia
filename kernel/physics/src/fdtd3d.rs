use base::error::GprError;

use crate::fdtd2d::{Medium, AIR};

const C0: f64 = 299_792_458.0;
const MU0: f64 = 1.256_637_062_12e-6;
const EPS0: f64 = 8.854_187_812_8e-12;

#[derive(Debug, Clone)]
pub struct Grid3 {
    nx: usize,
    ny: usize,
    nz: usize,
    step_m: f64,
    media: Vec<Medium>,
    edges: [Vec<Medium>; 3],
}

fn round_to(value: f64) -> isize {
    (value - 0.5).ceil() as isize
}

impl Grid3 {
    pub fn new(lx: f64, ly: f64, lz: f64, step_m: f64) -> Result<Self, GprError> {
        base::error::check_strictly_positive("step_m", step_m)?;
        let n = |l: f64| (l / step_m).round() as usize;
        let (nx, ny, nz) = (n(lx), n(ly), n(lz));
        if nx < 3 || ny < 3 || nz < 3 {
            return Err(GprError::MalformedFile("FDTD grid too small".to_string()));
        }
        Ok(Grid3 {
            nx,
            ny,
            nz,
            step_m,
            media: vec![AIR; nx * ny * nz],
            edges: std::array::from_fn(|_| vec![AIR; nx * ny * nz]),
        })
    }

    fn fill_in(&mut self, medium: Medium, inside: impl Fn(f64, f64, f64) -> bool) {
        let h = self.step_m;
        for k in 0..self.nz {
            for j in 0..self.ny {
                for i in 0..self.nx {
                    let (x, y, z) = (
                        (i as f64 + 0.5) * h,
                        (j as f64 + 0.5) * h,
                        (k as f64 + 0.5) * h,
                    );
                    if inside(x, y, z) {
                        self.media[(k * self.ny + j) * self.nx + i] = medium;
                        for (axis, (da, db)) in [(1, 2), (0, 2), (0, 1)].into_iter().enumerate() {
                            for (pa, pb) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                                let mut index = [i, j, k];
                                index[da] += pa;
                                index[db] += pb;
                                if index[0] < self.nx && index[1] < self.ny && index[2] < self.nz {
                                    let c = (index[2] * self.ny + index[1]) * self.nx + index[0];
                                    self.edges[axis][c] = medium;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn paved(&mut self, start: [f64; 3], end: [f64; 3], medium: Medium) {
        self.fill_in(medium, |x, y, z| {
            (start[0]..=end[0]).contains(&x)
                && (start[1]..=end[1]).contains(&y)
                && (start[2]..=end[2]).contains(&z)
        });
    }

    pub fn ball(&mut self, center: [f64; 3], radius_m: f64, medium: Medium) {
        let h = self.step_m;
        let center = center.map(|c| round_to(c / h) as f64 * h);
        self.fill_in(medium, |x, y, z| {
            let (a, b, c) = (x - center[0], y - center[1], z - center[2]);
            a * a + b * b + c * c <= radius_m * radius_m
        });
    }

    pub fn time_step_s(&self) -> f64 {
        self.step_m / (C0 * 3f64.sqrt())
    }

    pub fn trace(
        &self,
        source: [f64; 3],
        receiver: [f64; 3],
        frequency_hz: f64,
        window_s: f64,
    ) -> Result<Vec<f64>, GprError> {
        let slowest = self
            .media
            .iter()
            .map(|m| m.permittivity)
            .fold(1.0, f64::max)
            .sqrt();
        if self.step_m > C0 / slowest / (2.0 * frequency_hz) / 10.0 {
            return Err(GprError::out_of_domain(
                "FDTD grid step",
                self.step_m,
                "at most a tenth of the shortest wavelength (numerical dispersion)",
            ));
        }
        let (nx, ny, nz, h) = (self.nx, self.ny, self.nz, self.step_m);
        let (sj, sk) = (nx, nx * ny);
        let dt = self.time_step_s();
        let grid_cell = |p: [f64; 3]| -> Result<usize, GprError> {
            let (i, j, k) = (round_to(p[0] / h), round_to(p[1] / h), round_to(p[2] / h));
            if i <= 0
                || j <= 0
                || k <= 0
                || i >= nx as isize - 1
                || j >= ny as isize - 1
                || k >= nz as isize - 1
            {
                return Err(GprError::MalformedFile(
                    "point outside the FDTD grid".to_string(),
                ));
            }
            Ok(k as usize * sk + j as usize * sj + i as usize)
        };
        let (s, r) = (grid_cell(source)?, grid_cell(receiver)?);
        let coefficients = |edges: &[Medium]| -> (Vec<f64>, Vec<f64>) {
            edges
                .iter()
                .map(|m| {
                    let eps = EPS0 * m.permittivity;
                    let loss = m.conductivity * dt / (2.0 * eps);
                    ((1.0 - loss) / (1.0 + loss), dt / eps / (1.0 + loss) / h)
                })
                .unzip()
        };
        let [(cax, cbx), (cay, cby), (caz, cbz)] =
            [0, 1, 2].map(|axis| coefficients(&self.edges[axis]));
        let walls: [Vec<f64>; 3] = [0, 1, 2].map(|axis| {
            self.edges[axis]
                .iter()
                .map(|m| {
                    let v = C0 / m.permittivity.sqrt();
                    (v * dt - h) / (v * dt + h)
                })
                .collect()
        });
        let size = nx * ny * nz;
        let (mut ex, mut ey, mut ez) = (vec![0.0; size], vec![0.0; size], vec![0.0; size]);
        let (mut hx, mut hy, mut hz) = (vec![0.0; size], vec![0.0; size], vec![0.0; size]);
        let ch = dt / (MU0 * h);
        let step = (window_s / dt).ceil() as usize;
        let chi = 2f64.sqrt() / frequency_hz;
        let zeta = std::f64::consts::PI.powi(2) * frequency_hz * frequency_hz;
        let mut output = Vec::with_capacity(step);

        for n in 0..step {
            output.push(ex[r]);
            for k in 0..nz - 1 {
                for j in 0..ny - 1 {
                    for i in 0..nx - 1 {
                        let c = k * sk + j * sj + i;
                        hx[c] -= ch * ((ez[c + sj] - ez[c]) - (ey[c + sk] - ey[c]));
                        hy[c] -= ch * ((ex[c + sk] - ex[c]) - (ez[c + 1] - ez[c]));
                        hz[c] -= ch * ((ey[c + 1] - ey[c]) - (ex[c + sj] - ex[c]));
                    }
                }
            }
            let olds = [ex.clone(), ey.clone(), ez.clone()];
            for k in 1..nz - 1 {
                for j in 1..ny - 1 {
                    for i in 0..nx - 1 {
                        let c = k * sk + j * sj + i;
                        ex[c] =
                            cax[c] * ex[c] + cbx[c] * ((hz[c] - hz[c - sj]) - (hy[c] - hy[c - sk]));
                    }
                }
            }
            for k in 1..nz - 1 {
                for j in 0..ny - 1 {
                    for i in 1..nx - 1 {
                        let c = k * sk + j * sj + i;
                        ey[c] =
                            cay[c] * ey[c] + cby[c] * ((hx[c] - hx[c - sk]) - (hz[c] - hz[c - 1]));
                    }
                }
            }
            for k in 0..nz - 1 {
                for j in 1..ny - 1 {
                    for i in 1..nx - 1 {
                        let c = k * sk + j * sj + i;
                        ez[c] =
                            caz[c] * ez[c] + cbz[c] * ((hy[c] - hy[c - 1]) - (hx[c] - hx[c - sj]));
                    }
                }
            }
            let t = n as f64 * dt;
            let d = t - chi;
            let ricker = -((2.0 * zeta * d * d - 1.0) * (-zeta * d * d).exp());
            ex[s] -= cbx[s] * ricker / h;

            let edge =
                |field: &mut Vec<f64>, old: &[f64], wall: &[f64], c: usize, neighbor: usize| {
                    field[c] = old[neighbor] + wall[c] * (field[neighbor] - old[c]);
                };
            for a in 0..nz {
                for b in 0..ny {
                    let (g, d) = (a * sk + b * sj, a * sk + b * sj + nx - 1);
                    edge(&mut ey, &olds[1], &walls[1], g, g + 1);
                    edge(&mut ez, &olds[2], &walls[2], g, g + 1);
                    edge(&mut ey, &olds[1], &walls[1], d, d - 1);
                    edge(&mut ez, &olds[2], &walls[2], d, d - 1);
                }
            }
            for a in 0..nz {
                for b in 0..nx {
                    let (g, d) = (a * sk + b, a * sk + (ny - 1) * sj + b);
                    edge(&mut ex, &olds[0], &walls[0], g, g + sj);
                    edge(&mut ez, &olds[2], &walls[2], g, g + sj);
                    edge(&mut ex, &olds[0], &walls[0], d, d - sj);
                    edge(&mut ez, &olds[2], &walls[2], d, d - sj);
                }
            }
            for a in 0..ny {
                for b in 0..nx {
                    let (g, d) = (a * sj + b, (nz - 1) * sk + a * sj + b);
                    edge(&mut ex, &olds[0], &walls[0], g, g + sk);
                    edge(&mut ey, &olds[1], &walls[1], g, g + sk);
                    edge(&mut ex, &olds[0], &walls[0], d, d - sk);
                    edge(&mut ey, &olds[1], &walls[1], d, d - sk);
                }
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) const FILL: Medium = Medium {
        permittivity: 10.206,
        conductivity: 1.6701e-3,
    };

    #[test]
    fn time_step_is_gprmax_one() {
        let dt = Grid3::new(0.1, 0.1, 0.1, 0.01).unwrap().time_step_s();
        assert!((dt - 1.925_833_201_546_470_4e-11).abs() < 1e-24, "{dt}");
    }

    #[test]
    fn too_coarse_grid_is_rejected() {
        let mut grid = Grid3::new(0.4, 0.4, 0.4, 0.02).unwrap();
        grid.paved([0.0; 3], [0.4, 0.4, 0.3], FILL);
        assert!(grid
            .trace([0.2, 0.2, 0.35], [0.22, 0.2, 0.35], 400e6, 2e-9)
            .is_err());
    }

    pub(super) fn peak(trace: &[f64], dt: f64) -> f64 {
        (0..trace.len())
            .max_by(|a, b| trace[*a].abs().total_cmp(&trace[*b].abs()))
            .unwrap() as f64
            * dt
    }

    #[test]
    #[ignore = "slow: run every night by the CI, or by check -SlowTests"]
    fn in_vacuum_the_wave_travels_at_light_speed() {
        let grid = Grid3::new(1.0, 1.2, 1.0, 0.01).unwrap();
        let dt = grid.time_step_s();
        let a = grid
            .trace([0.5, 0.15, 0.5], [0.5, 0.65, 0.5], 400e6, 8e-9)
            .unwrap();
        let b = grid
            .trace([0.5, 0.15, 0.5], [0.5, 1.05, 0.5], 400e6, 8e-9)
            .unwrap();
        let product = |l: usize| (0..a.len() - l).map(|t| a[t] * b[t + l]).sum::<f64>();
        let delay = (0..a.len() / 2)
            .max_by(|u, v| product(*u).total_cmp(&product(*v)))
            .unwrap() as f64
            * dt;
        assert!(
            (delay - 0.40 / C0).abs() < 2.0 * dt,
            "{delay} s versus {} s",
            0.40 / C0
        );
    }
}

#[cfg(test)]
mod comparison {
    use super::tests::{peak, FILL};
    use super::*;

    fn case(with_the_ball: bool) -> Vec<f64> {
        let mut grid = Grid3::new(1.0, 1.0, 0.8, 0.01).unwrap();
        grid.paved([0.0; 3], [1.0, 1.0, 0.5], FILL);
        if with_the_ball {
            grid.ball([0.5, 0.5, 0.25], 0.10, AIR);
        }
        grid.trace([0.48, 0.5, 0.55], [0.52, 0.5, 0.55], 400e6, 20e-9)
            .unwrap()
    }

    fn reference() -> (f64, Vec<Vec<f64>>) {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../lab/gprmax/empty_ball_ex.txt");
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

    fn correlation(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let (its, sb, sab) = (0..n).fold((0.0, 0.0, 0.0), |(x, y, z), k| {
            (x + a[k] * a[k], y + b[k] * b[k], z + a[k] * b[k])
        });
        sab / (its * sb).sqrt()
    }

    #[test]
    #[ignore = "slow: run every night by the CI, or by check -SlowTests"]
    fn empty_ball_echo_agrees_with_gprmax() {
        let (step, them) = reference();
        let (background, ball) = (case(false), case(true));
        let we: Vec<f64> = ball.iter().zip(&background).map(|(a, b)| a - b).collect();
        let them: Vec<f64> = them[1].iter().zip(&them[0]).map(|(a, b)| a - b).collect();
        let r = correlation(&we, &them);
        let gap = (peak(&we, step) - peak(&them, step)).abs();
        let amplitude = we.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
            / them.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        eprintln!(
            "correlation {r:.3}, peak gap {:.3} ns, amplitude ratio {amplitude:.3}",
            gap * 1e9
        );
        assert!(r > 0.95, "{r}");
        assert!(gap < 0.1e-9, "{gap} s");
        assert!((amplitude - 1.0).abs() < 0.1, "{amplitude}");
    }
}
