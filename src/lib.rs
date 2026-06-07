//! # gradient-descent
//!
//! Numerical optimization library with gradient descent variants and line search.
//!
//! ## Example
//!
//! ```
//! use gradient_descent::{OptimizableFunction, GradientDescent};
//!
//! struct Quadratic;
//! impl OptimizableFunction for Quadratic {
//!     fn evaluate(&self, x: &[f64]) -> f64 {
//!         x.iter().map(|xi| xi * xi).sum()
//!     }
//!     fn gradient(&self, x: &[f64]) -> Vec<f64> {
//!         x.iter().map(|xi| 2.0 * xi).collect()
//!     }
//! }
//!
//! let f = Quadratic;
//! let mut gd = GradientDescent::new(0.1);
//! let mut x = vec![5.0, 3.0];
//! for _ in 0..100 {
//!     x = gd.step(&f, &x);
//! }
//! assert!(f.evaluate(&x) < 0.01);
//! ```

/// Trait for functions that can be optimized.
///
/// Implement this trait to define an objective function with its gradient.
pub trait OptimizableFunction {
    /// Evaluate the function at point x.
    fn evaluate(&self, x: &[f64]) -> f64;

    /// Compute the gradient at point x.
    fn gradient(&self, x: &[f64]) -> Vec<f64>;

    /// Compute the gradient norm (L2) at point x.
    fn gradient_norm(&self, x: &[f64]) -> f64 {
        self.gradient(x).iter().map(|gi| gi * gi).sum::<f64>().sqrt()
    }
}

/// Vanilla gradient descent optimizer.
///
/// Updates: x ← x - η·∇f(x)
#[derive(Debug, Clone)]
pub struct GradientDescent {
    learning_rate: f64,
}

impl GradientDescent {
    /// Create a new gradient descent optimizer with learning rate η.
    pub fn new(learning_rate: f64) -> Self {
        assert!(learning_rate > 0.0, "learning rate must be positive");
        Self { learning_rate }
    }

    /// Perform one optimization step and return the updated point.
    pub fn step(&self, f: &dyn OptimizableFunction, x: &[f64]) -> Vec<f64> {
        let grad = f.gradient(x);
        x.iter().zip(grad.iter())
            .map(|(xi, gi)| xi - self.learning_rate * gi)
            .collect()
    }

    /// Get the learning rate.
    pub fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    /// Run gradient descent for `n_iters` iterations, returning the final point.
    pub fn optimize(&self, f: &dyn OptimizableFunction, start: &[f64], n_iters: usize) -> Vec<f64> {
        let mut x = start.to_vec();
        for _ in 0..n_iters {
            x = self.step(f, &x);
        }
        x
    }
}

/// Gradient descent with momentum.
///
/// Accumulates a velocity vector:
/// - v ← β·v + ∇f(x)
/// - x ← x - η·v
#[derive(Debug, Clone)]
pub struct Momentum {
    learning_rate: f64,
    beta: f64,
    velocity: Vec<f64>,
}

impl Momentum {
    /// Create a new momentum optimizer with learning rate η and momentum coefficient β.
    pub fn new(learning_rate: f64, beta: f64) -> Self {
        assert!(learning_rate > 0.0);
        assert!((0.0..1.0).contains(&beta));
        Self { learning_rate, beta, velocity: Vec::new() }
    }

    /// Perform one step with momentum.
    pub fn step(&mut self, f: &dyn OptimizableFunction, x: &[f64]) -> Vec<f64> {
        let grad = f.gradient(x);
        if self.velocity.is_empty() {
            self.velocity = vec![0.0; x.len()];
        }
        self.velocity = self.velocity.iter().zip(grad.iter())
            .map(|(vi, gi)| self.beta * vi + gi)
            .collect();

        x.iter().zip(self.velocity.iter())
            .map(|(xi, vi)| xi - self.learning_rate * vi)
            .collect()
    }

    /// Run momentum optimization for `n_iters` iterations.
    pub fn optimize(&mut self, f: &dyn OptimizableFunction, start: &[f64], n_iters: usize) -> Vec<f64> {
        let mut x = start.to_vec();
        for _ in 0..n_iters {
            x = self.step(f, &x);
        }
        x
    }

    /// Get the current velocity vector.
    pub fn velocity(&self) -> &[f64] {
        &self.velocity
    }
}

/// Adam optimizer (Adaptive Moment Estimation).
///
/// Maintains exponentially moving averages of the gradient (m) and squared gradient (v):
/// - m ← β₁·m + (1-β₁)·g
/// - v ← β₂·v + (1-β₂)·g²
/// - m̂ = m / (1-β₁ᵗ)  (bias correction)
/// - v̂ = v / (1-β₂ᵗ)  (bias correction)
/// - x ← x - η·m̂ / (√v̂ + ε)
#[derive(Debug, Clone)]
pub struct Adam {
    learning_rate: f64,
    beta1: f64,
    beta2: f64,
    epsilon: f64,
    m: Vec<f64>,
    v: Vec<f64>,
    t: u64,
}

impl Adam {
    /// Create a new Adam optimizer.
    ///
    /// Default parameters: β₁=0.9, β₂=0.999, ε=1e-8 are recommended.
    pub fn new(learning_rate: f64, beta1: f64, beta2: f64, epsilon: f64) -> Self {
        assert!(learning_rate > 0.0);
        assert!((0.0..1.0).contains(&beta1));
        assert!((0.0..1.0).contains(&beta2));
        assert!(epsilon > 0.0);
        Self { learning_rate, beta1, beta2, epsilon, m: Vec::new(), v: Vec::new(), t: 0 }
    }

    /// Create Adam with recommended default parameters.
    pub fn default_params(learning_rate: f64) -> Self {
        Self::new(learning_rate, 0.9, 0.999, 1e-8)
    }

    /// Perform one Adam step.
    pub fn step(&mut self, f: &dyn OptimizableFunction, x: &[f64]) -> Vec<f64> {
        let grad = f.gradient(x);
        self.t += 1;

        if self.m.is_empty() {
            self.m = vec![0.0; x.len()];
            self.v = vec![0.0; x.len()];
        }

        for (i, g) in grad.iter().enumerate() {
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g;
        }

        let bias_correction1 = 1.0 - self.beta1.powi(self.t as i32);
        let bias_correction2 = 1.0 - self.beta2.powi(self.t as i32);

        let mut result = x.to_vec();
        for (i, r) in result.iter_mut().enumerate() {
            let m_hat = self.m[i] / bias_correction1;
            let v_hat = self.v[i] / bias_correction2;
            *r -= self.learning_rate * m_hat / (v_hat.sqrt() + self.epsilon);
        }
        result
    }

    /// Run Adam optimization for `n_iters` iterations.
    pub fn optimize(&mut self, f: &dyn OptimizableFunction, start: &[f64], n_iters: usize) -> Vec<f64> {
        let mut x = start.to_vec();
        for _ in 0..n_iters {
            x = self.step(f, &x);
        }
        x
    }

    /// Get the iteration count.
    pub fn iteration(&self) -> u64 {
        self.t
    }
}

/// Backtracking line search for step size selection.
///
/// Given a descent direction d, finds a step size α satisfying the
/// Armijo condition: f(x + α·d) ≤ f(x) + c·α·∇f(x)ᵀd
#[derive(Debug, Clone)]
pub struct LineSearch {
    /// Armijo condition constant (typically 0.3-0.5).
    c: f64,
    /// Step size reduction factor (typically 0.5-0.8).
    rho: f64,
    /// Maximum step size.
    max_alpha: f64,
    /// Maximum number of iterations.
    max_iters: usize,
}

impl LineSearch {
    /// Create a new line search with Armijo constant c and reduction factor rho.
    pub fn new(c: f64, rho: f64, max_alpha: f64) -> Self {
        assert!(c > 0.0 && c < 1.0, "c must be in (0, 1)");
        assert!(rho > 0.0 && rho < 1.0, "rho must be in (0, 1)");
        assert!(max_alpha > 0.0);
        Self { c, rho, max_alpha, max_iters: 100 }
    }

    /// Create with default parameters (c=0.3, rho=0.5, max_α=1.0).
    pub fn default_params() -> Self {
        Self::new(0.3, 0.5, 1.0)
    }

    /// Perform backtracking line search along the negative gradient direction.
    ///
    /// Returns the step size α that satisfies the Armijo condition.
    pub fn search(&self, f: &dyn OptimizableFunction, x: &[f64]) -> f64 {
        let grad = f.gradient(x);
        // Direction is negative gradient
        let direction: Vec<f64> = grad.iter().map(|g| -g).collect();
        let slope: f64 = grad.iter().zip(direction.iter()).map(|(g, d)| g * d).sum();
        
        if slope >= 0.0 {
            // Not a descent direction
            return 0.0;
        }

        let f_x = f.evaluate(x);
        let mut alpha = self.max_alpha;

        for _ in 0..self.max_iters {
            let x_new: Vec<f64> = x.iter().zip(direction.iter())
                .map(|(xi, di)| xi + alpha * di)
                .collect();
            let f_new = f.evaluate(&x_new);

            if f_new <= f_x + self.c * alpha * slope {
                return alpha;
            }
            alpha *= self.rho;
        }
        alpha
    }

    /// Perform a full step using line search to find the optimal step size.
    pub fn step(&self, f: &dyn OptimizableFunction, x: &[f64]) -> Vec<f64> {
        let grad = f.gradient(x);
        let alpha = self.search(f, x);
        x.iter().zip(grad.iter())
            .map(|(xi, gi)| xi - alpha * gi)
            .collect()
    }
}

// --- Built-in test functions ---

/// Rosenbrock function: f(x,y) = (1-x)² + 100(y-x²)²
/// Minimum at (1, 1) with f = 0.
pub struct Rosenbrock;

impl OptimizableFunction for Rosenbrock {
    fn evaluate(&self, x: &[f64]) -> f64 {
        let (a, b) = (x[0], x[1]);
        (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2)
    }
    fn gradient(&self, x: &[f64]) -> Vec<f64> {
        let (a, b) = (x[0], x[1]);
        let da = -2.0 * (1.0 - a) - 400.0 * a * (b - a * a);
        let db = 200.0 * (b - a * a);
        vec![da, db]
    }
}

/// Quadratic function: f(x) = Σ xᵢ²
/// Minimum at origin with f = 0.
pub struct Quadratic;

impl OptimizableFunction for Quadratic {
    fn evaluate(&self, x: &[f64]) -> f64 {
        x.iter().map(|xi| xi * xi).sum()
    }
    fn gradient(&self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|xi| 2.0 * xi).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quadratic_evaluate() {
        let f = Quadratic;
        assert!((f.evaluate(&[3.0, 4.0]) - 25.0).abs() < 1e-10);
    }

    #[test]
    fn test_quadratic_gradient() {
        let f = Quadratic;
        let grad = f.gradient(&[1.0, 2.0, 3.0]);
        assert_eq!(grad, vec![2.0, 4.0, 6.0]);
    }

    #[test]
    fn test_gradient_norm() {
        let f = Quadratic;
        let norm = f.gradient_norm(&[3.0, 4.0]);
        assert!((norm - 10.0).abs() < 1e-10);
    }

    #[test]
    fn test_vanilla_gd_converges() {
        let f = Quadratic;
        let gd = GradientDescent::new(0.1);
        let result = gd.optimize(&f, &[5.0, 3.0], 200);
        assert!(f.evaluate(&result) < 0.01);
    }

    #[test]
    fn test_vanilla_gd_single_step() {
        let f = Quadratic;
        let gd = GradientDescent::new(0.1);
        let x = gd.step(&f, &[1.0]);
        assert!((x[0] - 0.8).abs() < 1e-10);
    }

    #[test]
    fn test_momentum_converges() {
        let f = Quadratic;
        let mut mom = Momentum::new(0.1, 0.9);
        let result = mom.optimize(&f, &[5.0, 3.0], 200);
        assert!(f.evaluate(&result) < 0.01);
    }

    #[test]
    fn test_momentum_velocity() {
        let f = Quadratic;
        let mut mom = Momentum::new(0.1, 0.9);
        let _ = mom.step(&f, &[1.0]);
        assert!(mom.velocity()[0].abs() > 0.0);
    }

    #[test]
    fn test_adam_converges() {
        let f = Quadratic;
        let mut adam = Adam::default_params(0.1);
        let result = adam.optimize(&f, &[5.0, 3.0], 500);
        assert!(f.evaluate(&result) < 0.01);
    }

    #[test]
    fn test_adam_iteration_count() {
        let f = Quadratic;
        let mut adam = Adam::default_params(0.1);
        assert_eq!(adam.iteration(), 0);
        adam.step(&f, &[1.0]);
        assert_eq!(adam.iteration(), 1);
    }

    #[test]
    fn test_line_search_finds_step() {
        let f = Quadratic;
        let ls = LineSearch::default_params();
        let alpha = ls.search(&f, &[5.0]);
        assert!(alpha > 0.0);
    }

    #[test]
    fn test_line_search_step_reduces_value() {
        let f = Quadratic;
        let ls = LineSearch::default_params();
        let start = vec![5.0, 3.0];
        let f_start = f.evaluate(&start);
        let x_new = ls.step(&f, &start);
        assert!(f.evaluate(&x_new) < f_start);
    }

    #[test]
    fn test_rosenbrock_gradient() {
        let f = Rosenbrock;
        let grad = f.gradient(&[1.0, 1.0]);
        assert!(grad[0].abs() < 1e-10);
        assert!(grad[1].abs() < 1e-10);
    }

    #[test]
    fn test_rosenbrock_adam_converges() {
        let f = Rosenbrock;
        let mut adam = Adam::default_params(0.01);
        let result = adam.optimize(&f, &[0.0, 0.0], 10000);
        assert!(f.evaluate(&result) < 0.1);
    }
}
