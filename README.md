# gradient-descent

A Rust library for **numerical optimization** with gradient descent variants and backtracking line search.

[![crates.io](https://img.shields.io/crates/v/gradient-descent.svg)](https://crates.io/crates/gradient-descent)
[![Documentation](https://docs.rs/gradient-descent/badge.svg)](https://docs.rs/gradient-descent)
[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## Overview

Gradient descent is the workhorse of modern optimization, from machine learning to engineering design. This library provides clean, composable implementations of the most important gradient-based optimization algorithms:

- **Gradient Descent** — Vanilla steepest descent
- **Momentum** — Accelerated gradient descent with velocity
- **Adam** — Adaptive Moment Estimation (the industry standard)
- **Line Search** — Backtracking Armijo line search for automatic step size

All algorithms work with the `OptimizableFunction` trait — implement `evaluate` and `gradient` and you're ready to optimize.

## Installation

```toml
[dependencies]
gradient-descent = "0.1.0"
```

## Quick Start

### Define Your Objective Function

```rust
use gradient_descent::OptimizableFunction;

struct MyFunction;
impl OptimizableFunction for MyFunction {
    fn evaluate(&self, x: &[f64]) -> f64 {
        x.iter().map(|xi| xi * xi).sum() // Simple quadratic
    }
    fn gradient(&self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|xi| 2.0 * xi).collect()
    }
}
```

### Optimize with Vanilla GD

```rust
use gradient_descent::{OptimizableFunction, GradientDescent};

let f = MyFunction;
let gd = GradientDescent::new(0.1);
let result = gd.optimize(&f, &[5.0, 3.0], 200);
println!("Minimum at: {:?}", result);
```

### Optimize with Adam

```rust
use gradient_descent::Adam;

let f = MyFunction;
let mut adam = Adam::default_params(0.1);
let result = adam.optimize(&f, &[5.0, 3.0], 500);
```

### Use Line Search for Automatic Step Size

```rust
use gradient_descent::LineSearch;

let f = MyFunction;
let ls = LineSearch::default_params();
let x = vec![5.0, 3.0];
let step_size = ls.search(&f, &x);
println!("Optimal step size: {}", step_size);
```

## Algorithms

### Gradient Descent

The simplest optimizer. Updates parameters in the direction of steepest descent:

```
x ← x - η·∇f(x)
```

**When to use:** Well-conditioned convex problems, simple baselines.

### Momentum

Adds a velocity term that accumulates gradient history, helping to smooth oscillations and accelerate convergence:

```
v ← β·v + ∇f(x)
x ← x - η·v
```

**When to use:** Problems with ill-conditioned Hessians, ravines in the loss surface.

### Adam

The most popular optimizer in deep learning. Maintains adaptive learning rates for each parameter using first and second moment estimates:

```
m ← β₁·m + (1-β₁)·g         (first moment)
v ← β₂·v + (1-β₂)·g²        (second moment)
x ← x - η·m̂/(√v̂ + ε)        (bias-corrected update)
```

**Default parameters:** β₁=0.9, β₂=0.999, ε=1e-8

**When to use:** Almost everything. Adam is a strong default choice.

### Backtracking Line Search

Automatically finds a good step size using the Armijo (sufficient decrease) condition:

```
f(x + α·d) ≤ f(x) + c·α·∇f(x)ᵀd
```

Starting from a large step size, it shrinks by factor ρ until the condition is met.

**When to use:** When you don't know a good learning rate, or want robust convergence.

## Built-in Test Functions

| Function | Formula | Minimum |
|----------|---------|---------|
| `Quadratic` | Σ xᵢ² | Origin (0, 0, ...) |
| `Rosenbrock` | (1-x)² + 100(y-x²)² | (1, 1) |

## API Reference

| Type | Description |
|------|-------------|
| `OptimizableFunction` | Trait: evaluate + gradient |
| `GradientDescent` | Vanilla GD with fixed learning rate |
| `Momentum` | GD with velocity term |
| `Adam` | Adaptive moment estimation |
| `LineSearch` | Backtracking Armijo line search |
| `Rosenbrock` | Built-in test function |
| `Quadratic` | Built-in test function |

## Design Principles

- **Zero dependencies** — Pure Rust, no external crates
- **Trait-based** — Implement `OptimizableFunction` for any custom objective
- **Composable** — Mix optimizers with different line search strategies
- **Tested** — Each optimizer converges on standard test functions

## Performance

All operations are O(n) per step where n is the dimensionality. Adam requires ~2x the memory of vanilla GD for the moment estimates. Line search adds O(k) evaluations per step where k is the number of backtracking iterations.

## Applications

- **Machine learning** — Training linear models, neural networks
- **Parameter estimation** — Maximum likelihood, least squares
- **Engineering** — Shape optimization, control tuning
- **Finance** — Portfolio optimization, risk minimization

## License

MIT License — see [LICENSE](LICENSE) for details.

## Contributing

Contributions welcome! Please open an issue or PR at [GitHub](https://github.com/SuperInstance/gradient-descent).
