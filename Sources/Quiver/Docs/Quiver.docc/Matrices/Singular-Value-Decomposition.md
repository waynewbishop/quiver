# Singular Value Decomposition

Factoring any rectangular matrix into directions and stretches, then using the factors for rank, approximation, and least squares.

## Overview

The **singular value decomposition** writes any `m × n` matrix `A` as `U · Σ · Vᵀ`. The columns of `V` are directions in the input space, the columns of `U` are directions in the output space, and the diagonal of `Σ` holds the **singular values**, which say how much `A` stretches along each pair of directions. Where Quiver's `eigenDecomposed()` requires a square, symmetric matrix, the singular value decomposition works on every matrix, square or not, and every matrix has one. See <doc:Eigenvalues-Primer> for the symmetric case it generalizes.

The factors answer several practical questions with one calculation: how many independent directions a matrix really has, what the closest simpler matrix is, and which vector best solves a system that has no exact answer. Quiver computes the decomposition with `singularValueDecomposed()` and builds `leastSquares(_:tolerance:)` on top of it.

### Decomposing a matrix

`singularValueDecomposed()` treats a `[[Double]]` as a matrix and returns a `SingularValueDecomposition`. A small square matrix shows the parts:

```swift
import Quiver

let matrix = [[3.0, 0.0],
              [4.0, 5.0]]

let svd = matrix.singularValueDecomposed()
print(svd)
// SingularValueDecomposition: 2 × 2 matrix, 2 singular values, converged in 2 sweeps

svd.singularValues  // ≈ [6.708, 2.236]
svd.rightSingularVectors  // ≈ [[0.707, 0.707], [0.707, -0.707]]
svd.leftSingularVectors  // ≈ [[0.316, 0.949], [0.949, -0.316]]
```

The decomposition is stored in its thin form, one vector per row, like `EigenDecomposition`. With `p = min(m, n)`, there are `p` singular values, sorted from largest to smallest and never negative. Row `k` of `rightSingularVectors` has `n` values, row `k` of `leftSingularVectors` has `m` values, and both pair with `singularValues[k]`. Each right singular vector is sign-fixed so its largest-magnitude element is positive, with its left partner flipped to match, so the same matrix always returns the same vectors.

> Note: Quiver uses the one-sided Jacobi method, which repeatedly rotates pairs of columns until they are orthogonal. It stops when every pair is orthogonal to within rounding, or after 60 sweeps. `converged` reports whether it finished, and `sweepsUsed` reports how many sweeps it took. An unconverged result is an approximation, so check `converged` before relying on it.

> Important: Entries must be finite. Before the sweeps, Quiver scales the matrix by a power of two so its largest entry sits near 1, and scales the singular values back afterward, so a matrix whose entries are all very large or all very small does not overflow or underflow inside the calculation. A matrix that mixes scales is a narrower case. A singular value smaller than about `10⁻¹⁵⁴` times the largest loses accuracy, and one smaller than about `10⁻¹⁶²` times the largest can come back as zero, with `converged` still `true`. For example, `[[1.0, 0.0], [0.0, 1e-200]]` returns `[1.0, 0.0]`. A ratio that large is far beyond what double precision can resolve for most purposes. `leastSquares(_:tolerance:)` decomposes the matrix internally but neither checks nor exposes the `converged` flag.

### Stretching along two directions

The factors describe what the matrix does to a vector. Each right singular vector is a direction that `A` sends to a left singular vector, stretched by the matching singular value. The first right vector, about `[0.707, 0.707]`, comes out as `6.708` times the first left vector:

```swift
import Quiver

let matrix = [[3.0, 0.0],
              [4.0, 5.0]]
let direction = [0.7071067811865475, 0.7071067811865475]

matrix.transform(direction)  // ≈ [2.121, 6.364] — that is, 6.708 × [0.316, 0.949]
```

Applied to every point on a unit circle, the matrix produces an ellipse with semi-axes of length `6.708` and `2.236`. The two numbers multiply to `6.708 × 2.236 = 15`, the determinant `3 × 5 − 0 × 4`. That is no coincidence: for a square matrix, the product of the singular values is always the absolute value of the determinant, the factor by which the matrix scales area in two dimensions and volume in higher ones.

![A unit circle with two perpendicular right singular vectors beside the ellipse the matrix [[3, 0], [4, 5]] produces, where the vectors land on the left singular vectors stretched to semi-axes of 6.708 and 2.236](diagram-svd-circle-to-ellipse) See <doc:Determinants-Primer> for that reading of the determinant.

### A matrix as a sum of layers

The same factors can be read as a sum of **rank-one layers**, `A = Σₖ σₖ · uₖ · vₖᵀ`, each an **outer product** of a left and a right singular vector, the matrix formed by multiplying each entry of one vector by each entry of the other, scaled by its singular value. The layers come ordered from the one that carries the most of the matrix to the one that carries the least. Four users rating three items:

```swift
import Quiver

let ratings = [[5.0, 4.0, 1.0],
               [4.0, 5.0, 2.0],
               [1.0, 2.0, 5.0],
               [2.0, 1.0, 4.0]]

let svd = ratings.singularValueDecomposed()
svd.singularValues  // ≈ [10.59, 4.90, 1.39]

let approximation = svd.reconstructed(rank: 2)
approximation[0]  // ≈ [4.57, 4.44, 0.97]
```

`reconstructed(rank:)` keeps the first layers and drops the rest. The result is the closest matrix of that rank to the original, measured by the sum of squared differences, and the error left over equals the sum of the squared singular values that were dropped. The squares of all three singular values add up to `138`, the sum of the squared ratings. Keeping one layer leaves an error of about `25.9`, the second and third values squared. Keeping two leaves `1.39² ≈ 1.93`, so two layers carry about 98.6% of the sum of squares.

![Heatmaps of the four by three ratings matrix, its rank 1 and rank 2 reconstructions with squared errors of 25.93 and 1.93, and the small differences rank 2 leaves out, above a bar splitting the total of 138 into squared singular values of 112.07, 24.00, and 1.93](diagram-svd-rank-one-layers)

The first layer's right singular vector, about `[0.61, 0.62, 0.50]`, weights every item positively, so the layer captures how much each user rates everything. The second, about `[−0.39, −0.31, 0.86]`, contrasts the first two items with the third, and its left vector puts the first two users on one side and the last two on the other. That split is the idea behind recommendation systems built on low-rank approximation: the dropped layer is treated as noise, and the kept layers predict how a user would rate items.

> Tip: Centering each column of an `m × n` data matrix and decomposing it connects directly to principal component analysis. The right singular vectors are directions in feature space, and they match the eigenvectors of the covariance matrix, the principal components. The squared singular values divided by `m − 1` equal the sample explained variances. See <doc:Principal-Component-Analysis>.

### Counting independent directions

The **rank** of a matrix is the number of independent directions its columns span. In exact arithmetic, when the rank is less than `min(m, n)`, at least one of the returned singular values is exactly zero. Dependent columns alone do not guarantee that: every 2 × 3 matrix has dependent columns, yet `[[1, 0, 1], [0, 1, 1]]` returns two positive singular values, about `1.732` and `1.0`, because its rank of 2 equals `min(2, 3)`. When a zero is expected, rounding leaves it tiny but positive instead, so `rank(tolerance:)` counts only the singular values above a cutoff:

```swift
import Quiver

// The third column is the sum of the first two.
let matrix = [[1.0, 2.0, 3.0],
              [4.0, 5.0, 9.0],
              [7.0, 8.0, 15.0]]

let svd = matrix.singularValueDecomposed()
svd.singularValues  // ≈ [21.76, 0.585, 5.5e-16]
svd.rank()  // 2
```

The third singular value is about `5.5 × 10⁻¹⁶`, the size of rounding error, so the rank is `2`. The default cutoff is `max(m, n) · ε · σ_max`, where `ε` is the machine epsilon: values below it cannot be told apart from rounding in the input. Passing a larger `tolerance` treats more of the small singular values as zero, which is useful when the data itself is noisy and near-dependence matters as much as exact dependence.

### Solving least squares

`solve(_:)` needs a square matrix with an exact answer. Measurements rarely provide one. A **design matrix** usually has more rows, the observations, than columns, the unknowns, and no vector satisfies every row at once. The **least-squares solution** is the vector `x` that brings `A · x` as close to `b` as possible, measured by the sum of squared differences. With a column of ones for the intercept, it is the line of best fit:

```swift
import Quiver

// Intercept column plus study hours, predicting exam score.
let design = [[1.0, 2.0],
              [1.0, 4.0],
              [1.0, 6.0],
              [1.0, 8.0]]
let scores = [65.0, 71.0, 80.0, 86.0]

let fit = design.leastSquares(scores)
print(fit)
// LeastSquaresSolution: 2 coefficients, full rank, residual sum of squares 1.800

fit.solution  // ≈ [57.5, 3.6]
```

The intercept is `57.5` and each study hour adds `3.6` points, the same coefficients `LinearRegression` reports for hours alone. The squared differences between the fitted and actual scores sum to `1.8`. `design.solve(scores)` returns `nil` here because `solve(_:)` requires a square matrix, and it returns `nil` for this design even when the right-hand side has an exact solution. See <doc:Linear-Regression> for the model built on the same idea.

### When columns are dependent

When two columns carry the same information, many different vectors reach the same smallest error. An ordinary fit then has no unique answer. `LinearRegression.fit` throws `MatrixError.singular` for twin feature columns, because the equations it solves have no inverse. `leastSquares(_:tolerance:)` drops the singular values at or below the tolerance. When the columns are exactly dependent, the result is the **minimum-norm solution**, the shortest of all the vectors that reach the same smallest error:

```swift
import Quiver

// The third column duplicates the second.
let design = [[1.0, 2.0, 2.0],
              [1.0, 4.0, 4.0],
              [1.0, 6.0, 6.0],
              [1.0, 8.0, 8.0]]
let scores = [65.0, 71.0, 80.0, 86.0]

let fit = design.leastSquares(scores)
print(fit)
// LeastSquaresSolution: 3 coefficients, rank 2 of 3, minimum-norm, residual sum of squares 1.800

fit.solution  // ≈ [57.5, 1.8, 1.8]
```

The slope of `3.6` is split evenly across the twin columns, and the residual is the same `1.8` as before. `rank` reports `2` and `isRankDeficient` is `true`, which flags that the individual coefficients are a choice among many equally good ones. Their sum is meaningful, but each value alone is not.

![The line of coefficient pairs that sum to 3.6, every one fitting the scores with a residual of 1.8, with the minimum-norm solution at 1.8 and 1.8 where a dashed segment from the origin meets the line at a right angle](diagram-svd-minimum-norm) Ridge regression handles the same problem differently, by adding a penalty that also shrinks the coefficients. See <doc:Ridge-Regression>.

Raising the tolerance past a small but nonzero singular value is a different operation. It solves a truncated problem, which gives stable coefficients but can increase the error on the original matrix. The Experiment at the end of this article shows that trade directly.

### Why the decomposition works on the matrix itself

A textbook route to least squares solves the **normal equations**, `AᵀA · x = Aᵀb`. Forming `AᵀA` squares every singular value, and with them the ratio of the largest to the smallest, the **condition number** that measures how close the matrix is to singular. A condition number of `10⁷` becomes `10¹⁴` after squaring, close to the limit of double precision. See <doc:Determinants-Primer> for the condition number and near dependence. Quiver's `conditionNumber` property computes a related 1-norm version for square matrices. The 6 × 6 **Hilbert matrix**, whose entry in row `i` and column `j` is `1 / (i + j + 1)`, is a standard test case:

```swift
import Quiver

var hilbert = [[Double]](repeating: [Double](repeating: 0.0, count: 6), count: 6)
for i in 0..<6 {
    for j in 0..<6 {
        hilbert[i][j] = 1.0 / Double(i + j + 1)
    }
}

let svd = hilbert.singularValueDecomposed()
svd.singularValues[0]  // ≈ 1.619
svd.singularValues[5]  // ≈ 1.0828e-7
```

The condition number is about `1.5 × 10⁷`, and the decomposition recovers the smallest value to about six significant digits. Decomposing `AᵀA` instead and taking the square root of its smallest value gives about `1.0840 × 10⁻⁷`, already wrong in the fourth significant digit. That is why `singularValueDecomposed()` rotates the columns of `A` directly, and why `leastSquares` solves through the decomposition rather than through `AᵀA`.

### Cost and limits

The rotations cost `O(m · n²)` per sweep for an `m × n` matrix with `m ≥ n`, and a matrix with more columns than rows is handled by decomposing its transpose. When some singular values are exactly zero, extra work after the sweeps completes the orthonormal singular vectors. The method suits small and medium matrices, such as a design matrix or a small ratings table, and it has not been benchmarked on large ones. Factorizations at production scale, such as a full user-by-item matrix, call for an iterative method that computes only the top few singular values. The result is also only as precise as its input: singular values near the tolerance are as much a property of measurement noise as of the matrix, so a rank or a minimum-norm solution near that boundary deserves a check with a different `tolerance`.

> Experiment: **The Quiver Notebook** is the right place to see why the tolerance matters. Add a third column to the study-hours design that records half-hours, `[4.0, 8.0, 12.0, 16.0]`, and run `leastSquares`: the rank drops to 2 and the slope splits into `0.72` and `1.44`. Change `12.0` to `12.001`, a rounding slip, and the columns become technically independent: the coefficients jump to about `−2568` and `1286`, with a residual of `0.643`. Pass `tolerance: 0.01` and the coefficients settle near `0.72` and `1.44` again, but the residual rises to `1.797`: stability bought with error. See <doc:Quiver-Notebook>.

## Topics

### Decomposing

- ``Swift/Array/singularValueDecomposed()``
- ``SingularValueDecomposition``
- ``SingularValueDecomposition/rank(tolerance:)``
- ``SingularValueDecomposition/reconstructed(rank:)``

### Solving

- ``Swift/Array/leastSquares(_:tolerance:)``
- ``LeastSquaresSolution``
