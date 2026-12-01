# Singular Value Decomposition

Factoring any rectangular matrix into directions and stretches, then using the factors for rank, approximation, and least squares.

## Overview

A matrix transforms vectors. **Singular value decomposition (SVD)** describes that transformation. It finds a set of perpendicular input directions and tells you how much the matrix stretches or shrinks each one and where it sends it. The stretch factors are called **singular values**. A singular value of zero means the matrix collapses that direction.

Take a matrix that triples the horizontal coordinate and leaves the vertical coordinate alone. You can see both effects by transforming a unit vector along each axis.

```swift
import Quiver

let matrix = [[3.0, 0.0],
              [0.0, 1.0]]

print(matrix.transform([1.0, 0.0]))  // [3.0, 0.0]
print(matrix.transform([0.0, 1.0]))  // [0.0, 1.0]

let svd = matrix.singularValueDecomposed()
print(svd.singularValues)            // [3.0, 1.0]
```

Here, the two directions line up with the horizontal and vertical axes, so you can read the stretch factors straight from the matrix. For a general matrix, those directions can be tilted. SVD finds them for you.

In matrix notation, SVD writes `A = U · Σ · Vᵀ`. The columns of `V` give the input directions, the columns of `U` give the corresponding output directions, and the diagonal of `Σ` holds the stretch factors. The same decomposition works for square and rectangular matrices. See <doc:Eigenvalues-Primer> for Quiver's eigenvalue decomposition of square, symmetric matrices.

In Quiver, you can use `rank(tolerance:)` to count how many singular values exceed a chosen cutoff, or `reconstructed(rank:)` to build the closest approximation at a chosen rank. Quiver also uses SVD inside `leastSquares(_:tolerance:)` to find a best fit when a system has no exact solution.

### Stretching along two directions

The first example stretches along the horizontal and vertical axes. When a matrix mixes coordinates, the directions it stretches can be tilted. Quiver's `rightSingularVectors` tell you where to start, `leftSingularVectors` tell you where you end up, and `singularValues` give the stretch factors in the same order.

```swift
import Quiver

let matrix = [[3.0, 0.0],
              [4.0, 5.0]]

let svd = matrix.singularValueDecomposed()
svd.singularValues                // ≈ [6.708, 2.236]
svd.rightSingularVectors          // ≈ [[0.707, 0.707], [0.707, -0.707]]
svd.leftSingularVectors           // ≈ [[0.316, 0.949], [0.949, -0.316]]

let direction = svd.rightSingularVectors[0]
matrix.transform(direction)      // ≈ [2.121, 6.364]
```

The transformed vector is the first left singular vector multiplied by `6.708`. It points along the long axis of the ellipse. The second right singular vector lands along the short axis, stretched by `2.236`.

![A unit circle with two perpendicular right singular vectors beside the ellipse the matrix [[3, 0], [4, 5]] produces, where the vectors land on the left singular vectors stretched to semi-axes of 6.708 and 2.236](diagram-svd-circle-to-ellipse)

The product of the two stretch factors is about `15`, the factor by which the matrix scales area. For a square matrix, this product is the absolute value of the determinant. See <doc:Determinants-Primer>.

### Solving least squares

Suppose you want to fit a line relating study hours to exam scores. The four scores do not all fall on one line, so Quiver's `leastSquares(_:tolerance:)` finds the line that minimizes the sum of squared prediction errors. Each row of the **design matrix** represents one observation. The column of ones gives the intercept, and the study-hours column gives the slope. More generally, least squares finds the coefficient vector `x` that minimizes the sum of squared differences between `A · x` and the observed values `b`.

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

The intercept is `57.5`, and the fitted line predicts an increase of `3.6` points per additional study hour. `LinearRegression` reports the same coefficients for this data. The squared differences between the fitted and actual scores sum to `1.8`. `design.solve(scores)` returns `nil` here because `solve(_:)` requires a square matrix, and it returns `nil` for this design even when the right-hand side has an exact solution. See <doc:Linear-Regression> for the model built on the same idea.

### When two columns carry the same information

Suppose you accidentally enter study hours twice. The fitted line can still use the combined effect of the two columns, but the scores give you no way to tell how much of the slope belongs to either one. Any pair of slopes that adds up to `3.6` gives the same predictions.

```swift
import Quiver

let duplicateHours = [[1.0, 2.0, 2.0],
                      [1.0, 4.0, 4.0],
                      [1.0, 6.0, 6.0],
                      [1.0, 8.0, 8.0]]
let scores = [65.0, 71.0, 80.0, 86.0]

let svd = duplicateHours.singularValueDecomposed()
svd.rank()  // 2

let fit = duplicateHours.leastSquares(scores)
fit.solution               // ≈ [57.5, 1.8, 1.8]
fit.rank                   // 2
fit.isRankDeficient        // true
fit.residualSumOfSquares   // ≈ 1.8
```

The **rank** counts independent directions in the matrix. Here the intercept and study hours contribute one direction each. The duplicate column adds none, so one singular value is zero in exact arithmetic. `rank(tolerance:)` counts the singular values above its cutoff so that a tiny value caused by rounding can count as zero.

`leastSquares` returns the **minimum-norm solution** in this case, the shortest coefficient vector among all equally good fits. It splits the slope evenly between the identical columns. `LinearRegression.fit` throws `MatrixError.singular` for this design. See <doc:Ridge-Regression> for another approach to fitting with redundant inputs.

![The line of coefficient pairs that sum to 3.6, every one fitting the scores with a residual of 1.8, with the minimum-norm solution at 1.8 and 1.8 where a dashed segment from the origin meets the line at a right angle](diagram-svd-minimum-norm)

### When two columns are almost identical

Continue the example by changing one copy of `6.0` to `6.001`. That tiny change gives the columns a third independent direction. The solver divides by each singular value it keeps, so dividing by a tiny singular value can amplify a small difference in the data into a large change in the coefficients.

```swift
var roundedHours = duplicateHours
roundedHours[2][2] = 6.001

let fullFit = roundedHours.leastSquares(scores)
let truncatedFit = roundedHours.leastSquares(scores, tolerance: 0.01)
```

| Fit | Rank | Study-hours coefficients | Sum of squared errors |
| --- | --- | --- | --- |
| Exact duplicate | 2 | `1.8` and `1.8` | `1.800` |
| Perturbed, default tolerance | 3 | About `−1282` and `1286` | `0.643` |
| Perturbed, tolerance of `0.01` | 2 | About `1.8` and `1.8` | `1.797` |

The full fit uses the tiny discrepancy to fit the observed scores more closely, with large coefficients that nearly cancel. Raising the tolerance discards that weak direction and brings the coefficients back near the original values, at the cost of a higher error on those scores. The `0.01` cutoff is in the same units as this matrix's singular values. Try varying it in the <doc:Quiver-Notebook> and watch where the rank and coefficients change.

### A matrix as a sum of layers

Suppose four users have each rated the same three items. Can a simpler table still capture which users tend to rate the same items highly? SVD breaks the ratings into layers, ordered by singular value. `reconstructed(rank:)` adds up as many of those layers as you ask for.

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

The first layer's right singular vector, about `[0.61, 0.62, 0.50]`, weights every item positively, so the layer captures how much each user rates everything. The second, about `[−0.39, −0.31, 0.86]`, contrasts the first two items with the third, and its left vector puts the first two users on one side and the last two on the other. The two-layer reconstruction shows how well those patterns approximate the known ratings. Treating the discarded layer as noise is a modeling assumption. To predict ratings users have yet to give, a recommendation method also needs a way to handle missing entries.

Each layer is a **rank-one matrix**, formed by multiplying each entry of a left singular vector by each entry of its matching right singular vector and scaling by the singular value. This multiplication of two vectors is called an **outer product**. Adding all layers gives `A = Σₖ σₖ · uₖ · vₖᵀ`.

> Tip: Centering each column of an `m × n` data matrix and decomposing it connects directly to principal component analysis. The right singular vectors are directions in feature space, and they match the eigenvectors of the covariance matrix, the principal components. The squared singular values divided by `m − 1` equal the sample explained variances. See <doc:Principal-Component-Analysis>.

### How Quiver computes SVD

The decomposition is stored in its thin form, one vector per row, like `EigenDecomposition`. With `p = min(m, n)`, there are `p` singular values, sorted from largest to smallest and never negative. Row `k` of `rightSingularVectors` has `n` values, row `k` of `leftSingularVectors` has `m` values, and both pair with `singularValues[k]`. Each right singular vector is sign-fixed so its largest-magnitude element is positive, with its left partner flipped to match, so the same matrix always returns the same vectors.

> Note: Quiver uses the one-sided Jacobi method, which repeatedly rotates pairs of columns until they are orthogonal. It stops when every pair is orthogonal to within rounding, or after 60 sweeps. `converged` reports whether it finished, and `sweepsUsed` reports how many sweeps it took. An unconverged result is an approximation, so check `converged` before relying on it.

> Important: Entries must be finite. Before the sweeps, Quiver scales the matrix by a power of two so its largest entry sits near 1, and scales the singular values back afterward, so a matrix whose entries are all very large or all very small does not overflow or underflow inside the calculation. A matrix that mixes scales is a narrower case. A singular value smaller than about `10⁻¹⁵⁴` times the largest loses accuracy, and one smaller than about `10⁻¹⁶²` times the largest can come back as zero, with `converged` still `true`. For example, `[[1.0, 0.0], [0.0, 1e-200]]` returns `[1.0, 0.0]`. A ratio that large is far beyond what double precision can resolve for most purposes. `leastSquares(_:tolerance:)` decomposes the matrix internally but neither checks nor exposes the `converged` flag.

The default cutoff used by `rank()` and `leastSquares(_:tolerance:)` is `max(m, n) · ε · σ_max`, where `ε` is machine epsilon and `σ_max` is the largest singular value. The maximum rank is `min(m, n)`. A wide matrix can reach that maximum even though some of its columns depend on the others.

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

## Topics

### Decomposing

- ``Swift/Array/singularValueDecomposed()``
- ``SingularValueDecomposition``
- ``SingularValueDecomposition/rank(tolerance:)``
- ``SingularValueDecomposition/reconstructed(rank:)``

### Solving

- ``Swift/Array/leastSquares(_:tolerance:)``
- ``LeastSquaresSolution``
