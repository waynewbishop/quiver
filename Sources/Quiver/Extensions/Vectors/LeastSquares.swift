// Copyright 2026 Wayne W Bishop. All rights reserved.
//
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this
// file except in compliance with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under
// the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
// ANY KIND, either express or implied. See the License for the specific language governing
// permissions and limitations under the License.

import Foundation

// MARK: - Least Squares Result Type

/// The solution of an overdetermined or rank-deficient linear system in the least-squares sense.
///
/// `solve(_:)` needs a square matrix with an exact answer. Real measurements rarely give one:
/// a design matrix usually has more rows (observations) than columns (unknowns), and no vector
/// satisfies every row at once. The least-squares solution is the vector `x` that makes
/// `A · x` as close to `b` as possible, measured by the sum of squared differences. With a
/// column of ones for the intercept, it is exactly the fit that ``LinearRegression`` computes.
///
/// When the columns of `A` are linearly dependent, many vectors reach the same smallest
/// residual. The solution reported here is the one with the smallest length, and ``rank``
/// reports how many independent directions the columns actually span.
///
/// Example:
/// ```swift
/// import Quiver
///
/// // Intercept column plus study hours, predicting exam score.
/// let design = [[1.0, 2.0],
///               [1.0, 4.0],
///               [1.0, 6.0],
///               [1.0, 8.0]]
/// let scores = [65.0, 71.0, 80.0, 86.0]
///
/// let fit = design.leastSquares(scores)
/// print(fit)
/// // LeastSquaresSolution: 2 coefficients, full rank, residual sum of squares 1.800
///
/// fit.solution  // ≈ [57.5, 3.6]: intercept and slope
/// ```
public struct LeastSquaresSolution: Codable, CustomStringConvertible, Equatable, Sendable {

    public var description: String {
        let coefficientNoun = solution.count == 1 ? "coefficient" : "coefficients"
        let rankText = isRankDeficient
            ? "rank \(rank) of \(solution.count), minimum-norm"
            : "full rank"
        return "LeastSquaresSolution: \(solution.count) \(coefficientNoun), \(rankText), "
            + "residual sum of squares \(String(format: "%.3f", residualSumOfSquares))"
    }

    /// The vector `x` that minimizes `‖A · x − b‖²`, one value per column of `A`. When `A` is
    /// rank deficient, the shortest such vector.
    public let solution: [Double]

    /// The number of singular values of `A` above the tolerance: how many independent
    /// directions its columns span.
    public let rank: Int

    /// The sum of squared differences between `A · solution` and `b`.
    public let residualSumOfSquares: Double

    /// Whether the columns of `A` are linearly dependent, so the solution is one of many with
    /// the same residual.
    public var isRankDeficient: Bool { rank < solution.count }
}

// MARK: - Least Squares Solve

public extension Array where Element == [Double] {

    /// Finds the vector that brings this matrix times it as close as possible to `b`.
    ///
    /// Treats this array as an `m × n` matrix `A` and returns the `x` that minimizes the sum of
    /// squared differences `‖A · x − b‖²`. The solve goes through the singular value
    /// decomposition, `x = Σₖ (uₖ · b / σₖ) · vₖ`, rather than forming `AᵀA`, which squares the
    /// condition number and fails outright when the columns are dependent. Singular values at or
    /// below the tolerance are dropped, so a rank-deficient matrix still returns an answer: the
    /// minimum-norm solution, with ``LeastSquaresSolution/rank`` reporting the deficiency.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// // The third column duplicates the second, so the columns span only two directions.
    /// let design = [[1.0, 2.0, 2.0],
    ///               [1.0, 4.0, 4.0],
    ///               [1.0, 6.0, 6.0],
    ///               [1.0, 8.0, 8.0]]
    /// let scores = [65.0, 71.0, 80.0, 86.0]
    ///
    /// let fit = design.leastSquares(scores)
    /// fit.rank      // 2
    /// fit.solution  // ≈ [57.5, 1.8, 1.8]: the slope split evenly across the twin columns
    /// ```
    ///
    /// - Parameters:
    ///   - b: The right-hand side, one value per row.
    ///   - tolerance: Singular values at or below this are treated as zero. Must be finite and
    ///     not negative, the same contract as ``SingularValueDecomposition/rank(tolerance:)``.
    ///     Pass `nil`, the default, for `max(m, n) · ε · σ_max`.
    /// - Returns: The least-squares solution with its rank and residual.
    /// - Complexity: Dominated by ``singularValueDecomposed()``.
    func leastSquares(_ b: [Double], tolerance: Double? = nil) -> LeastSquaresSolution {
        precondition(self.count == b.count,
            "Right-hand side length (\(b.count)) must equal the number of rows (\(self.count))")
        precondition(b.allSatisfy { $0.isFinite }, "Right-hand side values must all be finite")
        if let tolerance {
            // A negative cutoff would count a zero singular value toward the rank and divide by it.
            precondition(tolerance.isFinite && tolerance >= 0.0,
                "Tolerance (\(tolerance)) must be finite and not negative")
        }

        let decomposition = self.singularValueDecomposed()
        let cutoff = tolerance ?? _SingularValue.defaultTolerance(
            singularValues: decomposition.singularValues,
            rowCount: decomposition.rowCount,
            columnCount: decomposition.columnCount
        )
        let result = _SingularValue.solveLeastSquares(
            decomposition: decomposition, b: b, tolerance: cutoff
        )

        // ‖A · x − b‖² — one residual per row.
        var residualSumOfSquares = 0.0
        for i in 0..<self.count {
            let residual = self[i].dot(result.solution) - b[i]
            residualSumOfSquares += residual * residual
        }

        return LeastSquaresSolution(
            solution: result.solution,
            rank: result.rank,
            residualSumOfSquares: residualSumOfSquares
        )
    }
}
