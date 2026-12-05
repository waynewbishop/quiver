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

// MARK: - Singular Value Decomposition Result Type

/// The result of a singular value decomposition.
///
/// Expresses any `m × n` matrix `A` as `U · Σ · Vᵀ`. The columns of `U` and `V` are orthonormal,
/// and `Σ` is diagonal with the singular values, which are never negative. Where an
/// eigendecomposition needs a square symmetric matrix, the singular value decomposition works on
/// any rectangular one. Read it as a sum of rank-one layers: `A = Σₖ σₖ · uₖ · vₖᵀ`, ordered
/// from the layer that carries the most of the matrix to the one that carries the least.
///
/// The decomposition is stored in its thin form, one vector per row, like
/// ``EigenDecomposition``: with `p = min(m, n)`, there are `p` singular values,
/// `leftSingularVectors[k]` has `m` values, and `rightSingularVectors[k]` has `n` values, all
/// paired with `singularValues[k]`. Singular values are sorted descending, and each right
/// singular vector is sign-fixed so its largest-magnitude element is positive, with the matching
/// left singular vector flipped along with it.
///
/// Example:
/// ```swift
/// import Quiver
///
/// let ratings = [[5.0, 4.0, 1.0],
///                [4.0, 5.0, 2.0],
///                [1.0, 2.0, 5.0],
///                [2.0, 1.0, 4.0]]
///
/// let svd = ratings.singularValueDecomposed()
/// print(svd)
/// // SingularValueDecomposition: 4 × 3 matrix, 3 singular values, converged in 4 sweeps
///
/// svd.singularValues           // ≈ [10.59, 4.90, 1.39]
/// svd.reconstructed(rank: 2)   // the closest rank-2 approximation of the ratings
/// ```
///
/// > Tip: Centering the columns of a data matrix and decomposing it gives the same directions
/// > as ``PCA``. The squared singular values divided by `n - 1` equal
/// > `PCA.explainedVariances`.
public struct SingularValueDecomposition: Codable, CustomStringConvertible, Equatable, Sendable {

    public var description: String {
        let count = singularValues.count
        let valueNoun = count == 1 ? "singular value" : "singular values"
        let sweepNoun = sweepsUsed == 1 ? "sweep" : "sweeps"
        let shape = "\(rowCount) × \(columnCount) matrix"
        if converged {
            return "SingularValueDecomposition: \(shape), \(count) \(valueNoun), converged in \(sweepsUsed) \(sweepNoun)"
        }
        return "SingularValueDecomposition: \(shape), \(count) \(valueNoun), not converged after \(sweepsUsed) \(sweepNoun)"
    }

    /// Singular values sorted in descending order. All are zero or positive.
    public let singularValues: [Double]

    /// Orthonormal left singular vectors, one per row, each with ``rowCount`` values.
    /// Row `k` pairs with `singularValues[k]`.
    public let leftSingularVectors: [[Double]]

    /// Orthonormal right singular vectors, one per row, each with ``columnCount`` values.
    /// Row `k` pairs with `singularValues[k]` and is sign-fixed so its largest-magnitude element
    /// is positive.
    public let rightSingularVectors: [[Double]]

    /// The number of rows of the decomposed matrix.
    public let rowCount: Int

    /// The number of columns of the decomposed matrix.
    public let columnCount: Int

    /// The number of full Jacobi sweeps the solver performed.
    public let sweepsUsed: Int

    /// Whether every pair of columns reached the orthogonality tolerance within the sweep limit.
    /// An unconverged result is an approximation: check `converged` before trusting it.
    public let converged: Bool

    /// Returns the numerical rank: the number of singular values above a tolerance.
    ///
    /// Exact arithmetic would give a rank-deficient matrix some singular values of exactly zero.
    /// Rounding leaves them tiny but positive instead, so the rank counts only the values above
    /// a cutoff. The default cutoff is `max(m, n) · ε · σ_max`, where `ε` is the machine epsilon:
    /// values below it are indistinguishable from rounding error in the input.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// // The third column is the sum of the first two.
    /// let matrix = [[1.0, 2.0, 3.0],
    ///               [4.0, 5.0, 9.0],
    ///               [7.0, 8.0, 15.0]]
    ///
    /// matrix.singularValueDecomposed().rank()  // 2
    /// ```
    ///
    /// - Parameter tolerance: Singular values at or below this count as zero. Must be finite and
    ///   not negative. Pass `nil`, the default, for `max(m, n) · ε · σ_max`.
    /// - Returns: The number of singular values above the tolerance.
    public func rank(tolerance: Double? = nil) -> Int {
        if let tolerance {
            precondition(tolerance.isFinite && tolerance >= 0.0,
                "Tolerance (\(tolerance)) must be finite and not negative")
        }
        let cutoff = tolerance ?? _SingularValue.defaultTolerance(
            singularValues: singularValues, rowCount: rowCount, columnCount: columnCount
        )
        var count = 0
        for value in singularValues where value > cutoff {
            count += 1
        }
        return count
    }

    /// Rebuilds the matrix from its largest singular values.
    ///
    /// Keeps the first `rank` layers of `A = Σₖ σₖ · uₖ · vₖᵀ` and drops the rest. The result is
    /// the closest matrix of that rank to the original, measured by the sum of squared
    /// differences, and the squared error left over equals the sum of the squared singular
    /// values that were dropped. Passing the full count rebuilds the original matrix, up to
    /// rounding.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let ratings = [[5.0, 4.0, 1.0],
    ///                [4.0, 5.0, 2.0],
    ///                [1.0, 2.0, 5.0],
    ///                [2.0, 1.0, 4.0]]
    ///
    /// let svd = ratings.singularValueDecomposed()
    /// let approximation = svd.reconstructed(rank: 1)  // one layer: overall rating level
    /// ```
    ///
    /// - Parameter rank: The number of singular values to keep, from 0 to `singularValues.count`.
    /// - Returns: An `m × n` matrix.
    public func reconstructed(rank: Int) -> [[Double]] {
        precondition(rank >= 0 && rank <= singularValues.count,
            "Rank (\(rank)) must be between 0 and the number of singular values (\(singularValues.count))")
        var result = [[Double]](
            repeating: [Double](repeating: 0.0, count: columnCount), count: rowCount
        )
        for k in 0..<rank {
            let sigma = singularValues[k]
            let left = leftSingularVectors[k]
            let right = rightSingularVectors[k]
            // σₖ · uₖ · vₖᵀ — shape [m × n]
            for i in 0..<rowCount {
                let scaled = sigma * left[i]
                for j in 0..<columnCount {
                    result[i][j] += scaled * right[j]
                }
            }
        }
        return result
    }
}

// MARK: - Codable

extension SingularValueDecomposition {

    // The same keys the synthesized conformance wrote, so saved archives still load.
    private enum CodingKeys: String, CodingKey {
        case singularValues, leftSingularVectors, rightSingularVectors
        case rowCount, columnCount, sweepsUsed, converged
    }

    /// Decodes a decomposition, validating its shapes.
    ///
    /// The synthesized decoder would accept a payload with missing or short singular vectors,
    /// and ``reconstructed(rank:)`` would then trap reading them. This decoder rejects any
    /// payload whose vectors disagree with its singular values or matrix shape.
    ///
    /// - Parameter decoder: The decoder to read from.
    /// - Throws: `DecodingError.dataCorrupted` naming the violated invariant.
    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let singularValues = try container.decode([Double].self, forKey: .singularValues)
        let left = try container.decode([[Double]].self, forKey: .leftSingularVectors)
        let right = try container.decode([[Double]].self, forKey: .rightSingularVectors)
        let rowCount = try container.decode(Int.self, forKey: .rowCount)
        let columnCount = try container.decode(Int.self, forKey: .columnCount)
        let sweepsUsed = try container.decode(Int.self, forKey: .sweepsUsed)
        let converged = try container.decode(Bool.self, forKey: .converged)

        guard rowCount >= 1, columnCount >= 1 else {
            throw DecodingError.dataCorruptedError(forKey: .rowCount, in: container,
                debugDescription: "rowCount and columnCount must be positive, got \(rowCount) × \(columnCount)")
        }
        guard singularValues.count <= Swift.min(rowCount, columnCount),
              singularValues.allSatisfy({ $0.isFinite && $0 >= 0.0 }) else {
            throw DecodingError.dataCorruptedError(forKey: .singularValues, in: container,
                debugDescription: "singularValues must be finite, not negative, and at most min(rowCount, columnCount) long")
        }
        guard left.count == singularValues.count, left.allSatisfy({ $0.count == rowCount }) else {
            throw DecodingError.dataCorruptedError(forKey: .leftSingularVectors, in: container,
                debugDescription: "leftSingularVectors must hold \(singularValues.count) vectors of \(rowCount) entries")
        }
        guard right.count == singularValues.count, right.allSatisfy({ $0.count == columnCount }) else {
            throw DecodingError.dataCorruptedError(forKey: .rightSingularVectors, in: container,
                debugDescription: "rightSingularVectors must hold \(singularValues.count) vectors of \(columnCount) entries")
        }
        guard sweepsUsed >= 0 else {
            throw DecodingError.dataCorruptedError(forKey: .sweepsUsed, in: container,
                debugDescription: "sweepsUsed must not be negative, got \(sweepsUsed)")
        }

        self.init(
            singularValues: singularValues,
            leftSingularVectors: left,
            rightSingularVectors: right,
            rowCount: rowCount,
            columnCount: columnCount,
            sweepsUsed: sweepsUsed,
            converged: converged
        )
    }
}

// MARK: - Singular Value Decomposition

public extension Array where Element == [Double] {

    /// Computes the singular value decomposition of a rectangular matrix.
    ///
    /// Uses the one-sided Jacobi method: repeated sweeps of plane rotations make the columns of
    /// the matrix mutually orthogonal, and their lengths become the singular values. The method
    /// works on the matrix itself rather than on `AᵀA`, so it keeps full accuracy on
    /// ill-conditioned input. Sweeps stop when every pair of columns is orthogonal to within
    /// `m · ε` relative to their lengths, with a cap of 60 sweeps. A matrix with more columns
    /// than rows is handled by decomposing its transpose.
    ///
    /// Every matrix has a singular value decomposition, so the method does not throw. A
    /// rank-deficient matrix returns some singular values at or near zero. Use
    /// ``SingularValueDecomposition/rank(tolerance:)`` to count the ones that matter.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let matrix = [[3.0, 0.0],
    ///               [4.0, 5.0]]
    ///
    /// let svd = matrix.singularValueDecomposed()
    /// svd.singularValues  // ≈ [6.708, 2.236]
    /// ```
    ///
    /// - Returns: The singular values (descending) with matching left and right singular vectors.
    /// - Complexity: O(*m* · *n*²) per sweep for an *m* × *n* matrix with *m* ≥ *n*.
    ///   Performs well for matrices up to a few hundred columns.
    func singularValueDecomposed() -> SingularValueDecomposition {
        precondition(!self.isEmpty, "Matrix must have at least one row")
        let columnCount = self[0].count
        precondition(columnCount > 0, "Matrix must have at least one column")
        for row in self {
            precondition(row.count == columnCount, "Matrix rows must all have the same length")
            precondition(row.allSatisfy { $0.isFinite }, "Matrix values must all be finite")
        }
        let rowCount = self.count

        // A = U Σ Vᵀ implies Aᵀ = V Σ Uᵀ, so a wide matrix swaps the vector sets of its transpose.
        let isWide = rowCount < columnCount
        let parts = _SingularValue.decomposeTall(isWide ? self.transposed() : self)
        var left = isWide ? parts.right : parts.left
        var right = isWide ? parts.left : parts.right

        // Sign convention: the largest-magnitude element of each right vector is positive,
        // with ties resolving to the lowest index.
        for k in 0..<right.count {
            var largestMagnitude = 0.0
            var largestIndex = 0
            for j in 0..<right[k].count where abs(right[k][j]) > largestMagnitude {
                largestMagnitude = abs(right[k][j])
                largestIndex = j
            }
            if right[k][largestIndex] < 0.0 {
                for j in 0..<right[k].count {
                    right[k][j] = -right[k][j]
                }
                for i in 0..<left[k].count {
                    left[k][i] = -left[k][i]
                }
            }
        }

        return SingularValueDecomposition(
            singularValues: parts.values,
            leftSingularVectors: left,
            rightSingularVectors: right,
            rowCount: rowCount,
            columnCount: columnCount,
            sweepsUsed: parts.sweepsUsed,
            converged: parts.converged
        )
    }
}
