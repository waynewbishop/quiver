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

// MARK: - One-Sided Jacobi SVD

/// Namespace for the singular value decomposition kernel and the least-squares solve built on it.
internal enum _SingularValue {

    /// Maximum number of cyclic sweeps before the solver stops. One-sided Jacobi typically
    /// converges in 6 to 10 sweeps for matrices of a few hundred columns, so the cap is headroom
    /// rather than a tuning knob.
    static let sweepLimit = 60

    /// Decomposes a matrix with at least as many rows as columns using one-sided Jacobi rotations.
    ///
    /// Works on the columns of `A` (shape `[m × n]`, `m ≥ n`). Each rotation mixes a pair of
    /// columns `(p, q)` so they become orthogonal, and the same rotation is accumulated into `V`.
    /// A sweep visits every pair once. The solver stops when every pair satisfies
    /// `|aₚ · a_q| ≤ m · ε · ‖aₚ‖ · ‖a_q‖`, with `ε` the machine epsilon, or after 60 sweeps.
    /// At that point `A·V` has orthogonal columns whose norms are the singular values, and
    /// normalizing them gives the left singular vectors. Working on `A` directly, rather than
    /// on `AᵀA`, avoids squaring the condition number.
    ///
    /// Singular values are returned in descending order with both vector sets permuted to match.
    /// A column whose norm is exactly zero has no direction of its own, so its left singular
    /// vector is completed by Gram–Schmidt against the standard basis, keeping the set orthonormal.
    ///
    /// Before the sweeps, the matrix is scaled by a power of two so its largest entry has magnitude
    /// in `[1, 2)`, and the singular values are scaled back at the end. Multiplying by a power of
    /// two is exact, and the rotations do not depend on scale, so the singular vectors are
    /// unchanged. Without it, the squared column norms in the convergence test overflow for
    /// entries near `1e77` and underflow for entries near `1e-162`, and the solver can report
    /// convergence on a wrong answer.
    ///
    /// The caller is responsible for validating shape: the input must be a non-empty rectangular
    /// matrix of finite values with `m ≥ n`. `singularValueDecomposed()` performs that validation
    /// and handles the `m < n` case by decomposing the transpose.
    ///
    /// - Parameter matrix: A non-empty `[m × n]` matrix with `m ≥ n`.
    /// - Returns: The singular values (descending), left singular vectors (one per row, length
    ///   `m`), right singular vectors (one per row, length `n`), sweep count, and convergence flag.
    /// - Complexity: O(*m* · *n*²) per sweep.
    static func decomposeTall(
        _ matrix: [[Double]]
    ) -> (values: [Double], left: [[Double]], right: [[Double]], sweepsUsed: Int, converged: Bool) {
        let m = matrix.count
        let n = matrix[0].count

        // Columns of A — shape [n × m] — so each rotation touches two contiguous arrays.
        var columns = matrix.transposed()

        // Scale by a power of two so the largest entry lies in [1, 2). The squared norms below
        // then stay far from overflow and underflow whatever the magnitude of the input.
        var largestEntry = 0.0
        for column in columns {
            for value in column {
                largestEntry = Swift.max(largestEntry, abs(value))
            }
        }
        var scaleExponent = 0
        if largestEntry > 0.0 {
            // Clamped so both scale factors stay finite, including for subnormal input.
            scaleExponent = Swift.min(Swift.max(Int(largestEntry.exponent), -1022), 1022)
            let downScale = Double(sign: .plus, exponent: -scaleExponent, significand: 1.0)
            for j in 0..<n {
                for i in 0..<m {
                    columns[j][i] *= downScale
                }
            }
        }

        // Columns of V, initialized to the identity — shape [n × n].
        var rightColumns = [[Double]](repeating: [Double](repeating: 0.0, count: n), count: n)
        for j in 0..<n {
            rightColumns[j][j] = 1.0
        }

        let tolerance = Double(m) * Double.ulpOfOne
        var sweepsUsed = 0
        var converged = n == 1

        while !converged && sweepsUsed < sweepLimit {
            var largestCoupling = 0.0
            for p in 0..<(n - 1) {
                for q in (p + 1)..<n {
                    var alpha = 0.0  // ‖aₚ‖²
                    var beta = 0.0   // ‖a_q‖²
                    var gamma = 0.0  // aₚ · a_q
                    for i in 0..<m {
                        alpha += columns[p][i] * columns[p][i]
                        beta += columns[q][i] * columns[q][i]
                        gamma += columns[p][i] * columns[q][i]
                    }
                    guard alpha > 0.0, beta > 0.0, gamma != 0.0 else { continue }
                    let coupling = abs(gamma) / Foundation.sqrt(alpha * beta)
                    largestCoupling = Swift.max(largestCoupling, coupling)
                    guard coupling > tolerance else { continue }

                    // The rotation that zeroes aₚ · a_q solves t² + 2ζt − 1 = 0; take the smaller
                    // root, written as a quotient to avoid cancellation. sign(0) resolves to +1.
                    let zeta = (beta - alpha) / (2.0 * gamma)
                    let t: Double
                    if zeta >= 0.0 {
                        t = 1.0 / (zeta + Foundation.sqrt(1.0 + zeta * zeta))
                    } else {
                        t = -1.0 / (-zeta + Foundation.sqrt(1.0 + zeta * zeta))
                    }
                    let c = 1.0 / Foundation.sqrt(1.0 + t * t)
                    let s = c * t

                    for i in 0..<m {
                        let x = columns[p][i]
                        let y = columns[q][i]
                        columns[p][i] = c * x - s * y
                        columns[q][i] = s * x + c * y
                    }
                    for i in 0..<n {
                        let x = rightColumns[p][i]
                        let y = rightColumns[q][i]
                        rightColumns[p][i] = c * x - s * y
                        rightColumns[q][i] = s * x + c * y
                    }
                }
            }
            sweepsUsed += 1
            if largestCoupling <= tolerance {
                converged = true
            }
        }

        // Singular values are the column norms of A·V.
        var norms = [Double](repeating: 0.0, count: n)
        for j in 0..<n {
            norms[j] = Foundation.sqrt(columns[j].dot(columns[j]))
        }

        // sortedIndices() is ascending; reverse for descending singular values.
        let order = Array(norms.sortedIndices().reversed())

        var values = [Double]()
        values.reserveCapacity(n)
        var left = [[Double]]()
        left.reserveCapacity(n)
        var right = [[Double]]()
        right.reserveCapacity(n)
        var zeroPositions = [Int]()

        // Undo the power-of-two scaling: singular values scale with the matrix, vectors do not.
        let upScale = Double(sign: .plus, exponent: scaleExponent, significand: 1.0)

        for j in order {
            let sigma = norms[j]
            values.append(sigma * upScale)
            right.append(rightColumns[j])
            if sigma > 0.0 {
                var unit = [Double](repeating: 0.0, count: m)
                for i in 0..<m {
                    unit[i] = columns[j][i] / sigma
                }
                left.append(unit)
            } else {
                zeroPositions.append(left.count)
                left.append([Double](repeating: 0.0, count: m))
            }
        }

        for position in zeroPositions {
            left[position] = completingVector(orthogonalTo: left, excluding: Set(zeroPositions), length: m)
            // Later completions must also be orthogonal to this one.
            zeroPositions.removeAll { $0 == position }
        }

        return (values: values, left: left, right: right, sweepsUsed: sweepsUsed, converged: converged)
    }

    /// Finds a unit vector orthogonal to a set of orthonormal vectors.
    ///
    /// Projects each standard basis vector off the existing set twice (classical Gram–Schmidt with
    /// one reorthogonalization pass) and keeps the candidate with the largest remaining norm.
    /// Because the set has fewer than `length` vectors, some basis vector always survives.
    ///
    /// - Parameters:
    ///   - vectors: The vectors to be orthogonal to. Entries at `excluding` positions are ignored.
    ///   - excluding: Positions in `vectors` that are placeholders still to be filled.
    ///   - length: The length of every vector.
    /// - Returns: A unit vector orthogonal to every non-excluded vector.
    private static func completingVector(
        orthogonalTo vectors: [[Double]],
        excluding: Set<Int>,
        length: Int
    ) -> [Double] {
        var best = [Double](repeating: 0.0, count: length)
        var bestNorm = 0.0
        for basisIndex in 0..<length {
            var candidate = [Double](repeating: 0.0, count: length)
            candidate[basisIndex] = 1.0
            for _ in 0..<2 {
                for (position, vector) in vectors.enumerated() where !excluding.contains(position) {
                    let projection = candidate.dot(vector)
                    for i in 0..<length {
                        candidate[i] -= projection * vector[i]
                    }
                }
            }
            let norm = Foundation.sqrt(candidate.dot(candidate))
            if norm > bestNorm {
                bestNorm = norm
                best = candidate
            }
        }
        guard bestNorm > 0.0 else { return best }
        for i in 0..<length {
            best[i] /= bestNorm
        }
        return best
    }

    /// The default cutoff below which a singular value counts as zero.
    ///
    /// `max(m, n) · ε · σ_max`, the conventional threshold for numerical rank: singular values
    /// smaller than this are indistinguishable from rounding error in the input.
    ///
    /// - Parameters:
    ///   - singularValues: The singular values, in descending order.
    ///   - rowCount: The number of rows of the decomposed matrix.
    ///   - columnCount: The number of columns of the decomposed matrix.
    /// - Returns: The cutoff, zero for an all-zero matrix.
    static func defaultTolerance(singularValues: [Double], rowCount: Int, columnCount: Int) -> Double {
        let largest = singularValues.first ?? 0.0
        return Double(Swift.max(rowCount, columnCount)) * Double.ulpOfOne * largest
    }

    /// Solves `min ‖A·x − b‖²` through the singular value decomposition of `A`.
    ///
    /// `x = Σₖ (uₖ · b / σₖ) · vₖ`, summed over the singular values above `tolerance`. Dropping the
    /// rest gives the minimum-norm solution when `A` is rank deficient: among all vectors that
    /// minimize the residual, the one with the smallest length.
    ///
    /// - Parameters:
    ///   - decomposition: The SVD of `A`, shape `[m × n]`.
    ///   - b: The right-hand side, length `m`.
    ///   - tolerance: Singular values at or below this are treated as zero.
    /// - Returns: The solution vector (length `n`) and the number of singular values used.
    static func solveLeastSquares(
        decomposition: SingularValueDecomposition,
        b: [Double],
        tolerance: Double
    ) -> (solution: [Double], rank: Int) {
        let n = decomposition.columnCount
        var solution = [Double](repeating: 0.0, count: n)
        var rank = 0
        for k in 0..<decomposition.singularValues.count {
            let sigma = decomposition.singularValues[k]
            guard sigma > tolerance else { continue }
            rank += 1
            let weight = decomposition.leftSingularVectors[k].dot(b) / sigma
            let direction = decomposition.rightSingularVectors[k]
            for j in 0..<n {
                solution[j] += weight * direction[j]
            }
        }
        return (solution: solution, rank: rank)
    }
}
