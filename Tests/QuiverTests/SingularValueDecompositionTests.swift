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

import XCTest
@testable import Quiver

/// Covers `SingularValueDecomposition` and `LeastSquaresSolution`. Singular values and
/// least-squares solutions are checked against NumPy 2 (`linalg.svd`, `linalg.lstsq`).
final class SingularValueDecompositionTests: XCTestCase {

    private let tall: [[Double]] = [
        [2.0, 0.0, 1.0, 3.0],
        [1.0, 4.0, 0.0, 2.0],
        [0.0, 1.0, 5.0, 1.0],
        [3.0, 2.0, 1.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [4.0, 0.0, 2.0, 1.0]
    ]
    private let tallSingularValues = [7.76559479, 4.39180815, 3.81117154, 2.62345767]

    // MARK: - Helpers

    private func assertMatrix(
        _ actual: [[Double]], _ expected: [[Double]], accuracy: Double,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.count, expected.count, file: file, line: line)
        for i in 0..<Swift.min(actual.count, expected.count) {
            XCTAssertEqual(actual[i].count, expected[i].count, file: file, line: line)
            for j in 0..<Swift.min(actual[i].count, expected[i].count) {
                XCTAssertEqual(actual[i][j], expected[i][j], accuracy: accuracy, file: file, line: line)
            }
        }
    }

    private func assertOrthonormalRows(
        _ vectors: [[Double]], accuracy: Double,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        for i in 0..<vectors.count {
            for j in 0..<vectors.count {
                let expected = i == j ? 1.0 : 0.0
                XCTAssertEqual(vectors[i].dot(vectors[j]), expected, accuracy: accuracy, file: file, line: line)
            }
        }
    }

    // MARK: - Decomposition

    func testTallMatrixMatchesReference() {
        let svd = tall.singularValueDecomposed()
        XCTAssertTrue(svd.converged)
        XCTAssertEqual(svd.rowCount, 6)
        XCTAssertEqual(svd.columnCount, 4)
        XCTAssertEqual(svd.singularValues.count, 4)
        for k in 0..<4 {
            XCTAssertEqual(svd.singularValues[k], tallSingularValues[k], accuracy: 1e-7)
        }
        assertOrthonormalRows(svd.leftSingularVectors, accuracy: 1e-12)
        assertOrthonormalRows(svd.rightSingularVectors, accuracy: 1e-12)
        assertMatrix(svd.reconstructed(rank: 4), tall, accuracy: 1e-12)
    }

    func testWideMatrixUsesTranspose() {
        let wide = tall.transposed()
        let svd = wide.singularValueDecomposed()
        XCTAssertEqual(svd.rowCount, 4)
        XCTAssertEqual(svd.columnCount, 6)
        XCTAssertEqual(svd.leftSingularVectors[0].count, 4)
        XCTAssertEqual(svd.rightSingularVectors[0].count, 6)
        for k in 0..<4 {
            XCTAssertEqual(svd.singularValues[k], tallSingularValues[k], accuracy: 1e-7)
        }
        assertOrthonormalRows(svd.leftSingularVectors, accuracy: 1e-12)
        assertOrthonormalRows(svd.rightSingularVectors, accuracy: 1e-12)
        assertMatrix(svd.reconstructed(rank: 4), wide, accuracy: 1e-12)
    }

    func testDocumentationExamples() {
        let square = [[3.0, 0.0], [4.0, 5.0]].singularValueDecomposed()
        XCTAssertEqual(square.singularValues[0], 6.70820393, accuracy: 1e-7)
        XCTAssertEqual(square.singularValues[1], 2.23606798, accuracy: 1e-7)

        let ratings = [[5.0, 4.0, 1.0], [4.0, 5.0, 2.0], [1.0, 2.0, 5.0], [2.0, 1.0, 4.0]]
        let svd = ratings.singularValueDecomposed()
        XCTAssertEqual(svd.singularValues[0], 10.58643846, accuracy: 1e-7)
        XCTAssertEqual(svd.singularValues[1], 4.89897949, accuracy: 1e-7)
        XCTAssertEqual(svd.singularValues[2], 1.38827978, accuracy: 1e-7)
    }

    func testIllConditionedHilbertMatrix() {
        // Condition number near 1.5e7: forming AᵀA would square it.
        var hilbert = [[Double]](repeating: [Double](repeating: 0.0, count: 6), count: 6)
        for i in 0..<6 {
            for j in 0..<6 {
                hilbert[i][j] = 1.0 / Double(i + j + 1)
            }
        }
        let expected = [1.61889986e+00, 2.42360871e-01, 1.63215213e-02,
                        6.15748354e-04, 1.25707571e-05, 1.08279948e-07]
        let svd = hilbert.singularValueDecomposed()
        for k in 0..<6 {
            XCTAssertEqual(svd.singularValues[k] / expected[k], 1.0, accuracy: 1e-6)
        }
    }

    func testVeryLargeEntriesDoNotOverflowConvergenceCheck() {
        // Regression: the squared column norms overflowed and the solver reported convergence
        // with [1.414e100, 1e100]. The exact values are the golden ratio φ and 1/φ, times 1e100.
        let phi = (1.0 + 5.0.squareRoot()) / 2.0
        let svd = [[1e100, 1e100], [0.0, 1e100]].singularValueDecomposed()
        XCTAssertTrue(svd.converged)
        XCTAssertEqual(svd.singularValues[0] / (phi * 1e100), 1.0, accuracy: 1e-12)
        XCTAssertEqual(svd.singularValues[1] / (1e100 / phi), 1.0, accuracy: 1e-12)
    }

    func testVeryLargeAndVerySmallScalesMatchUnitScale() {
        // Scaling a matrix scales its singular values and leaves its vectors unchanged.
        let unit = [[1.0, 1.0], [0.0, 1.0]].singularValueDecomposed()
        for scale in [1e-200, 1e-160, 1e160, 1e300] {
            let scaled = [[scale, scale], [0.0, scale]].singularValueDecomposed()
            XCTAssertTrue(scaled.converged)
            for k in 0..<2 {
                XCTAssertEqual(scaled.singularValues[k] / (unit.singularValues[k] * scale), 1.0, accuracy: 1e-12)
                for i in 0..<2 {
                    XCTAssertEqual(scaled.rightSingularVectors[k][i], unit.rightSingularVectors[k][i], accuracy: 1e-12)
                    XCTAssertEqual(scaled.leftSingularVectors[k][i], unit.leftSingularVectors[k][i], accuracy: 1e-12)
                }
            }
        }
    }

    func testSubnormalEntriesStayFinite() {
        let tiny = Double.leastNonzeroMagnitude * 4.0
        let svd = [[tiny, 0.0], [0.0, tiny / 2.0]].singularValueDecomposed()
        XCTAssertTrue(svd.singularValues.allSatisfy { $0.isFinite })
        XCTAssertEqual(svd.singularValues, [tiny, tiny / 2.0])
    }

    func testLeastSquaresAtLargeScaleMatchesUnitScale() {
        let design = [[1.0, 2.0], [1.0, 4.0], [1.0, 6.0], [1.0, 8.0]]
        let scores = [65.0, 71.0, 80.0, 86.0]
        var scaledDesign = design
        for i in 0..<scaledDesign.count {
            for j in 0..<scaledDesign[i].count {
                scaledDesign[i][j] *= 1e150
            }
        }
        let unit = design.leastSquares(scores)
        let scaled = scaledDesign.leastSquares(scores)
        XCTAssertEqual(scaled.rank, 2)
        for k in 0..<2 {
            XCTAssertEqual(scaled.solution[k] * 1e150 / unit.solution[k], 1.0, accuracy: 1e-10)
        }
    }

    func testRankDeficientMatrix() {
        let matrix = [[1.0, 2.0, 3.0], [4.0, 5.0, 9.0], [7.0, 8.0, 15.0]]
        let svd = matrix.singularValueDecomposed()
        XCTAssertEqual(svd.rank(), 2)
        XCTAssertLessThan(svd.singularValues[2], 1e-12)
        assertOrthonormalRows(svd.rightSingularVectors, accuracy: 1e-12)
        assertMatrix(svd.reconstructed(rank: 2), matrix, accuracy: 1e-12)
    }

    func testExactZeroColumnCompletesOrthonormalBasis() {
        let matrix = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]]
        let svd = matrix.singularValueDecomposed()
        XCTAssertEqual(svd.singularValues, [2.0, 1.0, 0.0])
        XCTAssertEqual(svd.rank(), 2)
        assertOrthonormalRows(svd.leftSingularVectors, accuracy: 1e-12)
        assertMatrix(svd.reconstructed(rank: 3), matrix, accuracy: 1e-12)
    }

    func testZeroMatrixAndSingleColumn() {
        let zero = [[0.0, 0.0], [0.0, 0.0]].singularValueDecomposed()
        XCTAssertEqual(zero.singularValues, [0.0, 0.0])
        XCTAssertEqual(zero.rank(), 0)
        assertOrthonormalRows(zero.leftSingularVectors, accuracy: 1e-12)

        let column = [[3.0], [4.0]].singularValueDecomposed()
        XCTAssertEqual(column.singularValues, [5.0])
        XCTAssertEqual(column.rightSingularVectors, [[1.0]])
        XCTAssertEqual(column.leftSingularVectors[0][0], 0.6, accuracy: 1e-12)
    }

    func testLowRankReconstructionErrorEqualsDroppedValues() {
        let svd = tall.singularValueDecomposed()
        let approximation = svd.reconstructed(rank: 2)
        var squaredError = 0.0
        for i in 0..<tall.count {
            for j in 0..<tall[i].count {
                let difference = tall[i][j] - approximation[i][j]
                squaredError += difference * difference
            }
        }
        let dropped = svd.singularValues[2] * svd.singularValues[2] + svd.singularValues[3] * svd.singularValues[3]
        XCTAssertEqual(squaredError, dropped, accuracy: 1e-10)
        XCTAssertEqual(svd.reconstructed(rank: 0), [[Double]](repeating: [0.0, 0.0, 0.0, 0.0], count: 6))
    }

    func testSignConventionAndDeterminism() {
        let svd = tall.singularValueDecomposed()
        for vector in svd.rightSingularVectors {
            guard let largest = vector.max(by: { abs($0) < abs($1) }) else { return XCTFail("Empty vector") }
            XCTAssertGreaterThan(largest, 0.0)
        }
        XCTAssertEqual(svd, tall.singularValueDecomposed())
    }

    func testMatchesPCAExplainedVariances() {
        let data: [[Double]] = [
            [2.5, 2.4, 1.2], [0.5, 0.7, 0.3], [2.2, 2.9, 1.1], [1.9, 2.2, 0.8], [3.1, 3.0, 1.6],
            [2.3, 2.7, 1.0], [2.0, 1.6, 0.9], [1.0, 1.1, 0.4], [1.5, 1.6, 0.7], [1.1, 0.9, 0.5]
        ]
        let n = Double(data.count)
        let means = data.transposed().map { $0.reduce(0.0, +) / n }
        let centered = data.map { row in (0..<row.count).map { row[$0] - means[$0] } }

        let svd = centered.singularValueDecomposed()
        let pca = PCA.fit(features: data, componentCount: 3)
        for k in 0..<3 {
            let variance = svd.singularValues[k] * svd.singularValues[k] / (n - 1.0)
            XCTAssertEqual(variance, pca.explainedVariances[k], accuracy: 1e-10)
            // Same directions up to sign.
            XCTAssertEqual(abs(svd.rightSingularVectors[k].dot(pca.components[k])), 1.0, accuracy: 1e-8)
        }
    }

    func testDescriptionAndCodable() throws {
        let svd = [[3.0], [4.0]].singularValueDecomposed()
        XCTAssertEqual(svd.description,
            "SingularValueDecomposition: 2 × 1 matrix, 1 singular value, converged in 0 sweeps")
        let decoded = try JSONDecoder().decode(
            SingularValueDecomposition.self, from: JSONEncoder().encode(tall.singularValueDecomposed())
        )
        XCTAssertEqual(decoded, tall.singularValueDecomposed())
        XCTAssertNotEqual(svd, tall.singularValueDecomposed())
    }

    // MARK: - Least squares

    private let design = [[1.0, 2.0], [1.0, 4.0], [1.0, 6.0], [1.0, 8.0]]
    private let examScores = [65.0, 71.0, 80.0, 86.0]

    func testLeastSquaresMatchesReference() {
        let fit = design.leastSquares(examScores)
        XCTAssertEqual(fit.solution[0], 57.5, accuracy: 1e-10)
        XCTAssertEqual(fit.solution[1], 3.6, accuracy: 1e-10)
        XCTAssertEqual(fit.rank, 2)
        XCTAssertFalse(fit.isRankDeficient)
        XCTAssertEqual(fit.residualSumOfSquares, 1.8, accuracy: 1e-10)
    }

    func testLeastSquaresMatchesLinearRegression() throws {
        let hours = design.map { [$0[1]] }
        let model = try LinearRegression.fit(features: hours, targets: examScores)
        let fit = design.leastSquares(examScores)
        XCTAssertEqual(fit.solution[0], model.coefficients[0], accuracy: 1e-10)
        XCTAssertEqual(fit.solution[1], model.coefficients[1], accuracy: 1e-10)
    }

    func testLeastSquaresMinimumNormForDuplicateColumns() {
        let twin = [[1.0, 2.0, 2.0], [1.0, 4.0, 4.0], [1.0, 6.0, 6.0], [1.0, 8.0, 8.0]]
        let fit = twin.leastSquares(examScores)
        XCTAssertEqual(fit.rank, 2)
        XCTAssertTrue(fit.isRankDeficient)
        XCTAssertEqual(fit.solution[0], 57.5, accuracy: 1e-9)
        XCTAssertEqual(fit.solution[1], 1.8, accuracy: 1e-9)
        XCTAssertEqual(fit.solution[2], 1.8, accuracy: 1e-9)
        XCTAssertEqual(fit.residualSumOfSquares, 1.8, accuracy: 1e-9)
        XCTAssertEqual(fit.description,
            "LeastSquaresSolution: 3 coefficients, rank 2 of 3, minimum-norm, residual sum of squares 1.800")
    }

    func testLeastSquaresSquareSystemMatchesSolve() {
        let matrix = [[4.0, 1.0], [2.0, 3.0]]
        let b = [9.0, 13.0]
        let fit = matrix.leastSquares(b)
        guard let exact = matrix.solve(b) else { return XCTFail("Expected a solution") }
        XCTAssertEqual(fit.solution[0], exact[0], accuracy: 1e-12)
        XCTAssertEqual(fit.solution[1], exact[1], accuracy: 1e-12)
        XCTAssertEqual(fit.residualSumOfSquares, 0.0, accuracy: 1e-20)
    }

    func testLeastSquaresUnderdeterminedReturnsMinimumNorm() {
        // One equation, two unknowns: x + y = 2. The shortest solution is (1, 1).
        let fit = [[1.0, 1.0]].leastSquares([2.0])
        XCTAssertEqual(fit.solution[0], 1.0, accuracy: 1e-12)
        XCTAssertEqual(fit.solution[1], 1.0, accuracy: 1e-12)
        XCTAssertEqual(fit.rank, 1)
    }

    func testLeastSquaresDescriptionEquatableCodable() throws {
        let fit = design.leastSquares(examScores)
        XCTAssertEqual(fit.description,
            "LeastSquaresSolution: 2 coefficients, full rank, residual sum of squares 1.800")
        XCTAssertEqual(fit, design.leastSquares(examScores))
        XCTAssertNotEqual(fit, design.leastSquares([1.0, 2.0, 3.0, 5.0]))
        let decoded = try JSONDecoder().decode(LeastSquaresSolution.self, from: JSONEncoder().encode(fit))
        XCTAssertEqual(decoded, fit)
    }

    // MARK: - Release audit regressions

    func testDecodingRoundTripsAValidDecomposition() throws {
        let decomposition = [[3.0, 1.0], [1.0, 3.0], [0.0, 2.0]].singularValueDecomposed()
        let data = try JSONEncoder().encode(decomposition)
        XCTAssertEqual(try JSONDecoder().decode(SingularValueDecomposition.self, from: data), decomposition)
    }

    func testDecodingRejectsMissingSingularVectors() throws {
        let decomposition = [[3.0, 1.0], [1.0, 3.0], [0.0, 2.0]].singularValueDecomposed()
        let data = try JSONEncoder().encode(decomposition)
        guard var payload = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              var left = payload["leftSingularVectors"] as? [[Double]] else {
            return XCTFail("could not read the encoded payload")
        }
        left.removeLast()
        payload["leftSingularVectors"] = left
        let corrupted = try JSONSerialization.data(withJSONObject: payload)
        XCTAssertThrowsError(try JSONDecoder().decode(SingularValueDecomposition.self, from: corrupted))
    }
}
