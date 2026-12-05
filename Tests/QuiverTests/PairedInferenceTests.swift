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

/// Covers the paired confidence interval, the paired permutation test, omega squared, and the
/// median absolute deviation. Reference values come from SciPy 1.17.
final class PairedInferenceTests: XCTestCase {

    private let before = [88.0, 72.0, 95.0, 81.0, 90.0, 76.0, 84.0, 91.0]
    private let after = [90.0, 75.0, 96.0, 85.0, 89.0, 80.0, 88.0, 94.0]

    // MARK: - Paired confidence interval

    func testPairedConfidenceIntervalMatchesReference() {
        guard let interval = after.pairedConfidenceInterval(against: before) else {
            return XCTFail("Expected an interval")
        }
        XCTAssertEqual(interval.lower, 1.0178933144792552, accuracy: 1e-9)
        XCTAssertEqual(interval.upper, 3.982106685520745, accuracy: 1e-9)
    }

    func testPairedConfidenceIntervalHonorsLevel() {
        guard let interval = after.pairedConfidenceInterval(against: before, level: 0.90) else {
            return XCTFail("Expected an interval")
        }
        XCTAssertEqual(interval.lower, 1.3125100150871534, accuracy: 1e-9)
        XCTAssertEqual(interval.upper, 3.6874899849128457, accuracy: 1e-9)
    }

    func testPairedConfidenceIntervalAgreesWithPairedTTest() {
        // At 95% the interval excludes zero exactly when the two-sided test rejects at 0.05.
        guard let interval = after.pairedConfidenceInterval(against: before),
              let test = after.pairedTTest(against: before) else {
            return XCTFail("Expected results")
        }
        XCTAssertEqual(interval.lower > 0.0, test.rejectsNullHypothesis())
    }

    func testPairedConfidenceIntervalRejectsInvalidInput() {
        XCTAssertNil(after.pairedConfidenceInterval(against: [1.0, 2.0]))
        XCTAssertNil([1.0].pairedConfidenceInterval(against: [2.0]))
        XCTAssertNil([1.0, 2.0, 3.0].pairedConfidenceInterval(against: [0.0, 1.0, 2.0]))  // constant
        XCTAssertNil(after.pairedConfidenceInterval(against: before, level: 1.0))
    }

    // MARK: - Paired permutation test

    func testPermutationExactPValuesMatchReference() {
        guard let twoSided = after.pairedPermutationTest(against: before, seed: 42),
              let greater = after.pairedPermutationTest(against: before, alternative: .greater, seed: 42),
              let less = after.pairedPermutationTest(against: before, alternative: .less, seed: 42) else {
            return XCTFail("Expected results")
        }
        XCTAssertEqual(twoSided.kind, .pairedPermutation)
        XCTAssertEqual(twoSided.statistic, 2.5, accuracy: 1e-12)
        XCTAssertNil(twoSided.degreesOfFreedom)
        XCTAssertEqual(twoSided.pValue, 6.0 / 256.0, accuracy: 1e-12)
        XCTAssertEqual(greater.pValue, 3.0 / 256.0, accuracy: 1e-12)
        XCTAssertEqual(less.pValue, 255.0 / 256.0, accuracy: 1e-12)
    }

    func testPermutationExactResultIgnoresSeed() {
        let first = after.pairedPermutationTest(against: before, seed: 1)
        let second = after.pairedPermutationTest(against: before, seed: 999)
        XCTAssertEqual(first, second)
    }

    func testPermutationMonteCarloIsDeterministicAndClose() {
        // 14 pairs give 16,384 patterns, more than 10,000, so the test samples.
        let differences = [12.0, -3.0, 25.0, 8.0, 17.0, -6.0, 30.0, 4.0, 11.0, 19.0, -2.0, 9.0, 14.0, 22.0]
        let zeros = [Double](repeating: 0.0, count: differences.count)
        guard let first = differences.pairedPermutationTest(against: zeros, seed: 42),
              let second = differences.pairedPermutationTest(against: zeros, seed: 42) else {
            return XCTFail("Expected results")
        }
        XCTAssertEqual(first, second)
        // Exact enumeration gives 0.0023193359375; the Monte Carlo estimate lands nearby.
        XCTAssertEqual(first.pValue, 0.0023193359375, accuracy: 0.002)
        XCTAssertGreaterThan(first.pValue, 0.0)

        // A budget of 2¹⁴ switches to exact enumeration.
        guard let exact = differences.pairedPermutationTest(
            against: zeros, iterations: 16_384, seed: 42
        ) else {
            return XCTFail("Expected a result")
        }
        XCTAssertEqual(exact.pValue, 0.0023193359375, accuracy: 1e-12)
    }

    func testPermutationCountsTiesWithConstantDifferences() {
        // Every difference equals 3: only the all-plus and all-minus patterns are as extreme.
        let shifted = [13.0, 23.0, 33.0, 43.0, 53.0]
        let base = [10.0, 20.0, 30.0, 40.0, 50.0]
        guard let result = shifted.pairedPermutationTest(against: base, seed: 0) else {
            return XCTFail("Expected a result")
        }
        XCTAssertEqual(result.pValue, 2.0 / 32.0, accuracy: 1e-12)
    }

    func testPermutationRejectsInvalidInput() {
        XCTAssertNil(after.pairedPermutationTest(against: [1.0], seed: 0))
        XCTAssertNil([1.0].pairedPermutationTest(against: [0.0], seed: 0))
        XCTAssertNil(before.pairedPermutationTest(against: before, seed: 0))  // all differences zero
        XCTAssertNil(after.pairedPermutationTest(against: before, iterations: 0, seed: 0))
        XCTAssertNil([1.0, .nan].pairedPermutationTest(against: [0.0, 0.0], seed: 0))
    }

    func testPermutationDescription() {
        guard let result = after.pairedPermutationTest(against: before, seed: 42) else {
            return XCTFail("Expected a result")
        }
        XCTAssertEqual(result.description,
            "HypothesisTest: paired permutation test, d̄ = 2.500, p = 0.0234")
    }

    func testPermutationRoundTripsThroughCodable() throws {
        guard let result = after.pairedPermutationTest(against: before, seed: 42) else {
            return XCTFail("Expected a result")
        }
        let data = try JSONEncoder().encode(result)
        let decoded = try JSONDecoder().decode(HypothesisTest.self, from: data)
        XCTAssertEqual(decoded, result)
    }

    // MARK: - Omega squared

    private let groups = [
        [23.0, 25.0, 21.0, 24.0, 26.0],
        [30.0, 28.0, 31.0, 29.0, 27.0],
        [22.0, 20.0, 24.0, 23.0, 21.0]
    ]

    func testOmegaSquaredMatchesHandCalculation() {
        guard let omega = groups.omegaSquared() else { return XCTFail("Expected a value") }
        XCTAssertEqual(omega, 0.7438665358194307, accuracy: 1e-12)
    }

    func testOmegaSquaredIsNegativeWhenMeansBarelyDiffer() {
        let similar = [[1.0, 5.0, 3.0], [2.0, 4.0, 3.1]]
        guard let omega = similar.omegaSquared() else { return XCTFail("Expected a value") }
        XCTAssertLessThan(omega, 0.0)
    }

    func testOmegaSquaredRejectsWhatANOVARejects() {
        XCTAssertNil([[1.0, 2.0]].omegaSquared())
        XCTAssertNil([[1.0, 1.0], [2.0, 2.0]].omegaSquared())  // no variation within groups
        XCTAssertNil([[1.0, 2.0], []].omegaSquared())
    }

    func testANOVAUnchangedAfterRefactor() {
        guard let result = groups.oneWayANOVA() else { return XCTFail("Expected a result") }
        XCTAssertEqual(result.description, "HypothesisTest: one-way ANOVA, F = 22.782, df = (2, 12), p < 0.0001")
    }

    // MARK: - Median absolute deviation

    private let reactionTimes = [512.0, 498.0, 530.0, 545.0, 505.0, 521.0, 1480.0]

    func testMedianAbsoluteDeviationRawAndScaled() {
        XCTAssertEqual(reactionTimes.medianAbsoluteDeviation(), 16.0)
        guard let scaled = reactionTimes.medianAbsoluteDeviation(scaled: true) else {
            return XCTFail("Expected a value")
        }
        XCTAssertEqual(scaled, 23.721635496089633, accuracy: 1e-9)
    }

    func testMedianAbsoluteDeviationResistsOutlierUnlikeStandardDeviation() {
        let withoutSlowTrial = Array(reactionTimes.dropLast())
        guard let madWith = reactionTimes.medianAbsoluteDeviation(),
              let madWithout = withoutSlowTrial.medianAbsoluteDeviation(),
              let sdWith = reactionTimes.standardDeviation(),
              let sdWithout = withoutSlowTrial.standardDeviation() else {
            return XCTFail("Expected values")
        }
        XCTAssertLessThan(abs(madWith - madWithout), 5.0)
        XCTAssertGreaterThan(sdWith / sdWithout, 10.0)
    }

    func testMedianAbsoluteDeviationEdgeCases() {
        XCTAssertNil([Double]().medianAbsoluteDeviation())
        XCTAssertEqual([4.0].medianAbsoluteDeviation(), 0.0)
        XCTAssertEqual([Float(1.0), 2.0, 3.0, 4.0, 100.0].medianAbsoluteDeviation(), 1.0)
    }

    // MARK: - Release audit regressions

    // Two differences at the largest finite value overflowed the sum, which reported p = 0.
    // Of the four sign patterns, two reach the observed magnitude, so the exact p is 0.5.
    func testPairedPermutationSurvivesLargestFiniteDifferences() {
        let largest = Double.greatestFiniteMagnitude
        let first = [largest, largest]
        let second = [0.0, 0.0]
        guard let result = first.pairedPermutationTest(against: second, seed: 1) else {
            return XCTFail("pairedPermutationTest returned nil")
        }
        XCTAssertEqual(result.pValue, 0.5, accuracy: 1e-12)
        XCTAssertEqual(result.statistic, largest)
    }
}
