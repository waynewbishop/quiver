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

/// Reference values use SciPy's `norm.ppf` on the corrected rates.
final class SignalDetectionTests: XCTestCase {

    func testLogLinearMatchesReference() {
        let result = SignalDetection(hits: 32, misses: 8, falseAlarms: 6, correctRejections: 34)
        XCTAssertEqual(result.correction, .logLinear)
        XCTAssertEqual(result.hitRate, 0.8)
        XCTAssertEqual(result.falseAlarmRate, 0.15)
        XCTAssertEqual(result.adjustedHitRate, 0.7926829268292683, accuracy: 1e-12)
        XCTAssertEqual(result.adjustedFalseAlarmRate, 0.15853658536585366, accuracy: 1e-12)
        XCTAssertEqual(result.dPrime, 1.8162562595502496, accuracy: 1e-7)
        XCTAssertEqual(result.criterion, 0.09236241584419036, accuracy: 1e-7)
    }

    func testExtremesOnlyMatchesHandCalculationForOrdinaryRates() {
        let result = SignalDetection(
            hits: 32, misses: 8, falseAlarms: 6, correctRejections: 34, correction: .extremesOnly
        )
        XCTAssertEqual(result.adjustedHitRate, 0.8)
        XCTAssertEqual(result.adjustedFalseAlarmRate, 0.15)
        XCTAssertEqual(result.dPrime, 1.8780546230667037, accuracy: 1e-7)
        XCTAssertEqual(result.criterion, 0.09740607796043754, accuracy: 1e-7)
    }

    func testPerfectPerformanceStaysFinite() {
        let logLinear = SignalDetection(hits: 20, misses: 0, falseAlarms: 0, correctRejections: 20)
        XCTAssertEqual(logLinear.dPrime, 3.9615047932945577, accuracy: 1e-7)
        XCTAssertEqual(logLinear.criterion, 0.0, accuracy: 1e-9)

        let extremes = SignalDetection(
            hits: 20, misses: 0, falseAlarms: 0, correctRejections: 20, correction: .extremesOnly
        )
        XCTAssertEqual(extremes.adjustedHitRate, 0.975)
        XCTAssertEqual(extremes.adjustedFalseAlarmRate, 0.025)
        XCTAssertEqual(extremes.dPrime, 3.9199279690801085, accuracy: 1e-7)
        XCTAssertTrue(extremes.dPrime.isFinite)
    }

    func testChanceAndBias() {
        // Equal hit and false-alarm rates: no sensitivity, whatever the bias.
        let chance = SignalDetection(hits: 15, misses: 5, falseAlarms: 15, correctRejections: 5)
        XCTAssertEqual(chance.dPrime, 0.0, accuracy: 1e-12)
        XCTAssertLessThan(chance.criterion, 0.0)  // says "yes" often: liberal

        let conservative = SignalDetection(hits: 8, misses: 12, falseAlarms: 1, correctRejections: 19)
        XCTAssertGreaterThan(conservative.criterion, 0.0)
    }

    func testDescriptionEquatableCodable() throws {
        let result = SignalDetection(hits: 32, misses: 8, falseAlarms: 6, correctRejections: 34)
        XCTAssertEqual(result.description,
            "SignalDetection: d′ = 1.816, c = 0.092 (hit rate 0.800, false-alarm rate 0.150)")
        XCTAssertEqual(result, SignalDetection(hits: 32, misses: 8, falseAlarms: 6, correctRejections: 34))
        XCTAssertNotEqual(result, SignalDetection(
            hits: 32, misses: 8, falseAlarms: 6, correctRejections: 34, correction: .extremesOnly
        ))
        let decoded = try JSONDecoder().decode(SignalDetection.self, from: JSONEncoder().encode(result))
        XCTAssertEqual(decoded, result)
    }

    func testCellsMatchConfusionMatrixReading() {
        // Hits and false alarms are the true and false positives of a "yes" classifier.
        let said = [1, 1, 1, 0, 1, 0, 0, 0]
        let signal = [1, 1, 0, 1, 1, 0, 0, 0]
        let matrix = said.confusionMatrix(actual: signal)
        let result = SignalDetection(
            hits: matrix.truePositives, misses: matrix.falseNegatives,
            falseAlarms: matrix.falsePositives, correctRejections: matrix.trueNegatives
        )
        XCTAssertEqual(result.hitRate, matrix.recall ?? -1.0, accuracy: 1e-12)
    }
}
