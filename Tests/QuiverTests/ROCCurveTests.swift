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

/// Covers `ROCCurve`, `rocAUC(actual:positiveLabel:)`, and `logLoss(actual:positiveLabel:)`.
/// Reference values come from scikit-learn 1.8 (`roc_curve` with `drop_intermediate=False`,
/// `roc_auc_score`, `log_loss`).
final class ROCCurveTests: XCTestCase {

    private let scores = [0.9, 0.8, 0.7, 0.6, 0.55, 0.4, 0.3, 0.2]
    private let actual = [1, 1, 0, 1, 0, 1, 0, 0]

    // MARK: - Curve

    func testCurvePointsMatchReference() {
        guard let curve = scores.rocCurve(actual: actual) else { return XCTFail("Expected a curve") }
        XCTAssertEqual(curve.points.map { $0.falsePositiveRate },
                       [0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 1.0])
        XCTAssertEqual(curve.points.map { $0.truePositiveRate },
                       [0.0, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0])
        XCTAssertNil(curve.points[0].threshold)
        XCTAssertEqual(curve.points[1].threshold, 0.9)
        XCTAssertEqual(curve.auc, 0.8125, accuracy: 1e-12)
        XCTAssertEqual(curve.positiveCount, 4)
        XCTAssertEqual(curve.negativeCount, 4)
    }

    func testTiedScoresEnterTogether() {
        let tiedScores = [0.9, 0.7, 0.7, 0.5, 0.5, 0.5, 0.2, 0.1]
        let tiedActual = [1, 1, 0, 1, 0, 0, 1, 0]
        guard let curve = tiedScores.rocCurve(actual: tiedActual) else { return XCTFail("Expected a curve") }
        XCTAssertEqual(curve.points.map { $0.falsePositiveRate }, [0.0, 0.0, 0.25, 0.75, 0.75, 1.0])
        XCTAssertEqual(curve.points.map { $0.truePositiveRate }, [0.0, 0.25, 0.5, 0.75, 1.0, 1.0])
        XCTAssertEqual(curve.points.compactMap { $0.threshold }, [0.9, 0.7, 0.5, 0.2, 0.1])
        XCTAssertEqual(curve.auc, 0.65625, accuracy: 1e-12)
    }

    func testAUCEqualsRankProbability() {
        // AUC = P(positive outscores negative), ties counted as one half.
        let tiedScores = [0.9, 0.7, 0.7, 0.5, 0.5, 0.5, 0.2, 0.1]
        let tiedActual = [1, 1, 0, 1, 0, 0, 1, 0]
        var wins = 0.0
        var pairs = 0.0
        for i in 0..<tiedScores.count where tiedActual[i] == 1 {
            for j in 0..<tiedScores.count where tiedActual[j] == 0 {
                pairs += 1.0
                if tiedScores[i] > tiedScores[j] { wins += 1.0 }
                if tiedScores[i] == tiedScores[j] { wins += 0.5 }
            }
        }
        XCTAssertEqual(tiedScores.rocAUC(actual: tiedActual) ?? -1.0, wins / pairs, accuracy: 1e-12)
    }

    func testPerfectAndReversedRanking() {
        let labels = [0, 0, 1, 1]
        XCTAssertEqual([0.1, 0.2, 0.8, 0.9].rocAUC(actual: labels), 1.0)
        XCTAssertEqual([0.9, 0.8, 0.2, 0.1].rocAUC(actual: labels), 0.0)
        XCTAssertEqual([0.5, 0.5, 0.5, 0.5].rocAUC(actual: labels), 0.5)
    }

    func testPositiveLabelSelectsClass() {
        let labels = actual.map { $0 == 1 ? 7 : 3 }
        XCTAssertEqual(scores.rocAUC(actual: labels, positiveLabel: 7), 0.8125)
        XCTAssertEqual(scores.rocAUC(actual: labels, positiveLabel: 3) ?? -1.0, 1.0 - 0.8125, accuracy: 1e-12)
    }

    func testSingleClassReturnsNil() {
        XCTAssertNil([0.2, 0.4].rocCurve(actual: [1, 1]))
        XCTAssertNil([0.2, 0.4].rocAUC(actual: [0, 0]))
    }

    func testSequenceDescriptionAndEquatable() throws {
        guard let curve = scores.rocCurve(actual: actual),
              let other = [0.1, 0.9].rocCurve(actual: [0, 1]) else {
            return XCTFail("Expected curves")
        }
        var visited = 0
        for _ in curve { visited += 1 }
        XCTAssertEqual(visited, curve.count)
        XCTAssertEqual(curve.description, "ROCCurve: 9 points, AUC 0.812 (4 positive, 4 negative)")
        XCTAssertEqual(curve.points[0].description, "Point: FPR 0.000, TPR 0.000, no threshold")
        XCTAssertEqual(curve.points[1].description, "Point: FPR 0.000, TPR 0.250, threshold 0.900")
        XCTAssertEqual(curve, scores.rocCurve(actual: actual))
        XCTAssertNotEqual(curve, other)

        let decoded = try JSONDecoder().decode(ROCCurve.self, from: JSONEncoder().encode(curve))
        XCTAssertEqual(decoded, curve)
    }

    // MARK: - Log loss

    func testLogLossMatchesReference() {
        XCTAssertEqual(scores.logLoss(actual: actual), 0.5422399273011039, accuracy: 1e-12)
        let tiedScores = [0.9, 0.7, 0.7, 0.5, 0.5, 0.5, 0.2, 0.1]
        let tiedActual = [1, 1, 0, 1, 0, 0, 1, 0]
        XCTAssertEqual(tiedScores.logLoss(actual: tiedActual), 0.6825310292117821, accuracy: 1e-12)
    }

    func testLogLossCoinFlipBaseline() {
        XCTAssertEqual([0.5, 0.5, 0.5].logLoss(actual: [1, 0, 1]), Foundation.log(2.0), accuracy: 1e-12)
    }

    func testLogLossStaysFiniteAtExtremes() {
        let confidentlyWrong = [0.0, 1.0].logLoss(actual: [1, 0])
        XCTAssertTrue(confidentlyWrong.isFinite)
        // Each term is about -log(1e-15) ≈ 34.5; rounding near 1 shifts the second slightly.
        XCTAssertEqual(confidentlyWrong, -Foundation.log(1.0e-15), accuracy: 0.01)
        XCTAssertEqual([1.0, 0.0].logLoss(actual: [1, 0]), 0.0, accuracy: 1e-12)
    }

    func testLogLossMatchesLogisticRegressionPipeline() throws {
        // The probabilities a fitted model produces score lower than a coin flip.
        let features: [[Double]] = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0]]
        let labels = [0, 0, 0, 1, 0, 1, 1, 1]
        let model = try LogisticRegression.fit(features: features, labels: labels)
        let probabilities = model.predictProbabilities(features)
        XCTAssertLessThan(probabilities.logLoss(actual: labels), Foundation.log(2.0))
        XCTAssertGreaterThan(probabilities.rocAUC(actual: labels) ?? 0.0, 0.9)
    }
}
