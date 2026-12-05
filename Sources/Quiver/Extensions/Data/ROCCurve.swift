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

// MARK: - ROC Curve

/// The receiver operating characteristic curve of a binary classifier's scores.
///
/// A classifier that outputs a score, such as a probability from
/// `LogisticRegression.predictProbabilities(_:)`, still needs a threshold before it predicts a
/// label. Each threshold trades one kind of error for the other: a low threshold catches more
/// positives but raises more false alarms. The ROC curve shows that trade at every threshold at
/// once. Each point pairs the false positive rate (the share of negatives scored at or above the
/// threshold) with the true positive rate (the share of positives scored at or above it).
///
/// The curve starts at `(0, 0)`, where nothing is predicted positive, and adds one point per
/// distinct score from highest to lowest, ending at `(1, 1)`. Samples that share a score enter
/// together, because no threshold can separate them, so tied scores produce a diagonal step.
///
/// The area under the curve, ``auc``, is the probability that a randomly chosen positive scores
/// higher than a randomly chosen negative, with ties counted as one half. A value of `0.5` means
/// the scores rank no better than chance, and `1.0` means every positive outranks every negative.
///
/// Example:
/// ```swift
/// import Quiver
///
/// let scores = [0.9, 0.8, 0.7, 0.6, 0.55, 0.4, 0.3, 0.2]
/// let actual = [1, 1, 0, 1, 0, 1, 0, 0]
///
/// if let curve = scores.rocCurve(actual: actual) {
///     print(curve)
///     // ROCCurve: 9 points, AUC 0.812 (4 positive, 4 negative)
///
///     for point in curve {
///         // plot point.falsePositiveRate against point.truePositiveRate
///     }
/// }
/// ```
///
/// > Tip: The ROC curve and AUC judge how well the scores rank samples, not whether they are
/// > well calibrated as probabilities. Pair them with `logLoss(actual:positiveLabel:)`, which
/// > rewards probabilities that match how often the positive class actually occurs.
public struct ROCCurve: Sequence, Codable, CustomStringConvertible, Equatable, Sendable {

    /// One threshold on the curve and the error rates it produces.
    public struct Point: Codable, CustomStringConvertible, Equatable, Sendable {

        /// The share of actual negatives scored at or above ``threshold``.
        public let falsePositiveRate: Double

        /// The share of actual positives scored at or above ``threshold``.
        public let truePositiveRate: Double

        /// The score at or above which samples are predicted positive, or `nil` for the starting
        /// point, where no sample is predicted positive.
        public let threshold: Double?

        public var description: String {
            let rates = "FPR \(String(format: "%.3f", falsePositiveRate)), TPR \(String(format: "%.3f", truePositiveRate))"
            guard let threshold else {
                return "Point: \(rates), no threshold"
            }
            return "Point: \(rates), threshold \(String(format: "%.3f", threshold))"
        }
    }

    public var description: String {
        let pointNoun = points.count == 1 ? "point" : "points"
        return "ROCCurve: \(points.count) \(pointNoun), AUC \(String(format: "%.3f", auc)) "
            + "(\(positiveCount) positive, \(negativeCount) negative)"
    }

    /// The points of the curve, from `(0, 0)` to `(1, 1)` in order of decreasing threshold.
    public let points: [Point]

    /// The area under the curve, in `[0, 1]`.
    public let auc: Double

    /// The number of actual positives the curve was built from.
    public let positiveCount: Int

    /// The number of actual negatives the curve was built from.
    public let negativeCount: Int

    /// The number of points on the curve.
    public var count: Int { points.count }

    /// Returns an iterator over the points of the curve.
    public func makeIterator() -> IndexingIterator<[Point]> {
        return points.makeIterator()
    }
}

// MARK: - Probability Metrics

public extension Array where Element == Double {

    /// Returns the receiver operating characteristic curve of these scores against actual labels.
    ///
    /// The calling array holds one score per sample, where a higher score means more likely to
    /// be positive. Probabilities work, and so does any other score that ranks the samples, such
    /// as `LogisticRegression.decisionFunction(_:)`. See ``ROCCurve`` for how to read the result.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let scores = [0.9, 0.8, 0.7, 0.6, 0.55, 0.4, 0.3, 0.2]
    /// let actual = [1, 1, 0, 1, 0, 1, 0, 0]
    ///
    /// if let curve = scores.rocCurve(actual: actual) {
    ///     curve.auc  // 0.8125
    /// }
    /// ```
    ///
    /// - Parameters:
    ///   - actual: The ground truth class labels, one per sample.
    ///   - positiveLabel: The label value representing the positive class. Defaults to `1`.
    /// - Returns: The curve, or `nil` if the labels contain no positives or no negatives, which
    ///   leaves one of the two rates undefined.
    /// - Complexity: O(*n* log *n*) where *n* is the number of samples.
    func rocCurve(actual: [Int], positiveLabel: Int = 1) -> ROCCurve? {
        precondition(count == actual.count,
            "Scores and actual arrays must have the same length")
        precondition(allSatisfy { $0.isFinite }, "Scores must all be finite")
        return _Metrics.rocCurve(scores: self, actual: actual, positiveLabel: positiveLabel)
    }

    /// Returns the area under the receiver operating characteristic curve of these scores.
    ///
    /// The value is the probability that a randomly chosen positive scores higher than a randomly
    /// chosen negative, with tied scores counted as one half. It summarizes how well the scores
    /// rank the samples across every threshold, so it does not depend on any one cutoff.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let scores = [0.9, 0.8, 0.7, 0.6, 0.55, 0.4, 0.3, 0.2]
    /// let actual = [1, 1, 0, 1, 0, 1, 0, 0]
    ///
    /// scores.rocAUC(actual: actual)  // 0.8125
    /// ```
    ///
    /// - Parameters:
    ///   - actual: The ground truth class labels, one per sample.
    ///   - positiveLabel: The label value representing the positive class. Defaults to `1`.
    /// - Returns: The area in `[0, 1]`, or `nil` if the labels contain no positives or no negatives.
    func rocAUC(actual: [Int], positiveLabel: Int = 1) -> Double? {
        return rocCurve(actual: actual, positiveLabel: positiveLabel)?.auc
    }

    /// Returns the log loss of these predicted probabilities against actual labels.
    ///
    /// The calling array holds the predicted probability of the positive class for each sample.
    /// Log loss is the average of `-[y·log(p) + (1 - y)·log(1 - p)]`, where `y` is 1 for a
    /// positive and 0 otherwise. It rewards confident correct predictions and punishes confident
    /// wrong ones heavily: a probability of 0.99 on a sample that turns out negative costs far
    /// more than a probability of 0.6. Lower is better. Always predicting 0.5 scores
    /// `log(2) ≈ 0.693`, a useful baseline.
    ///
    /// Probabilities are clamped to `[1e-15, 1 - 1e-15]` before taking the logarithm, so a
    /// probability of exactly 0 or 1 gives a large finite loss rather than infinity.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let probabilities = [0.9, 0.8, 0.7, 0.6, 0.55, 0.4, 0.3, 0.2]
    /// let actual        = [1, 1, 0, 1, 0, 1, 0, 0]
    ///
    /// probabilities.logLoss(actual: actual)  // ≈ 0.542
    /// ```
    ///
    /// - Parameters:
    ///   - actual: The ground truth class labels, one per sample.
    ///   - positiveLabel: The label value representing the positive class. Defaults to `1`.
    /// - Returns: The average log loss, always non-negative.
    func logLoss(actual: [Int], positiveLabel: Int = 1) -> Double {
        precondition(!isEmpty, "Probabilities array must not be empty")
        precondition(count == actual.count,
            "Probabilities and actual arrays must have the same length")
        precondition(allSatisfy { $0 >= 0.0 && $0 <= 1.0 },
            "Probabilities must all lie in [0, 1]")
        return _Metrics.logLoss(probabilities: self, actual: actual, positiveLabel: positiveLabel)
    }
}

// MARK: - Internal Computation

extension _Metrics {

    /// Probabilities are clamped this far from 0 and 1 so the logarithm stays finite.
    static let logLossClampEpsilon = 1.0e-15

    /// Computes the average binary cross-entropy of probabilities against labels.
    ///
    /// `logLoss = -(1/n) · Σ [yᵢ·log(pᵢ) + (1 - yᵢ)·log(1 - pᵢ)]`, with each `pᵢ` clamped to
    /// `[ε, 1 - ε]` for `ε = 1e-15`.
    ///
    /// - Parameters:
    ///   - probabilities: The predicted probability of the positive class for each sample.
    ///   - actual: The ground truth class labels.
    ///   - positiveLabel: Which label value represents the positive class.
    /// - Returns: The average log loss.
    static func logLoss(probabilities: [Double], actual: [Int], positiveLabel: Int) -> Double {
        let n = probabilities.count
        var sum = 0.0
        for i in 0..<n {
            let p = Swift.min(Swift.max(probabilities[i], logLossClampEpsilon), 1.0 - logLossClampEpsilon)
            if actual[i] == positiveLabel {
                sum += Foundation.log(p)
            } else {
                sum += Foundation.log(1.0 - p)
            }
        }
        return -sum / Double(n)
    }

    /// Builds the ROC curve of scores against labels and integrates its area.
    ///
    /// Sorts the samples by descending score, then walks the distinct scores, adding every
    /// sample at a score before emitting that score's point, so tied samples enter together.
    /// The area comes from the trapezoid rule over the points, which equals the rank-based
    /// probability that a positive outscores a negative with ties counted as one half.
    ///
    /// - Parameters:
    ///   - scores: One finite score per sample; higher means more likely positive.
    ///   - actual: The ground truth class labels.
    ///   - positiveLabel: Which label value represents the positive class.
    /// - Returns: The curve, or `nil` if either class is absent.
    static func rocCurve(scores: [Double], actual: [Int], positiveLabel: Int) -> ROCCurve? {
        var positiveCount = 0
        for label in actual where label == positiveLabel {
            positiveCount += 1
        }
        let negativeCount = actual.count - positiveCount
        guard positiveCount > 0, negativeCount > 0 else { return nil }

        // sortedIndices() is ascending; reverse to visit the highest scores first.
        let order = Array(scores.sortedIndices().reversed())

        var points = [ROCCurve.Point(falsePositiveRate: 0.0, truePositiveRate: 0.0, threshold: nil)]
        var truePositives = 0
        var falsePositives = 0
        var area = 0.0
        var position = 0
        while position < order.count {
            let threshold = scores[order[position]]
            // Admit every sample tied at this score before emitting the point.
            while position < order.count, scores[order[position]] == threshold {
                if actual[order[position]] == positiveLabel {
                    truePositives += 1
                } else {
                    falsePositives += 1
                }
                position += 1
            }
            let point = ROCCurve.Point(
                falsePositiveRate: Double(falsePositives) / Double(negativeCount),
                truePositiveRate: Double(truePositives) / Double(positiveCount),
                threshold: threshold
            )
            // Trapezoid between the previous point and this one.
            if let previous = points.last {
                let width = point.falsePositiveRate - previous.falsePositiveRate
                area += width * (point.truePositiveRate + previous.truePositiveRate) / 2.0
            }
            points.append(point)
        }

        return ROCCurve(
            points: points,
            auc: Swift.min(1.0, Swift.max(0.0, area)),
            positiveCount: positiveCount,
            negativeCount: negativeCount
        )
    }
}
