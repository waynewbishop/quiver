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

// MARK: - Inference Core

/// Internal computation for hypothesis tests and confidence intervals.
///
/// Each function takes plain arrays and returns a finished ``HypothesisTest`` (or the raw
/// numbers an interval needs), or `nil` when the data cannot support the test: too few
/// observations, no variation, or a value that is not finite. The public entry points on
/// `Array` and ``ContingencyTable`` are thin wrappers over these functions.
internal enum _Inference {

    // MARK: - t-tests

    /// Runs a one-sample t-test of the sample mean against a hypothesized mean.
    ///
    /// The statistic is `t = (mean - hypothesizedMean) / standardError` with `n - 1` degrees
    /// of freedom, where the standard error uses the sample standard deviation.
    ///
    /// - Parameters:
    ///   - sample: The observations. Needs at least two, all finite, with some variation.
    ///   - hypothesizedMean: The population mean under the null hypothesis.
    ///   - alternative: The direction of the alternative hypothesis.
    ///   - kind: The kind to record on the result. A paired test passes `.pairedT`.
    /// - Returns: The test result, or `nil` if the sample cannot support a t-test.
    static func oneSampleT(
        sample: [Double],
        hypothesizedMean: Double,
        alternative: HypothesisTest.Alternative,
        kind: HypothesisTest.Kind
    ) -> HypothesisTest? {
        guard hypothesizedMean.isFinite else { return nil }
        guard sample.count >= 2, sample.allSatisfy({ $0.isFinite }) else { return nil }
        guard let mean = sample.mean(),
              let standardError = sample.standardError(),
              standardError > 0.0 else {
            return nil
        }
        let statistic = (mean - hypothesizedMean) / standardError
        let degrees = Double(sample.count - 1)
        guard let pValue = symmetricPValue(
            statistic: statistic, alternative: alternative, degrees: degrees, distribution: .t
        ) else {
            return nil
        }
        return HypothesisTest(
            kind: kind, statistic: statistic, degreesOfFreedom: degrees,
            pValue: pValue, alternative: alternative
        )
    }

    /// Runs Welch's t-test of two independent sample means, without assuming equal variances.
    ///
    /// The statistic is `t = (mean1 - mean2) / √(s1²/n1 + s2²/n2)`. The degrees of freedom come
    /// from the Welch-Satterthwaite approximation, which is generally not a whole number.
    ///
    /// - Parameters:
    ///   - first: The first sample. Needs at least two finite observations.
    ///   - second: The second sample. Needs at least two finite observations.
    ///   - alternative: The direction of the alternative hypothesis about `mean1 - mean2`.
    /// - Returns: The test result, or `nil` if either sample is too small or neither varies.
    static func welchT(
        first: [Double],
        second: [Double],
        alternative: HypothesisTest.Alternative
    ) -> HypothesisTest? {
        guard first.count >= 2, second.count >= 2 else { return nil }
        guard first.allSatisfy({ $0.isFinite }), second.allSatisfy({ $0.isFinite }) else { return nil }
        guard let meanFirst = first.mean(), let meanSecond = second.mean(),
              let varianceFirst = first.variance(), let varianceSecond = second.variance() else {
            return nil
        }
        let countFirst = Double(first.count)
        let countSecond = Double(second.count)

        // Squared standard error of each mean, and of their difference.
        let termFirst = varianceFirst / countFirst
        let termSecond = varianceSecond / countSecond
        let combined = termFirst + termSecond
        guard combined > 0.0, combined.isFinite else { return nil }

        let statistic = (meanFirst - meanSecond) / combined.squareRoot()

        // Welch-Satterthwaite degrees of freedom.
        let denominator = termFirst * termFirst / (countFirst - 1.0)
            + termSecond * termSecond / (countSecond - 1.0)
        guard denominator > 0.0 else { return nil }
        let degrees = combined * combined / denominator

        guard let pValue = symmetricPValue(
            statistic: statistic, alternative: alternative, degrees: degrees, distribution: .t
        ) else {
            return nil
        }
        return HypothesisTest(
            kind: .welchT, statistic: statistic, degreesOfFreedom: degrees,
            pValue: pValue, alternative: alternative
        )
    }

    // MARK: - Correlation tests

    /// Runs a t-test of whether the Pearson correlation between two samples differs from zero.
    ///
    /// - Parameters:
    ///   - first: The first sample.
    ///   - second: The second sample, the same length as `first`.
    ///   - alternative: The direction of the alternative hypothesis about the correlation.
    /// - Returns: The test result, or `nil` for mismatched lengths, fewer than three pairs,
    ///   a value that is not finite, no variation in either sample, or a perfect correlation.
    static func pearsonCorrelationT(
        first: [Double],
        second: [Double],
        alternative: HypothesisTest.Alternative
    ) -> HypothesisTest? {
        guard first.count == second.count, first.count >= 3 else { return nil }
        guard first.allSatisfy({ $0.isFinite }), second.allSatisfy({ $0.isFinite }) else { return nil }
        guard let correlation = first.correlation(with: second) else { return nil }
        return correlationTTest(
            coefficient: correlation, count: first.count,
            alternative: alternative, kind: .pearsonCorrelationT
        )
    }

    /// Runs a t-test of whether the Spearman rank correlation between two samples differs from zero.
    ///
    /// Each sample is replaced by its ranks, with tied values sharing their average rank, and the
    /// Pearson machinery runs on the ranks. The p-value uses the same t approximation as SciPy's
    /// `spearmanr`.
    ///
    /// - Returns: The test result, or `nil` for mismatched lengths, fewer than three pairs, a
    ///   value that is not finite, no variation in either sample, or a perfect rank correlation.
    static func spearmanT(
        first: [Double],
        second: [Double],
        alternative: HypothesisTest.Alternative
    ) -> HypothesisTest? {
        guard first.count == second.count, first.count >= 3 else { return nil }
        guard let coefficient = spearmanCoefficient(first: first, second: second) else { return nil }
        return correlationTTest(
            coefficient: coefficient, count: first.count,
            alternative: alternative, kind: .spearmanT
        )
    }

    /// Returns the Spearman rank correlation: the Pearson correlation of the two rank vectors.
    ///
    /// - Returns: The coefficient in `[-1, 1]`, or `nil` for mismatched or empty input, a value
    ///   that is not finite, or no variation in either sample.
    static func spearmanCoefficient(first: [Double], second: [Double]) -> Double? {
        guard first.count == second.count, !first.isEmpty else { return nil }
        guard first.allSatisfy({ $0.isFinite }), second.allSatisfy({ $0.isFinite }) else { return nil }
        return averageRanks(first).correlation(with: averageRanks(second))
    }

    /// Returns the rank of each value, from 1 for the smallest, with ties sharing their average rank.
    ///
    /// - Parameter values: The observations. Must be finite.
    /// - Returns: One rank per value, in the original order.
    static func averageRanks(_ values: [Double]) -> [Double] {
        let order = values.indices.sorted { values[$0] < values[$1] }
        var ranks = [Double](repeating: 0.0, count: values.count)
        var start = 0
        while start < order.count {
            var end = start
            while end + 1 < order.count && values[order[end + 1]] == values[order[start]] {
                end += 1
            }
            // Positions start...end hold equal values, so each gets the mean of ranks start+1...end+1.
            let shared = Double(start + end + 2) / 2.0
            for position in start...end {
                ranks[order[position]] = shared
            }
            start = end + 1
        }
        return ranks
    }

    /// Converts a correlation coefficient into a t-test result on `count - 2` degrees of freedom.
    ///
    /// The statistic is `t = r · √((n - 2) / (1 - r²))`. Its sign follows the sign of `r`, so
    /// `.greater` asks whether the correlation is positive and `.less` whether it is negative.
    static func correlationTTest(
        coefficient: Double,
        count: Int,
        alternative: HypothesisTest.Alternative,
        kind: HypothesisTest.Kind
    ) -> HypothesisTest? {
        guard count >= 3, coefficient.isFinite else { return nil }

        // A perfect correlation makes the denominator zero and the statistic infinite.
        let remaining = 1.0 - coefficient * coefficient
        guard remaining > 0.0 else { return nil }

        let degrees = Double(count - 2)
        let statistic = coefficient * (degrees / remaining).squareRoot()
        guard let pValue = symmetricPValue(
            statistic: statistic, alternative: alternative, degrees: degrees, distribution: .t
        ) else {
            return nil
        }
        return HypothesisTest(
            kind: kind, statistic: statistic, degreesOfFreedom: degrees,
            pValue: pValue, alternative: alternative
        )
    }

    // MARK: - Fisher exact test

    /// Runs Fisher's exact test on a 2×2 table of counts.
    ///
    /// With the margins fixed, the top-left count follows a hypergeometric distribution under the
    /// null hypothesis. The one-sided p-values sum one tail of that distribution. The two-sided
    /// p-value sums every outcome that is no more likely than the observed one, with the same
    /// small tolerance SciPy uses, so equally likely outcomes count.
    ///
    /// - Parameters:
    ///   - counts: A 2×2 table, one inner array per row. No count may be negative and no row or
    ///     column may total zero.
    ///   - alternative: `.greater` tests whether the top-left count is larger than chance predicts.
    /// - Returns: The test result with the top-left count as its statistic, or `nil` for any
    ///   other shape, a negative count or an empty margin.
    static func fisherExact(
        counts: [[Int]],
        alternative: HypothesisTest.Alternative
    ) -> HypothesisTest? {
        guard counts.count == 2, counts.allSatisfy({ $0.count == 2 }) else { return nil }
        guard counts.allSatisfy({ $0.allSatisfy { $0 >= 0 } }) else { return nil }
        let topLeft = counts[0][0]
        let firstRow = counts[0][0] + counts[0][1]
        let secondRow = counts[1][0] + counts[1][1]
        let firstColumn = counts[0][0] + counts[1][0]
        let secondColumn = counts[0][1] + counts[1][1]
        let total = firstRow + secondRow
        guard firstRow > 0, secondRow > 0, firstColumn > 0, secondColumn > 0 else { return nil }

        // The top-left count can only take values the margins allow.
        let lowest = Swift.max(0, firstRow + firstColumn - total)
        let highest = Swift.min(firstRow, firstColumn)
        let logProbabilities = (lowest...highest).map {
            logHypergeometric(
                value: $0, firstRow: firstRow, firstColumn: firstColumn, total: total
            )
        }
        let observed = logProbabilities[topLeft - lowest]

        var pValue = 0.0
        for (offset, logProbability) in logProbabilities.enumerated() {
            let value = lowest + offset
            switch alternative {
            case .greater where value >= topLeft: pValue += Foundation.exp(logProbability)
            case .less where value <= topLeft: pValue += Foundation.exp(logProbability)
            case .twoSided where logProbability <= observed + 1e-7: pValue += Foundation.exp(logProbability)
            default: break
            }
        }
        return HypothesisTest(
            kind: .fisherExact, statistic: Double(topLeft), degreesOfFreedom: nil,
            pValue: Swift.min(1.0, pValue), alternative: alternative
        )
    }

    /// Returns the natural log of the hypergeometric probability of `value` in the top-left cell.
    ///
    /// The probability is `C(firstColumn, value) · C(total - firstColumn, firstRow - value) / C(total, firstRow)`,
    /// evaluated in log space so large tables do not overflow.
    private static func logHypergeometric(
        value: Int, firstRow: Int, firstColumn: Int, total: Int
    ) -> Double {
        return logChoose(firstColumn, value)
            + logChoose(total - firstColumn, firstRow - value)
            - logChoose(total, firstRow)
    }

    /// Returns the natural log of the binomial coefficient `n choose k`.
    private static func logChoose(_ n: Int, _ k: Int) -> Double {
        return Foundation.lgamma(Double(n) + 1.0)
            - Foundation.lgamma(Double(k) + 1.0)
            - Foundation.lgamma(Double(n - k) + 1.0)
    }

    // MARK: - Multiple-testing correction

    /// Adjusts a list of p-values for the number of tests run.
    ///
    /// Holm's step-down method multiplies the smallest p-value by `m`, the next by `m - 1`, and
    /// so on, then keeps the adjusted values from decreasing. It controls the chance of any false
    /// discovery. Benjamini-Hochberg multiplies the value at rank `i` by `m / i` and keeps the
    /// adjusted values from increasing as the rank grows, and it controls the false discovery
    /// rate. Both cap the result at 1 and return it in the original order.
    ///
    /// - Parameters:
    ///   - pValues: The p-values, each in `[0, 1]`.
    ///   - method: The adjustment to apply.
    /// - Returns: The adjusted p-values, or `nil` for an empty list or a value outside `[0, 1]`.
    static func adjustPValues(_ pValues: [Double], method: PValueAdjustment) -> [Double]? {
        guard !pValues.isEmpty else { return nil }
        guard pValues.allSatisfy({ $0.isFinite && $0 >= 0.0 && $0 <= 1.0 }) else { return nil }

        let count = pValues.count
        let order = pValues.indices.sorted { pValues[$0] < pValues[$1] }
        var adjusted = [Double](repeating: 0.0, count: count)

        switch method {
        case .holm:
            var running = 0.0
            for (rank, index) in order.enumerated() {
                running = Swift.max(running, Double(count - rank) * pValues[index])
                adjusted[index] = Swift.min(1.0, running)
            }
        case .benjaminiHochberg:
            var running = 1.0
            for (rank, index) in order.enumerated().reversed() {
                running = Swift.min(running, Double(count) / Double(rank + 1) * pValues[index])
                adjusted[index] = running
            }
        }
        return adjusted
    }

    // MARK: - Effect sizes

    /// Returns Cohen's d for one sample against a hypothesized mean: `(mean - hypothesizedMean) / sd`.
    ///
    /// - Returns: The standardized difference, or `nil` for fewer than two values, a value that
    ///   is not finite, or no variation.
    static func cohensDOneSample(sample: [Double], hypothesizedMean: Double) -> Double? {
        guard hypothesizedMean.isFinite else { return nil }
        guard sample.count >= 2, sample.allSatisfy({ $0.isFinite }) else { return nil }
        guard let mean = sample.mean(), let deviation = sample.standardDeviation(),
              deviation > 0.0 else {
            return nil
        }
        return (mean - hypothesizedMean) / deviation
    }

    /// Returns Cohen's d for two independent samples, using the pooled standard deviation.
    ///
    /// The pooled variance is `((n1 - 1)·s1² + (n2 - 1)·s2²) / (n1 + n2 - 2)`, and the result is
    /// `(mean1 - mean2) / pooledSD`.
    ///
    /// - Returns: The standardized difference, or `nil` if either sample has fewer than two values,
    ///   contains a value that is not finite, or neither varies.
    static func cohensDTwoSample(first: [Double], second: [Double]) -> Double? {
        guard first.count >= 2, second.count >= 2 else { return nil }
        guard first.allSatisfy({ $0.isFinite }), second.allSatisfy({ $0.isFinite }) else { return nil }
        guard let meanFirst = first.mean(), let meanSecond = second.mean(),
              let varianceFirst = first.variance(), let varianceSecond = second.variance() else {
            return nil
        }
        let degrees = Double(first.count + second.count - 2)
        let pooled = (Double(first.count - 1) * varianceFirst
            + Double(second.count - 1) * varianceSecond) / degrees
        guard pooled > 0.0, pooled.isFinite else { return nil }
        return (meanFirst - meanSecond) / pooled.squareRoot()
    }

    // MARK: - Proportion tests

    /// Runs a z-test of one sample proportion against a hypothesized proportion.
    ///
    /// The statistic is `z = (p̂ - p0) / √(p0(1 - p0)/n)`, which relies on the normal
    /// approximation to the binomial.
    ///
    /// - Parameters:
    ///   - successes: The number of successes observed.
    ///   - trials: The number of trials. Must be positive.
    ///   - hypothesizedProportion: The proportion under the null hypothesis, strictly between 0 and 1.
    ///   - alternative: The direction of the alternative hypothesis.
    /// - Returns: The test result, or `nil` for invalid counts or an out-of-range hypothesis.
    static func oneProportion(
        successes: Int,
        trials: Int,
        hypothesizedProportion: Double,
        alternative: HypothesisTest.Alternative
    ) -> HypothesisTest? {
        guard trials > 0, successes >= 0, successes <= trials else { return nil }
        guard hypothesizedProportion > 0.0, hypothesizedProportion < 1.0 else { return nil }

        let trialsDouble = Double(trials)
        let observed = Double(successes) / trialsDouble
        let standardError = (hypothesizedProportion * (1.0 - hypothesizedProportion) / trialsDouble)
            .squareRoot()
        let statistic = (observed - hypothesizedProportion) / standardError
        guard let pValue = symmetricPValue(
            statistic: statistic, alternative: alternative, degrees: 0.0, distribution: .normal
        ) else {
            return nil
        }
        return HypothesisTest(
            kind: .oneProportion, statistic: statistic, degreesOfFreedom: nil,
            pValue: pValue, alternative: alternative
        )
    }

    /// Runs a pooled z-test comparing the proportions of two independent samples.
    ///
    /// Under the null hypothesis both samples share one proportion, estimated by pooling them:
    /// `z = (p̂1 - p̂2) / √(p̂(1 - p̂)(1/n1 + 1/n2))`.
    ///
    /// - Parameters:
    ///   - successesFirst: Successes in the first sample.
    ///   - trialsFirst: Trials in the first sample. Must be positive.
    ///   - successesSecond: Successes in the second sample.
    ///   - trialsSecond: Trials in the second sample. Must be positive.
    ///   - alternative: The direction of the alternative hypothesis about `p̂1 - p̂2`.
    /// - Returns: The test result, or `nil` for invalid counts or a pooled proportion of exactly 0 or 1.
    static func twoProportion(
        successesFirst: Int,
        trialsFirst: Int,
        successesSecond: Int,
        trialsSecond: Int,
        alternative: HypothesisTest.Alternative
    ) -> HypothesisTest? {
        guard trialsFirst > 0, successesFirst >= 0, successesFirst <= trialsFirst else { return nil }
        guard trialsSecond > 0, successesSecond >= 0, successesSecond <= trialsSecond else { return nil }

        let trialsFirstDouble = Double(trialsFirst)
        let trialsSecondDouble = Double(trialsSecond)
        let proportionFirst = Double(successesFirst) / trialsFirstDouble
        let proportionSecond = Double(successesSecond) / trialsSecondDouble
        let pooled = Double(successesFirst + successesSecond) / (trialsFirstDouble + trialsSecondDouble)

        // A pooled proportion of 0 or 1 means neither sample varies, so there is no spread to test against.
        guard pooled > 0.0, pooled < 1.0 else { return nil }
        let standardError = (pooled * (1.0 - pooled) * (1.0 / trialsFirstDouble + 1.0 / trialsSecondDouble))
            .squareRoot()
        let statistic = (proportionFirst - proportionSecond) / standardError
        guard let pValue = symmetricPValue(
            statistic: statistic, alternative: alternative, degrees: 0.0, distribution: .normal
        ) else {
            return nil
        }
        return HypothesisTest(
            kind: .twoProportion, statistic: statistic, degreesOfFreedom: nil,
            pValue: pValue, alternative: alternative
        )
    }

    // MARK: - Chi-squared tests

    /// Runs a chi-squared test of independence on a table of counts.
    ///
    /// Expected counts come from the margins: `expected = rowTotal × columnTotal / grandTotal`.
    /// The statistic is `χ² = Σ (observed - expected)² / expected` with `(rows - 1)(columns - 1)`
    /// degrees of freedom. No continuity correction is applied.
    ///
    /// - Parameter counts: The observed counts, one inner array per row. Needs at least two
    ///   rows and two columns, and no row or column may total zero.
    /// - Returns: The test result, or `nil` if the table is too small or has an empty margin.
    static func chiSquaredIndependence(counts: [[Int]]) -> HypothesisTest? {
        guard counts.count >= 2, let columnCount = counts.first?.count, columnCount >= 2 else {
            return nil
        }
        guard counts.allSatisfy({ $0.count == columnCount }) else { return nil }

        var rowTotals = [Double](repeating: 0.0, count: counts.count)
        var columnTotals = [Double](repeating: 0.0, count: columnCount)
        var grandTotal = 0.0
        for (r, row) in counts.enumerated() {
            for (c, cell) in row.enumerated() {
                guard cell >= 0 else { return nil }
                let value = Double(cell)
                rowTotals[r] += value
                columnTotals[c] += value
                grandTotal += value
            }
        }
        guard grandTotal > 0.0 else { return nil }
        guard rowTotals.allSatisfy({ $0 > 0.0 }), columnTotals.allSatisfy({ $0 > 0.0 }) else {
            return nil
        }

        var statistic = 0.0
        for r in 0..<counts.count {
            for c in 0..<columnCount {
                let expected = rowTotals[r] * columnTotals[c] / grandTotal
                let difference = Double(counts[r][c]) - expected
                statistic += difference * difference / expected
            }
        }
        let degrees = Double((counts.count - 1) * (columnCount - 1))
        guard let pValue = chiSquaredUpperTail(statistic: statistic, degrees: degrees) else {
            return nil
        }
        return HypothesisTest(
            kind: .chiSquaredIndependence, statistic: statistic, degreesOfFreedom: degrees,
            pValue: pValue, alternative: nil
        )
    }

    /// Runs a chi-squared goodness-of-fit test of observed counts against hypothesized proportions.
    ///
    /// Each expected count is `total × proportion`. The statistic is
    /// `χ² = Σ (observed - expected)² / expected` with `categories - 1` degrees of freedom.
    ///
    /// - Parameters:
    ///   - observed: The observed count in each category. Needs at least two categories and a positive total.
    ///   - expectedProportions: The hypothesized share of each category, positive and summing to 1.
    ///     Pass `nil` for equal shares.
    /// - Returns: The test result, or `nil` for invalid counts or proportions.
    static func chiSquaredGoodnessOfFit(
        observed: [Int],
        expectedProportions: [Double]?
    ) -> HypothesisTest? {
        guard observed.count >= 2, observed.allSatisfy({ $0 >= 0 }) else { return nil }
        let total = Double(observed.reduce(0, +))
        guard total > 0.0 else { return nil }

        let proportions: [Double]
        if let supplied = expectedProportions {
            guard supplied.count == observed.count else { return nil }
            guard supplied.allSatisfy({ $0 > 0.0 && $0.isFinite }) else { return nil }
            let sum = supplied.reduce(0.0, +)
            guard abs(sum - 1.0) < 1e-9 else { return nil }
            proportions = supplied
        } else {
            proportions = [Double](repeating: 1.0 / Double(observed.count), count: observed.count)
        }

        var statistic = 0.0
        for (index, count) in observed.enumerated() {
            let expected = total * proportions[index]
            let difference = Double(count) - expected
            statistic += difference * difference / expected
        }
        let degrees = Double(observed.count - 1)
        guard let pValue = chiSquaredUpperTail(statistic: statistic, degrees: degrees) else {
            return nil
        }
        return HypothesisTest(
            kind: .chiSquaredGoodnessOfFit, statistic: statistic, degreesOfFreedom: degrees,
            pValue: pValue, alternative: nil
        )
    }

    // MARK: - Analysis of variance

    /// Runs a one-way analysis of variance across two or more groups.
    ///
    /// The F statistic is the variation between group means divided by the variation within
    /// groups: `F = (SSB / (k - 1)) / (SSW / (N - k))`, with `k - 1` and `N - k` degrees of freedom.
    ///
    /// - Parameter groups: One array of observations per group. Needs at least two groups, none
    ///   empty, all values finite, more observations in total than groups, and some variation
    ///   within the groups.
    /// - Returns: The test result, or `nil` if the groups cannot support the test.
    static func oneWayANOVA(groups: [[Double]]) -> HypothesisTest? {
        guard let components = anovaComponents(groups: groups) else { return nil }
        let statistic = (components.sumSquaresBetween / components.degreesBetween)
            / components.meanSquareWithin
        guard statistic.isFinite,
              let pValue = Distributions._fUpperTail(
                x: statistic, df1: components.degreesBetween, df2: components.degreesWithin
              ) else {
            return nil
        }
        return HypothesisTest(
            kind: .oneWayANOVA, statistic: statistic, degreesOfFreedom: components.degreesBetween,
            denominatorDegreesOfFreedom: components.degreesWithin, pValue: pValue, alternative: nil
        )
    }

    /// Returns omega squared, the share of total variance explained by group membership.
    ///
    /// The estimate is `ω² = (SSB - (k - 1)·MSW) / (SST + MSW)`, where `SST = SSB + SSW`. It
    /// subtracts the between-group variation that chance alone would produce, so it is less
    /// biased upward than eta squared (`SSB / SST`) in small samples. When the group means
    /// differ by less than chance would predict, the estimate is negative.
    ///
    /// - Parameter groups: One array of observations per group, with the same requirements as
    ///   `oneWayANOVA(groups:)`.
    /// - Returns: Omega squared, at most 1, or `nil` if the groups cannot support the analysis.
    static func omegaSquared(groups: [[Double]]) -> Double? {
        guard let components = anovaComponents(groups: groups) else { return nil }
        let sumSquaresTotal = components.sumSquaresBetween + components.sumSquaresWithin
        let numerator = components.sumSquaresBetween
            - components.degreesBetween * components.meanSquareWithin
        let denominator = sumSquaresTotal + components.meanSquareWithin
        guard denominator > 0.0 else { return nil }
        let value = numerator / denominator
        return value.isFinite ? value : nil
    }

    /// The sums of squares and degrees of freedom a one-way analysis of variance is built from.
    struct ANOVAComponents {
        /// Variation of the group means around the grand mean, weighted by group size.
        let sumSquaresBetween: Double
        /// Variation of the observations around their own group mean.
        let sumSquaresWithin: Double
        /// `k - 1` for `k` groups.
        let degreesBetween: Double
        /// `N - k` for `N` observations in `k` groups.
        let degreesWithin: Double

        /// The within-group mean square, `SSW / (N - k)`.
        var meanSquareWithin: Double {
            sumSquaresWithin / degreesWithin
        }
    }

    /// Partitions the variation in a set of groups into between-group and within-group parts.
    ///
    /// - Parameter groups: One array of observations per group. Needs at least two groups, none
    ///   empty, all values finite, more observations in total than groups, and some variation
    ///   within the groups.
    /// - Returns: The sums of squares and degrees of freedom, or `nil` if the groups cannot
    ///   support an analysis of variance.
    static func anovaComponents(groups: [[Double]]) -> ANOVAComponents? {
        guard groups.count >= 2 else { return nil }
        guard groups.allSatisfy({ !$0.isEmpty && $0.allSatisfy({ $0.isFinite }) }) else { return nil }

        let groupCount = groups.count
        let total = groups.reduce(0) { $0 + $1.count }
        guard total > groupCount else { return nil }

        var grandSum = 0.0
        for group in groups {
            grandSum += group.reduce(0.0, +)
        }
        let grandMean = grandSum / Double(total)

        var sumSquaresBetween = 0.0
        var sumSquaresWithin = 0.0
        for group in groups {
            let groupMean = group.reduce(0.0, +) / Double(group.count)
            let offset = groupMean - grandMean
            sumSquaresBetween += Double(group.count) * offset * offset
            for value in group {
                let deviation = value - groupMean
                sumSquaresWithin += deviation * deviation
            }
        }

        let components = ANOVAComponents(
            sumSquaresBetween: sumSquaresBetween,
            sumSquaresWithin: sumSquaresWithin,
            degreesBetween: Double(groupCount - 1),
            degreesWithin: Double(total - groupCount)
        )

        // Without variation inside the groups the F ratio is undefined (or infinite).
        guard components.meanSquareWithin > 0.0, components.meanSquareWithin.isFinite else {
            return nil
        }
        return components
    }

    // MARK: - Permutation tests

    /// Runs a sign-flip permutation test of the mean of paired differences against zero.
    ///
    /// Under the null hypothesis the two conditions are exchangeable within each pair, so each
    /// difference is equally likely to carry either sign. The test compares the observed sum of
    /// differences with the sums produced by flipping signs. When `2ⁿ` is no larger than
    /// `iterations`, every sign pattern is enumerated and the p-value is exact. Otherwise
    /// `iterations` random patterns are drawn with the seeded generator and the p-value is
    /// `(count + 1) / (iterations + 1)`, which counts the observed pattern as one of the draws
    /// and can never be zero.
    ///
    /// Sums are compared with a relative tolerance of `1e-12 · Σ|dᵢ|`, so sign patterns that tie
    /// the observed value in exact arithmetic are not lost to rounding.
    ///
    /// - Parameters:
    ///   - differences: The paired differences. Needs at least two, all finite, not all zero.
    ///   - alternative: The direction of the alternative hypothesis about the mean difference.
    ///   - iterations: The number of random sign patterns for the Monte Carlo case. Must be positive.
    ///   - seed: The seed for the random sign patterns.
    /// - Returns: The test result with the mean difference as its statistic, or `nil` if the
    ///   differences cannot support the test.
    static func pairedPermutation(
        differences: [Double],
        alternative: HypothesisTest.Alternative,
        iterations: Int,
        seed: UInt64
    ) -> HypothesisTest? {
        let n = differences.count
        guard n >= 2, iterations > 0, differences.allSatisfy({ $0.isFinite }) else { return nil }

        // With every difference zero, every sign pattern gives the same sum.
        let largest = differences.reduce(0.0) { Swift.max($0, abs($1)) }
        guard largest > 0.0 else { return nil }

        // Correctness: two differences near Double.greatestFiniteMagnitude overflow when summed,
        // and the infinite sum reported p = 0 where the exact answer is 0.5. Dividing by the power
        // of two at the largest difference's binary exponent is exact, puts every value at or below
        // 2 in magnitude, and leaves the comparisons between sums unchanged.
        let scale = Double(sign: .plus, exponent: largest.exponent, significand: 1.0)
        let scaled = differences.map { $0 / scale }

        var observedSum = 0.0
        var absoluteSum = 0.0
        for difference in scaled {
            observedSum += difference
            absoluteSum += abs(difference)
        }
        let tolerance = 1e-12 * absoluteSum

        // Returns whether a permuted sum is at least as extreme as the observed one.
        func isAtLeastAsExtreme(_ permutedSum: Double) -> Bool {
            switch alternative {
            case .twoSided: return abs(permutedSum) >= abs(observedSum) - tolerance
            case .greater: return permutedSum >= observedSum - tolerance
            case .less: return permutedSum <= observedSum + tolerance
            }
        }

        let pValue: Double
        // n < 62 keeps the shift in range; the exact path runs only when it is no larger
        // than the Monte Carlo budget.
        if n < 62, (1 << n) <= iterations {
            let patternCount = 1 << n
            var extremeCount = 0
            for pattern in 0..<patternCount {
                var permutedSum = 0.0
                for i in 0..<n {
                    let flipped = (pattern >> i) & 1 == 1
                    permutedSum += flipped ? -scaled[i] : scaled[i]
                }
                if isAtLeastAsExtreme(permutedSum) {
                    extremeCount += 1
                }
            }
            pValue = Double(extremeCount) / Double(patternCount)
        } else {
            var generator = SeededRandomNumberGenerator(seed: seed)
            var extremeCount = 0
            for _ in 0..<iterations {
                var permutedSum = 0.0
                for i in 0..<n {
                    let flipped = Bool.random(using: &generator)
                    permutedSum += flipped ? -scaled[i] : scaled[i]
                }
                if isAtLeastAsExtreme(permutedSum) {
                    extremeCount += 1
                }
            }
            pValue = Double(extremeCount + 1) / Double(iterations + 1)
        }

        return HypothesisTest(
            kind: .pairedPermutation, statistic: observedSum / Double(n) * scale, degreesOfFreedom: nil,
            pValue: Swift.min(1.0, pValue), alternative: alternative
        )
    }

    // MARK: - Tails

    /// The symmetric reference distributions used by the t and z tests.
    enum SymmetricDistribution {
        case t
        case normal
    }

    /// Converts a statistic from a symmetric distribution into a p-value for the chosen alternative.
    ///
    /// Each branch reads a lower tail directly rather than computing `1 - cdf`, so very small
    /// p-values keep their precision: two-sided is `2·P(T ≤ -|t|)`, "greater" is `P(T ≤ -t)`,
    /// and "less" is `P(T ≤ t)`.
    ///
    /// - Parameters:
    ///   - statistic: The test statistic.
    ///   - alternative: The direction of the alternative hypothesis.
    ///   - degrees: The degrees of freedom, used only for the t-distribution.
    ///   - distribution: The reference distribution.
    /// - Returns: The p-value in `[0, 1]`, or `nil` if the distribution function fails.
    static func symmetricPValue(
        statistic: Double,
        alternative: HypothesisTest.Alternative,
        degrees: Double,
        distribution: SymmetricDistribution
    ) -> Double? {
        guard statistic.isFinite else { return nil }
        let lowerTailPoint: Double
        switch alternative {
        case .twoSided: lowerTailPoint = -abs(statistic)
        case .greater: lowerTailPoint = -statistic
        case .less: lowerTailPoint = statistic
        }

        let lowerTail: Double?
        switch distribution {
        case .t:
            lowerTail = Distributions.t.cdf(x: lowerTailPoint, df: degrees)
        case .normal:
            lowerTail = Distributions.normal.cdf(x: lowerTailPoint, mean: 0.0, standardDeviation: 1.0)
        }
        guard let tail = lowerTail else { return nil }
        let value = alternative == .twoSided ? 2.0 * tail : tail
        return Swift.min(1.0, Swift.max(0.0, value))
    }

    /// Returns the upper-tail probability of a chi-squared statistic: `P(χ² ≥ statistic)`.
    ///
    /// - Parameters:
    ///   - statistic: The chi-squared statistic.
    ///   - degrees: The degrees of freedom. Must be positive.
    /// - Returns: The upper-tail probability, or `nil` if the computation fails.
    static func chiSquaredUpperTail(statistic: Double, degrees: Double) -> Double? {
        guard statistic.isFinite, degrees > 0.0 else { return nil }
        guard let tail = Distributions._regularizedIncompleteGammaQ(a: 0.5 * degrees, x: 0.5 * statistic) else {
            return nil
        }
        return Swift.min(1.0, Swift.max(0.0, tail))
    }
}
