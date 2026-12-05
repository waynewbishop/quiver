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

// MARK: - t-tests and Confidence Intervals

public extension Array where Element == Double {

    /// Runs a one-sample t-test of the mean against a hypothesized value.
    ///
    /// The test asks whether the sample mean is far enough from `hypothesizedMean`, measured
    /// in standard errors, that chance variation in the sample is an unlikely explanation. The
    /// statistic is `t = (mean - hypothesizedMean) / standardError` with `n - 1` degrees of
    /// freedom, and the p-value comes from the t-distribution.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let sessionSeconds = [245.0, 252.0, 238.0, 261.0, 247.0,
    ///                       255.0, 249.0, 258.0, 244.0, 251.0]
    ///
    /// // Is the average session different from the 240-second baseline?
    /// if let result = sessionSeconds.tTest(against: 240.0) {
    ///     print(result)
    ///     // HypothesisTest: one-sample t-test, t = 4.575, df = 9, p = 0.0013
    /// }
    ///
    /// // Is it longer than the baseline? Only the upper tail counts.
    /// let longer = sessionSeconds.tTest(against: 240.0, alternative: .greater)
    /// longer?.pValue  // ≈ 0.00067, half the two-sided value
    /// ```
    ///
    /// - Parameters:
    ///   - hypothesizedMean: The population mean under the null hypothesis.
    ///   - alternative: The direction of the alternative hypothesis. Defaults to `.twoSided`.
    /// - Returns: The test result, or `nil` if the array has fewer than two elements, contains a
    ///   value that is not finite, or has no variation (every value identical).
    func tTest(
        against hypothesizedMean: Double,
        alternative: HypothesisTest.Alternative = .twoSided
    ) -> HypothesisTest? {
        return _Inference.oneSampleT(
            sample: self, hypothesizedMean: hypothesizedMean,
            alternative: alternative, kind: .oneSampleT
        )
    }

    /// Runs Welch's t-test comparing the means of two independent samples.
    ///
    /// Welch's test does not assume the two groups share a variance, so it is the safe default
    /// when comparing groups of different sizes or spreads. The statistic is
    /// `t = (mean1 - mean2) / √(s1²/n1 + s2²/n2)`, and the degrees of freedom come from the
    /// Welch-Satterthwaite approximation, so they are usually not a whole number.
    ///
    /// The alternative describes `self` relative to `other`: `.greater` means the mean of this
    /// array is larger than the mean of `other`.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let oldRoute = [27.1, 22.4, 25.3, 24.8, 26.0, 23.9, 25.5, 24.1]
    /// let newRoute = [29.0, 31.2, 27.8, 30.5, 28.9, 32.1, 29.7]
    ///
    /// if let result = oldRoute.welchTTest(against: newRoute) {
    ///     print(result)
    ///     // HypothesisTest: Welch t-test, t = -6.612, df = 12.62, p < 0.0001
    ///
    ///     result.rejectsNullHypothesis()  // true
    /// }
    /// ```
    ///
    /// - Parameters:
    ///   - other: The second sample.
    ///   - alternative: The direction of the alternative hypothesis about `mean(self) - mean(other)`.
    ///     Defaults to `.twoSided`.
    /// - Returns: The test result, or `nil` if either array has fewer than two elements, contains
    ///   a value that is not finite, or neither array has any variation.
    func welchTTest(
        against other: [Double],
        alternative: HypothesisTest.Alternative = .twoSided
    ) -> HypothesisTest? {
        return _Inference.welchT(first: self, second: other, alternative: alternative)
    }

    /// Runs a paired t-test on two matched measurements of the same subjects.
    ///
    /// Each element of `self` is paired with the element of `other` at the same index, such as
    /// one student's score before and after a course, or two models scored on the same test
    /// split. The test works on the differences `self - other` and asks whether their mean is
    /// distinguishable from zero. Pairing removes the variation between subjects, which makes
    /// the test far more sensitive than comparing the two groups as if they were independent.
    ///
    /// The alternative describes `self` relative to `other`: `.greater` means `self` tends to
    /// be larger than `other`.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let before = [88.0, 72.0, 95.0, 81.0, 90.0, 76.0, 84.0, 91.0]
    /// let after  = [90.0, 75.0, 96.0, 85.0, 89.0, 80.0, 88.0, 94.0]
    ///
    /// // Did scores improve? The one-sided alternative says `after` is larger.
    /// if let result = after.pairedTTest(against: before, alternative: .greater) {
    ///     print(result)
    ///     // HypothesisTest: paired t-test, t = 3.989, df = 7, p = 0.0026
    /// }
    /// ```
    ///
    /// - Parameters:
    ///   - other: The matched measurements. Must have the same count as `self`.
    ///   - alternative: The direction of the alternative hypothesis about the mean of `self - other`.
    ///     Defaults to `.twoSided`.
    /// - Returns: The test result, or `nil` if the arrays differ in length, have fewer than two
    ///   pairs, contain a value that is not finite, or the differences are all identical.
    func pairedTTest(
        against other: [Double],
        alternative: HypothesisTest.Alternative = .twoSided
    ) -> HypothesisTest? {
        guard self.count == other.count else { return nil }
        var differences = [Double]()
        differences.reserveCapacity(self.count)
        for index in 0..<self.count {
            differences.append(self[index] - other[index])
        }
        return _Inference.oneSampleT(
            sample: differences, hypothesizedMean: 0.0,
            alternative: alternative, kind: .pairedT
        )
    }

    /// Tests whether the mean of paired differences differs from zero by flipping signs.
    ///
    /// Each element of this array is paired with the element of `other` at the same index, and
    /// the test works on the differences `self[i] - other[i]`. If the two conditions made no
    /// difference, the label on each pair would be arbitrary, so each difference would be just as
    /// likely to carry the opposite sign. The test flips signs many times and asks how often the
    /// mean difference comes out at least as extreme as the one we observed. Unlike
    /// `pairedTTest(against:alternative:)`, it makes no assumption that the differences follow a
    /// normal distribution.
    ///
    /// When there are few enough pairs that every sign pattern fits within `iterations`, the test
    /// enumerates all `2ⁿ` patterns and the p-value is exact. Otherwise it draws `iterations`
    /// random patterns with the seeded generator, so the same `seed` always returns the same
    /// p-value. The statistic on the result is the mean difference itself, in the units of the
    /// measurements.
    ///
    /// This exact test requires all `2ⁿ` sign patterns to be equally likely under the null
    /// hypothesis. Independently randomizing the condition order for each subject can justify
    /// that reference distribution. A fixed counterbalancing scheme alone does not; a test should
    /// then follow the actual assignment scheme.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let before = [88.0, 72.0, 95.0, 81.0, 90.0, 76.0, 84.0, 91.0]
    /// let after  = [90.0, 75.0, 96.0, 85.0, 89.0, 80.0, 88.0, 94.0]
    ///
    /// if let result = after.pairedPermutationTest(against: before, seed: 42) {
    ///     print(result)
    ///     // HypothesisTest: paired permutation test, d̄ = 2.500, p = 0.0234
    /// }
    /// ```
    ///
    /// Eight pairs give 256 sign patterns, fewer than the default 10,000 iterations, so this
    /// p-value is exact and the seed has no effect.
    ///
    /// - Parameters:
    ///   - other: The matched measurements. Must have the same count as `self`.
    ///   - alternative: The direction of the alternative hypothesis about the mean of `self - other`.
    ///     Defaults to `.twoSided`.
    ///   - iterations: The number of random sign patterns to draw when the exact enumeration is
    ///     larger. Defaults to 10,000.
    ///   - seed: A `UInt64` seed for reproducible sign patterns.
    /// - Returns: The test result, or `nil` if the arrays differ in length, have fewer than two
    ///   pairs, contain a value that is not finite, every difference is zero, or `iterations` is
    ///   not positive.
    func pairedPermutationTest(
        against other: [Double],
        alternative: HypothesisTest.Alternative = .twoSided,
        iterations: Int = 10_000,
        seed: UInt64
    ) -> HypothesisTest? {
        guard self.count == other.count else { return nil }
        var differences = [Double]()
        differences.reserveCapacity(self.count)
        for index in 0..<self.count {
            differences.append(self[index] - other[index])
        }
        return _Inference.pairedPermutation(
            differences: differences, alternative: alternative,
            iterations: iterations, seed: seed
        )
    }

    /// Tests whether the Pearson correlation between two samples differs from zero.
    ///
    /// The `correlation(with:)` method reports how strongly two arrays move together. This test
    /// asks whether a correlation that size could plausibly be chance in a sample this small. The
    /// statistic is `t = r · √((n - 2) / (1 - r²))` with `n - 2` degrees of freedom, and the
    /// p-value comes from the t-distribution. The result matches SciPy's `pearsonr`.
    ///
    /// The alternative describes the correlation itself: `.greater` asks whether it is positive
    /// and `.less` whether it is negative.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let hoursStudied = [2.0, 3.5, 4.0, 5.5, 6.0, 7.5, 8.0, 9.5]
    /// let examScore    = [52.0, 58.0, 55.0, 66.0, 63.0, 74.0, 70.0, 81.0]
    ///
    /// hoursStudied.correlation(with: examScore)  // ≈ 0.9638
    ///
    /// if let result = hoursStudied.correlationTest(with: examScore) {
    ///     print(result)
    ///     // HypothesisTest: Pearson correlation test, t = 8.849, df = 6, p = 0.0001
    ///
    ///     result.rejectsNullHypothesis()  // true
    /// }
    /// ```
    ///
    /// A significant correlation says the relationship is unlikely to be chance. It does not say
    /// the relationship is large, or that one variable causes the other.
    ///
    /// This is a test of Pearson's r, so it assumes the relationship is roughly linear and is
    /// sensitive to outliers and heavy skew. For counts or measurements with a long tail, the
    /// rank-based `spearmanTest(with:alternative:)` is the better fit.
    ///
    /// - Parameters:
    ///   - other: The second sample, with the same number of elements as this array.
    ///   - alternative: The direction of the alternative hypothesis about the correlation.
    ///     Defaults to `.twoSided`.
    /// - Returns: The test result, or `nil` if the arrays differ in length, have fewer than three
    ///   pairs, contain a value that is not finite, either has no variation, or the correlation
    ///   is exactly 1 or -1.
    func correlationTest(
        with other: [Double],
        alternative: HypothesisTest.Alternative = .twoSided
    ) -> HypothesisTest? {
        return _Inference.pearsonCorrelationT(first: self, second: other, alternative: alternative)
    }

    /// Returns the Spearman rank correlation between two samples.
    ///
    /// Each sample is replaced by its ranks, with tied values sharing their average rank, and the
    /// Pearson correlation of the ranks is returned. Unlike `correlation(with:)`, it measures any
    /// steadily rising or falling relationship, not only a straight line, and one extreme value
    /// moves it no more than any other. The result matches SciPy's `spearmanr`.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let first  = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    /// let second = [2.0, 1.0, 4.0, 3.0, 7.0, 8.0, 6.0, 5.0]
    ///
    /// first.spearmanCorrelation(with: second)  // ≈ 0.7381
    /// ```
    ///
    /// - Parameter other: The second sample, with the same number of elements as this array.
    /// - Returns: The coefficient in `[-1, 1]`, or `nil` if the arrays differ in length, are empty,
    ///   contain a value that is not finite, or either has no variation.
    func spearmanCorrelation(with other: [Double]) -> Double? {
        return _Inference.spearmanCoefficient(first: self, second: other)
    }

    /// Tests whether the Spearman rank correlation between two samples differs from zero.
    ///
    /// This is the rank-based counterpart of `correlationTest(with:alternative:)`. It suits data
    /// with outliers, a long tail, or only an ordering, such as ratings. The statistic is
    /// `t = ρ · √((n - 2) / (1 - ρ²))` on `n - 2` degrees of freedom, the same approximation
    /// SciPy's `spearmanr` uses for its p-value, so it is least precise for very small samples.
    ///
    /// The alternative describes the correlation itself: `.greater` asks whether it is positive
    /// and `.less` whether it is negative.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let first  = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    /// let second = [2.0, 1.0, 4.0, 3.0, 7.0, 8.0, 6.0, 5.0]
    ///
    /// if let result = first.spearmanTest(with: second) {
    ///     print(result)
    ///     // HypothesisTest: Spearman correlation test, t = 2.680, df = 6, p = 0.0366
    /// }
    /// ```
    ///
    /// - Parameters:
    ///   - other: The second sample, with the same number of elements as this array.
    ///   - alternative: The direction of the alternative hypothesis. Defaults to `.twoSided`.
    /// - Returns: The test result, or `nil` if the arrays differ in length, have fewer than three
    ///   pairs, contain a value that is not finite, either has no variation, or the rank
    ///   correlation is exactly 1 or -1.
    func spearmanTest(
        with other: [Double],
        alternative: HypothesisTest.Alternative = .twoSided
    ) -> HypothesisTest? {
        return _Inference.spearmanT(first: self, second: other, alternative: alternative)
    }

    /// Returns Cohen's d for the mean of this sample against a hypothesized value.
    ///
    /// Cohen's d expresses a difference in standard deviations, so it reports how large an effect
    /// is where a p-value reports only whether it is distinguishable from none. Here it is
    /// `(mean - hypothesizedMean) / standardDeviation`, using the sample standard deviation.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let sessionSeconds = [245.0, 252.0, 238.0, 261.0, 247.0,
    ///                       255.0, 249.0, 258.0, 244.0, 251.0]
    ///
    /// sessionSeconds.cohensD(againstMean: 240.0)  // ≈ 1.447
    /// ```
    ///
    /// - Parameter hypothesizedMean: The value to compare the sample mean against.
    /// - Returns: The standardized difference, or `nil` if the array has fewer than two elements,
    ///   contains a value that is not finite, or has no variation.
    func cohensD(againstMean hypothesizedMean: Double) -> Double? {
        return _Inference.cohensDOneSample(sample: self, hypothesizedMean: hypothesizedMean)
    }

    /// Returns Cohen's d for two independent samples, using their pooled standard deviation.
    ///
    /// The result is `(mean1 - mean2) / pooledSD`, where the pooled variance weights each sample's
    /// variance by its degrees of freedom. The sign follows `welchTTest(against:)`: a negative
    /// value means this array's mean is below the other's. A common reading treats `0.2` as small,
    /// `0.5` as medium and `0.8` as large, though the right threshold depends on the field.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let oldRoute = [27.1, 22.4, 25.3, 24.8, 26.0, 23.9, 25.5, 24.1]
    /// let newRoute = [29.0, 31.2, 27.8, 30.5, 28.9, 32.1, 29.7]
    ///
    /// oldRoute.cohensD(against: newRoute)  // ≈ -3.429
    /// ```
    ///
    /// - Parameter other: The second sample.
    /// - Returns: The standardized difference, or `nil` if either array has fewer than two elements,
    ///   contains a value that is not finite, or neither array has any variation.
    func cohensD(against other: [Double]) -> Double? {
        return _Inference.cohensDTwoSample(first: self, second: other)
    }

    /// Returns Cohen's d for two matched measurements of the same subjects.
    ///
    /// Each element of this array is paired with the element of `other` at the same index. The
    /// result is the mean of the differences divided by their standard deviation, which is the
    /// effect size that goes with `pairedTTest(against:alternative:)`.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let before = [88.0, 72.0, 95.0, 81.0, 90.0, 76.0, 84.0, 91.0]
    /// let after  = [90.0, 75.0, 96.0, 85.0, 89.0, 80.0, 88.0, 94.0]
    ///
    /// after.pairedCohensD(against: before)  // ≈ 1.410
    /// ```
    ///
    /// - Parameter other: The second measurement, with the same number of elements as this array.
    /// - Returns: The standardized difference, or `nil` if the arrays differ in length, have fewer
    ///   than two pairs, contain a value that is not finite, or the differences are all identical.
    func pairedCohensD(against other: [Double]) -> Double? {
        guard self.count == other.count else { return nil }
        var differences = [Double]()
        differences.reserveCapacity(self.count)
        for index in 0..<self.count {
            differences.append(self[index] - other[index])
        }
        return _Inference.cohensDOneSample(sample: differences, hypothesizedMean: 0.0)
    }

    /// Adjusts a list of p-values for the number of tests that produced them.
    ///
    /// Run enough tests and some will fall below `0.05` by chance alone, so a raw p-value stops
    /// meaning what it says. This method returns adjusted p-values, in the original order, that
    /// can be compared with the usual significance level. `.holm` controls the chance of any
    /// false discovery and is the safer choice. `.benjaminiHochberg` controls the expected share
    /// of discoveries that are false, which suits screens with thousands of tests. The values
    /// match SciPy's `false_discovery_control` and statsmodels' `multipletests`.
    ///
    /// The p-values can come from any source, including tests outside Quiver.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let pValues = [0.01, 0.04, 0.03, 0.005, 0.2, 0.8]
    ///
    /// pValues.adjustedPValues(method: .holm)
    /// // ≈ [0.05, 0.12, 0.12, 0.03, 0.4, 0.8]
    ///
    /// pValues.adjustedPValues(method: .benjaminiHochberg)
    /// // ≈ [0.03, 0.06, 0.06, 0.03, 0.24, 0.8]
    /// ```
    ///
    /// - Parameter method: The adjustment to apply.
    /// - Returns: The adjusted p-values, each in `[0, 1]`, or `nil` if the array is empty or
    ///   contains a value outside `[0, 1]`.
    func adjustedPValues(method: PValueAdjustment) -> [Double]? {
        return _Inference.adjustPValues(self, method: method)
    }

    /// Returns a t-based confidence interval for the population mean.
    ///
    /// The interval is `mean ± tCritical × standardError`, where `tCritical` is the t-distribution
    /// quantile for the chosen coverage and `n - 1` degrees of freedom. Over many repeated samples,
    /// about `level` of the intervals built this way would contain the true mean. That describes
    /// the procedure, not any one interval: it is not a `level` chance that the mean lies inside
    /// the interval we computed.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let sessionSeconds = [245.0, 252.0, 238.0, 261.0, 247.0,
    ///                       255.0, 249.0, 258.0, 244.0, 251.0]
    ///
    /// if let interval = sessionSeconds.confidenceInterval(level: 0.95) {
    ///     interval.lower  // ≈ 245.06
    ///     interval.upper  // ≈ 254.94
    /// }
    /// ```
    ///
    /// - Parameter level: The coverage level in `(0, 1)`. Defaults to `0.95`.
    /// - Returns: The interval, or `nil` if the array has fewer than two elements, contains a value
    ///   that is not finite, has no variation, or `level` is outside `(0, 1)`.
    func confidenceInterval(level: Double = 0.95) -> ConfidenceInterval? {
        guard level > 0.0, level < 1.0 else { return nil }
        guard self.count >= 2, self.allSatisfy({ $0.isFinite }) else { return nil }
        guard let mean = self.mean(),
              let standardError = self.standardError(),
              standardError > 0.0,
              let critical = Distributions.t.quantile(
                p: 0.5 + level / 2.0, df: Double(self.count - 1)
              ) else {
            return nil
        }
        let margin = critical * standardError
        return ConfidenceInterval(lower: mean - margin, upper: mean + margin)
    }

    /// Returns a t-based confidence interval for the mean of paired differences.
    ///
    /// Each element of this array is paired with the element of `other` at the same index. The
    /// interval is built on the differences `self[i] - other[i]`, so it reports how large the
    /// effect plausibly is, in the units of the measurements. It is the interval that goes with
    /// `pairedTTest(against:alternative:)`: at `level: 0.95`, the interval excludes zero exactly
    /// when the two-sided paired t-test rejects at `0.05`.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let before = [88.0, 72.0, 95.0, 81.0, 90.0, 76.0, 84.0, 91.0]
    /// let after  = [90.0, 75.0, 96.0, 85.0, 89.0, 80.0, 88.0, 94.0]
    ///
    /// if let interval = after.pairedConfidenceInterval(against: before) {
    ///     interval.lower  // ≈ 1.02
    ///     interval.upper  // ≈ 3.98
    /// }
    /// ```
    ///
    /// - Parameters:
    ///   - other: The matched measurements. Must have the same count as `self`.
    ///   - level: The coverage level in `(0, 1)`. Defaults to `0.95`.
    /// - Returns: The interval, or `nil` if the arrays differ in length, have fewer than two
    ///   pairs, contain a value that is not finite, the differences are all identical, or `level`
    ///   is outside `(0, 1)`.
    func pairedConfidenceInterval(against other: [Double], level: Double = 0.95) -> ConfidenceInterval? {
        guard self.count == other.count else { return nil }
        var differences = [Double]()
        differences.reserveCapacity(self.count)
        for index in 0..<self.count {
            differences.append(self[index] - other[index])
        }
        return differences.confidenceInterval(level: level)
    }
}

// MARK: - Analysis of Variance

public extension Array where Element == [Double] {

    /// Runs a one-way analysis of variance on the groups in this array.
    ///
    /// Each inner array is one group of observations. The test asks whether the group means
    /// differ by more than the scatter inside the groups would explain. The F statistic is the
    /// variation between group means divided by the variation within groups, with `k - 1` and
    /// `N - k` degrees of freedom for `k` groups and `N` observations in total.
    ///
    /// A small p-value says at least one group mean differs from the others. It does not say
    /// which one: a follow-up comparison is needed for that.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let methodA = [23.0, 25.0, 21.0, 24.0, 26.0]
    /// let methodB = [30.0, 28.0, 31.0, 29.0, 27.0]
    /// let methodC = [22.0, 20.0, 24.0, 23.0, 21.0]
    ///
    /// let groups = [methodA, methodB, methodC]
    /// if let result = groups.oneWayANOVA() {
    ///     print(result)
    ///     // HypothesisTest: one-way ANOVA, F = 22.782, df = (2, 12), p < 0.0001
    /// }
    /// ```
    ///
    /// - Returns: The test result, or `nil` if there are fewer than two groups, any group is
    ///   empty, a value is not finite, there are no more observations than groups, or the groups
    ///   have no variation inside them.
    func oneWayANOVA() -> HypothesisTest? {
        return _Inference.oneWayANOVA(groups: self)
    }

    /// Returns omega squared, the share of variance explained by group membership.
    ///
    /// `oneWayANOVA()` reports whether the group means differ. Omega squared reports how much:
    /// it estimates the fraction of the total variance in the population that is due to the
    /// groups, on a scale where 0 means none and 1 means all of it. The estimate is
    /// `ω² = (SSB - (k - 1)·MSW) / (SST + MSW)`, which subtracts the between-group variation that
    /// chance alone would produce. That makes it less biased upward in small samples than the
    /// simpler ratio `SSB / SST`.
    ///
    /// When the group means differ by less than chance would predict, the estimate is negative.
    /// The value is returned as computed rather than clamped at zero, and is best read as "no
    /// detectable effect."
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// let methodA = [23.0, 25.0, 21.0, 24.0, 26.0]
    /// let methodB = [30.0, 28.0, 31.0, 29.0, 27.0]
    /// let methodC = [22.0, 20.0, 24.0, 23.0, 21.0]
    ///
    /// let groups = [methodA, methodB, methodC]
    /// groups.omegaSquared()  // ≈ 0.744
    /// ```
    ///
    /// - Returns: Omega squared, at most 1, or `nil` under the same conditions that make
    ///   `oneWayANOVA()` return `nil`.
    func omegaSquared() -> Double? {
        return _Inference.omegaSquared(groups: self)
    }
}

// MARK: - Proportion Tests

public extension Array where Element == Bool {

    /// Runs a z-test of the share of `true` values against a hypothesized proportion.
    ///
    /// Treat each element as one trial and `true` as a success. The test asks whether the
    /// observed share of successes is far enough from `hypothesizedProportion`, measured in
    /// standard errors, to rule out chance. It relies on the normal approximation, which is
    /// reliable when the hypothesized proportion predicts at least about 10 successes and 10
    /// failures. No continuity correction is applied.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// // 14 of 20 visitors clicked. Is that different from a fair coin?
    /// let clicks = [Bool](repeating: true, count: 14) + [Bool](repeating: false, count: 6)
    ///
    /// if let result = clicks.proportionTest(against: 0.5) {
    ///     print(result)
    ///     // HypothesisTest: one-proportion z-test, z = 1.789, p = 0.0736
    /// }
    /// ```
    ///
    /// - Parameters:
    ///   - hypothesizedProportion: The proportion under the null hypothesis, strictly between 0 and 1.
    ///   - alternative: The direction of the alternative hypothesis. Defaults to `.twoSided`.
    /// - Returns: The test result, or `nil` if the array is empty or the hypothesized proportion
    ///   is not strictly between 0 and 1.
    func proportionTest(
        against hypothesizedProportion: Double,
        alternative: HypothesisTest.Alternative = .twoSided
    ) -> HypothesisTest? {
        return _Inference.oneProportion(
            successes: self.filter { $0 }.count, trials: self.count,
            hypothesizedProportion: hypothesizedProportion, alternative: alternative
        )
    }

    /// Runs a z-test comparing the share of `true` values in two independent samples.
    ///
    /// Under the null hypothesis both samples share one proportion, so the test pools them to
    /// estimate it and measures how far apart the two observed proportions are in standard
    /// errors. It uses the normal approximation, so each sample should contain at least about
    /// 10 successes and 10 failures. The alternative describes `self` relative to `other`.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// // Variant A converted 30 of 100 visitors, variant B converted 45 of 100.
    /// let variantA = [Bool](repeating: true, count: 30) + [Bool](repeating: false, count: 70)
    /// let variantB = [Bool](repeating: true, count: 45) + [Bool](repeating: false, count: 55)
    ///
    /// if let result = variantA.proportionTest(against: variantB) {
    ///     print(result)
    ///     // HypothesisTest: two-proportion z-test, z = -2.191, p = 0.0285
    /// }
    /// ```
    ///
    /// - Parameters:
    ///   - other: The second sample.
    ///   - alternative: The direction of the alternative hypothesis about
    ///     `proportion(self) - proportion(other)`. Defaults to `.twoSided`.
    /// - Returns: The test result, or `nil` if either array is empty or the pooled proportion is
    ///   exactly 0 or 1, which leaves no variation to test against.
    func proportionTest(
        against other: [Bool],
        alternative: HypothesisTest.Alternative = .twoSided
    ) -> HypothesisTest? {
        return _Inference.twoProportion(
            successesFirst: self.filter { $0 }.count, trialsFirst: self.count,
            successesSecond: other.filter { $0 }.count, trialsSecond: other.count,
            alternative: alternative
        )
    }
}

// MARK: - Goodness of Fit

public extension Array where Element == Int {

    /// Runs a chi-squared goodness-of-fit test of observed counts against hypothesized proportions.
    ///
    /// Each element is the number of observations that fell in one category. The test asks
    /// whether those counts depart from the hypothesized shares by more than chance would
    /// produce. The statistic is `χ² = Σ (observed - expected)² / expected` with
    /// `categories - 1` degrees of freedom, where each expected count is the total times the
    /// category's proportion. The approximation is reliable when every expected count is at
    /// least about 5.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// // 120 rolls of a die. Is it fair? Equal shares are the default hypothesis.
    /// let rolls = [18, 22, 16, 25, 19, 20]
    ///
    /// if let result = rolls.chiSquaredTest() {
    ///     print(result)
    ///     // HypothesisTest: chi-squared goodness-of-fit test, χ² = 2.500, df = 5, p = 0.7765
    /// }
    ///
    /// // Compare against shares we expect instead of equal ones.
    /// let expected = [0.25, 0.15, 0.25, 0.35]
    /// let orders = [30, 10, 20, 40]
    /// orders.chiSquaredTest(expectedProportions: expected)?.pValue  // ≈ 0.2232
    /// ```
    ///
    /// - Parameter expectedProportions: The hypothesized share of each category, all positive and
    ///   summing to 1. Pass `nil` (the default) for equal shares.
    /// - Returns: The test result, or `nil` if there are fewer than two categories, a count is
    ///   negative, the total is zero, or the proportions do not match the counts or do not sum to 1.
    func chiSquaredTest(expectedProportions: [Double]? = nil) -> HypothesisTest? {
        return _Inference.chiSquaredGoodnessOfFit(
            observed: self, expectedProportions: expectedProportions
        )
    }
}

// MARK: - Independence

public extension ContingencyTable {

    /// Runs a chi-squared test of independence on this table.
    ///
    /// The test asks whether the row variable and the column variable are related, or whether
    /// the pattern in the counts is the sort of scatter we would see if they were independent.
    /// Expected counts come from the margins: each is `rowTotal × columnTotal / grandTotal`. The
    /// statistic is `χ² = Σ (observed - expected)² / expected` with `(rows - 1)(columns - 1)`
    /// degrees of freedom. The approximation is reliable when every expected count is at least
    /// about 5, and no continuity correction is applied to a 2 by 2 table.
    ///
    /// A small p-value says the variables are associated. It does not say how strongly, or
    /// which way the cause runs.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// if let table = ContingencyTable(
    ///     rowLabels: ["Treatment", "Control"],
    ///     columnLabels: ["Improved", "No change"],
    ///     counts: [[30, 20], [18, 32]]
    /// ), let result = table.chiSquaredTest() {
    ///     print(result)
    ///     // HypothesisTest: chi-squared test of independence, χ² = 5.769, df = 1, p = 0.0163
    /// }
    /// ```
    ///
    /// - Returns: The test result, or `nil` if the table has fewer than two rows or columns, or
    ///   any row or column totals zero.
    func chiSquaredTest() -> HypothesisTest? {
        return _Inference.chiSquaredIndependence(counts: counts)
    }

    /// Runs Fisher's exact test on a 2×2 table.
    ///
    /// The chi-squared test relies on an approximation that fails when counts are small. Fisher's
    /// test does not: with the margins fixed, it computes the exact probability of the observed
    /// table and every table that is no more likely, from the hypergeometric distribution. It
    /// suits small samples and tables with a zero cell. The p-values match SciPy's `fisher_exact`.
    ///
    /// The statistic on the result is the top-left count. The alternative describes that cell:
    /// `.greater` asks whether it is larger than the margins predict, so the odds of the first
    /// column are higher in the first row.
    ///
    /// Example:
    /// ```swift
    /// import Quiver
    ///
    /// // Does the treatment group improve more often than the control group?
    /// let table = ContingencyTable(
    ///     rowLabels: ["Treatment", "Control"], columnLabels: ["Improved", "No change"],
    ///     counts: [[8, 2], [1, 5]]
    /// )
    ///
    /// if let result = table?.fisherExactTest() {
    ///     print(result)
    ///     // HypothesisTest: Fisher exact test, X = 8.000, p = 0.0350
    /// }
    /// ```
    ///
    /// - Parameter alternative: The direction of the alternative hypothesis. Defaults to `.twoSided`.
    /// - Returns: The test result, or `nil` if the table is not 2×2 or has a row or column that
    ///   totals zero.
    func fisherExactTest(alternative: HypothesisTest.Alternative = .twoSided) -> HypothesisTest? {
        return _Inference.fisherExact(counts: counts, alternative: alternative)
    }
}

// MARK: - Multiple-testing correction

/// The method used to adjust a list of p-values for the number of tests that produced them.
///
/// Pass one to `adjustedPValues(method:)`.
public enum PValueAdjustment: String, Equatable, Codable, Sendable {
    /// Holm's step-down method, which controls the chance of making any false discovery.
    case holm
    /// The Benjamini-Hochberg procedure, which controls the expected share of false discoveries.
    case benjaminiHochberg
}
