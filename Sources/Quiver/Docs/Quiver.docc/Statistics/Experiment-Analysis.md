# Experiment Analysis

Measuring effects in paired and grouped data, and scoring predictions on data a model has not seen.

## Overview

Many datasets measure the same subject more than once. A device is timed before and after an optimization, a user contributes dozens of sessions, a sensor logs hundreds of readings. Those repeated measurements reveal within-subject structure and can make paired comparisons more precise, but they do not provide as much independent evidence as the same number of independent observations, and they break the assumption most textbook formulas start from. The methods in this article are built for that structure: spread that resists outliers, intervals and tests for paired data, effect size after an analysis of variance, and evaluation that keeps each subject on one side of a split.

Each method still assumes something is independent. The paired methods allow dependence within a subject's pair of measurements, but treat different subjects as independent of each other. The analysis of variance and omega squared assume independent groups, with different subjects in each. The same subjects measured under three or more conditions call for a repeated-measures analysis, which Quiver does not provide.

Each method is a call on the array that holds the data, and each follows the same conventions as <doc:Hypothesis-Testing>. Tests return `HypothesisTest`, intervals return `ConfidenceInterval`, and a method returns `nil` when the data cannot support the calculation. The <doc:Cognitive-Science-Primer> walks through all of them on a single reaction-time study; the sections here cover each method on its own.

### Spread that resists outliers

The standard deviation squares every distance from the mean, so one extreme value can dominate it. The **median absolute deviation** measures spread the way the median measures center: it takes the median, measures how far each value sits from it, and returns the median of those distances. Seven API response times, one of them a timeout retry:

```swift
import Quiver

// Response times, in milliseconds
let responseTimes = [118.0, 124.0, 121.0, 135.0, 119.0, 940.0, 127.0]

responseTimes.standardDeviation()  // ≈ 308.5
responseTimes.medianAbsoluteDeviation()  // 5.0
responseTimes.medianAbsoluteDeviation(scaled: true)  // ≈ 7.41
```

Without the 940 ms request, the standard deviation of the other six is about `6.3`. The single slow request inflated it nearly fiftyfold, while the median absolute deviation stayed small. By default the result is the raw median distance, in the units of the data. Passing `scaled: true` multiplies it by `1.4826`, the factor that makes it estimate the standard deviation when the data is normal, which makes the two directly comparable.

> Tip: A large gap between the standard deviation and the scaled median absolute deviation is a quick signal that a few values account for most of the apparent spread. A common screening rule flags values more than about three scaled deviations from the median for review.

### An interval for paired measurements

When each subject is measured twice, the analysis works on the differences, one per subject. `pairedConfidenceInterval(against:level:)` returns a t-based interval for the mean of those differences, in the units of the measurements. Eight students' scores before and after a course:

```swift
import Quiver

let before = [88.0, 72.0, 95.0, 81.0, 90.0, 76.0, 84.0, 91.0]
let after = [90.0, 75.0, 96.0, 85.0, 89.0, 80.0, 88.0, 94.0]

if let interval = after.pairedConfidenceInterval(against: before) {
    interval.lower  // ≈ 1.02
    interval.upper  // ≈ 3.98
}
```

Scores rose by `2.5` points on average, plausibly between about 1 and 4. The interval assumes the students' differences are independent of each other and, with a sample this small, roughly normal. It estimates the change from before to after; because the two scores were taken in a fixed order, it cannot separate the course from practice or anything else that happened in between. The differences are taken as `self[i] − other[i]`, so the array we call the method on comes first, matching `pairedTTest(against:)`. At the default `level` of `0.95`, the interval excludes zero exactly when the two-sided paired t-test rejects at `0.05`: the interval reports the size of the effect, and the test reports only whether it is distinguishable from none.

### A permutation test for paired measurements

The paired t-test assumes the differences are roughly normal, which is hard to check with a handful of subjects. A **permutation test** replaces that assumption with a direct count. If the two conditions make no difference and could have been swapped within each subject, every difference is as likely to be negative as positive. `pairedPermutationTest(against:alternative:iterations:seed:)` flips the signs of the differences and reports how often the mean difference comes out at least as extreme as the one observed.

That reasoning needs a design that makes the swap fair. The course scores above do not qualify: they were measured in a fixed order, so practice or the passage of time could make one sign more likely even if the course had no effect. Eight testers who each complete a task with two screen layouts, with the order of the layouts randomized independently for each tester, do qualify:

```swift
import Quiver

// Task completion time per tester, in seconds
let layoutA = [42.1, 38.5, 51.0, 45.2, 39.8, 47.6, 44.0, 49.3]
let layoutB = [38.0, 36.9, 46.2, 44.8, 35.1, 43.0, 44.9, 45.5]

if let result = layoutA.pairedPermutationTest(against: layoutB, seed: 42) {
    print(result)
}
// HypothesisTest: paired permutation test, d̄ = 2.888, p = 0.0234
```

Testers took about `2.9` seconds longer with layout A. The statistic `d̄` is the mean difference itself, in the units of the data, and `degreesOfFreedom` is `nil` because the reference distribution is built from sign flips rather than taken from a named distribution. Seven of the eight differences are positive, and only 6 of the 256 sign patterns reach a mean of `2.888` seconds in either direction, so `p = 6 / 256 ≈ 0.0234`. Eight pairs give `2⁸ = 256` sign patterns, fewer than the default `iterations` of `10,000`, so the test checks every pattern, the p-value is exact, and the seed has no effect. With more pairs than that budget can enumerate, the test draws `iterations` random patterns from the seeded generator instead. The same seed always returns the same p-value, and the reported value is `(count + 1) / (iterations + 1)`, so it is never zero.

The `alternative` parameter works as it does for the other tests. Passing `.greater` asks whether times with layout A exceed those with layout B, which halves the p-value here to `3 / 256 ≈ 0.0117`.

> Important: This exact test requires all `2ⁿ` sign patterns to be equally likely under the null hypothesis. Randomizing the order of the two measurements independently for each subject can justify that. A fixed counterbalancing scheme alone does not, and the test should then follow the scheme that was actually used.

### Effect size after an analysis of variance

`oneWayANOVA()` reports whether group means differ. **Omega squared** reports how much: it estimates the share of the variance in the population that is associated with group membership, on a scale where 0 means none and 1 means all of it. It takes the same input, one array per group:

```swift
import Quiver

let methodA = [23.0, 25.0, 21.0, 24.0, 26.0]
let methodB = [30.0, 28.0, 31.0, 29.0, 27.0]
let methodC = [22.0, 20.0, 24.0, 23.0, 21.0]

let groups = [methodA, methodB, methodC]
groups.omegaSquared()  // ≈ 0.744
```

These are the groups from the analysis of variance in <doc:Hypothesis-Testing>, so the estimate sits beside a known F statistic of `22.782`. Like the test, the estimate assumes the three groups contain different, independent subjects. The estimate is `ω² = (SSB − (k − 1)·MSW) / (SST + MSW)`, where `SSB` is the between-group sum of squares, `SST` the total, `MSW` the within-group mean square, and `k` the number of groups. Subtracting the between-group variation that chance alone would produce makes it less biased upward in small samples than the plain ratio `SSB / SST`. When group means differ by less than chance would predict, the estimate is negative. Quiver returns that value as computed rather than clamping it at zero, and it reads as no detectable effect.

### Scoring predictions with a curve

A classifier that outputs a score, such as a probability from `LogisticRegression`, still needs a threshold before it predicts a label. Each threshold trades one error for another: a low threshold catches more positives and raises more false alarms. The **ROC curve** shows that trade at every threshold at once. `rocCurve(actual:positiveLabel:)` returns an `ROCCurve`, a sequence of points that each pair the false positive rate with the true positive rate:

```swift
import Quiver

let scores = [0.9, 0.8, 0.7, 0.6, 0.55, 0.4, 0.3, 0.2]
let actual = [1, 1, 0, 1, 0, 1, 0, 0]

if let curve = scores.rocCurve(actual: actual) {
    print(curve)
    // ROCCurve: 9 points, AUC 0.812 (4 positive, 4 negative)

    for point in curve {
        // plot point.falsePositiveRate against point.truePositiveRate
    }
}

scores.rocAUC(actual: actual)  // 0.8125
```

The curve starts at `(0, 0)`, where nothing is predicted positive, adds one point per distinct score from highest to lowest, and ends at `(1, 1)`. Samples that share a score enter together because no threshold can separate them. A tie containing both classes therefore produces a slanted segment, while a tie of only positives or only negatives stays a vertical or horizontal step. Each point also carries the `threshold` that produced it. Because `ROCCurve` is a `Sequence`, the points chart directly with a line mark in Swift Charts.

![The eight scores sorted from highest to lowest and marked positive or negative, beside the ROC curve they produce: a staircase from 0, 0 to 1, 1 with thresholds 0.8, 0.6, and 0.4 marked, the chance diagonal, and an area of 0.8125](diagram-experiment-roc-curve)

The **area under the curve** is the probability that a randomly chosen positive scores higher than a randomly chosen negative, with ties counted as half. Scores unrelated to the labels give `0.5` in expectation, and `1.0` means every positive outranks every negative. `rocAUC(actual:positiveLabel:)` returns the area alone when the curve itself is not needed. Both methods treat the label `1` as positive by default; `positiveLabel` selects another class.

### Scoring predictions as probabilities

The ROC curve judges ranking only. Two models can rank samples identically while one reports probabilities of `0.51` and the other `0.99`. **Log loss** is a score for the probabilities themselves. It averages `−[y·log(p) + (1 − y)·log(1 − p)]` across samples, where `y` is 1 for a positive and 0 otherwise, so it is lower when the model assigns more probability to what actually happened:

```swift
import Quiver

let probabilities = [0.9, 0.8, 0.7, 0.6, 0.55, 0.4, 0.3, 0.2]
let actual = [1, 1, 0, 1, 0, 1, 0, 0]

probabilities.logLoss(actual: actual)  // ≈ 0.542
```

Lower is better. Predicting `0.5` for every sample scores `log(2) ≈ 0.693`, a useful baseline, so `0.542` beats guessing. Confident mistakes cost the most: a probability of `0.99` on a sample that turns out negative costs far more than `0.6`. Probabilities are clamped to `[1e-15, 1 − 1e-15]` before the logarithm, so a confident mistake at exactly 0 or 1 costs a large finite amount rather than infinity, while a correct prediction at 0 or 1 costs almost nothing.

A lower log loss does not by itself show that the probabilities are **calibrated**, meaning that predictions of 70% come true about 70% of the time. Checking calibration means comparing predicted probabilities with observed rates directly.

> Tip: Report the area under the curve and log loss together. The area says how well the model separates the classes, and log loss scores how much probability the model put on the outcomes that occurred.

### Cross-validation by group

Cross-validation splits the data into k **folds**, partitions that each take one turn as the validation set while the model trains on the rest. See <doc:Train-Test-Split> for the fitting loop. Ordinary k-fold cross-validation assigns rows to folds at random. When several rows come from the same subject, such as many sessions from one user, a subject's rows land in both the training and the validation folds. The model can then score well by learning each subject's habits, which overstates how well it works for a subject it has never seen. `groupedKFoldIndices(groups:k:seed:)` assigns whole groups to folds instead, so every subject's rows stay on one side of each split:

```swift
import Quiver

// Ten sessions from four users
let users = ["ana", "ana", "ben", "ben", "ben", "cy", "cy", "dee", "dee", "dee"]
let sessions = [[3.2, 41.0], [2.8, 38.0], [5.1, 12.0], [4.7, 15.0], [5.5, 9.0],
                [1.9, 60.0], [2.2, 55.0], [3.9, 27.0], [4.1, 24.0], [3.6, 30.0]]

let folds = sessions.groupedKFoldIndices(groups: users, k: 3, seed: 7)
for fold in folds {
    print(fold.validation)
}
// [0, 1, 5, 6]
// [7, 8, 9]
// [2, 3, 4]
```

Four users and three folds means one fold holds out two users. The folds differ in size by at most one group, and each fold returns `train` and `validation` index arrays into the original rows and any parallel array of labels. The same seed always produces the same assignment. Any preprocessing, such as fitting a `StandardScaler`, and the model itself belong inside each training fold, so nothing from the held-out subjects reaches them.

![Two grids of three folds by ten sessions grouped under four users; in the row-level grid every user's sessions are split across folds, and in the grouped grid fold 1 holds out ana and cy, fold 2 holds out dee, and fold 3 holds out ben](diagram-experiment-grouped-folds)

The scores from each fold still need combining, and the right method depends on the metric. For a per-row loss such as log loss, averaging one score per held-out group gives every subject equal weight, while pooling all held-out rows weights subjects by how many rows they contributed. The two differ when groups differ in size, so state which one a report uses. The area under the curve behaves differently: pooling held-out scores from several folds compares scores produced by different models, and the area is undefined for a held-out group whose rows all share one class.

### When a method returns nil

These methods return `nil` instead of an unreliable number. `medianAbsoluteDeviation` returns `nil` for an empty array. `pairedConfidenceInterval` returns `nil` for fewer than two pairs, arrays of different lengths, a value that is not finite, differences with no variation, or a `level` outside `(0, 1)`. `pairedPermutationTest` returns `nil` for fewer than two pairs, arrays of different lengths, a difference that is not finite, when every difference is zero, or when `iterations` is not positive. `omegaSquared` returns `nil` under the same conditions as `oneWayANOVA`. `rocCurve` and `rocAUC` return `nil` when the labels contain no positives or no negatives, which leaves one of the two rates undefined.

Some inputs are checked with preconditions instead, because a mismatch there is a programming error rather than a property of the data. `rocCurve` and `rocAUC` require one label per score and finite scores. `logLoss` requires a nonempty array, matching lengths, and probabilities in `[0, 1]`. `groupedKFoldIndices` requires one group per row and a `k` between 2 and the number of distinct groups.

> Experiment: **The Quiver Notebook** is the right place to see a permutation test switch modes. Run `pairedPermutationTest` on the two layouts, then extend both arrays to 14 testers, which gives 16,384 sign patterns, more than the default 10,000 iterations. Change the seed and watch the p-value move slightly from run to run, then set `iterations` to `20_000` and see it become exact again. See <doc:Quiver-Notebook>.

## Topics

### Spread

- ``Swift/Array/medianAbsoluteDeviation(scaled:)``

### Paired measurements

- ``Swift/Array/pairedConfidenceInterval(against:level:)``
- ``Swift/Array/pairedPermutationTest(against:alternative:iterations:seed:)``

### Effect size

- ``Swift/Array/omegaSquared()``

### Scoring predictions

- ``Swift/Array/rocCurve(actual:positiveLabel:)``
- ``Swift/Array/rocAUC(actual:positiveLabel:)``
- ``Swift/Array/logLoss(actual:positiveLabel:)``
- ``ROCCurve``

### Cross-validation

- ``Swift/Array/groupedKFoldIndices(groups:k:seed:)``
