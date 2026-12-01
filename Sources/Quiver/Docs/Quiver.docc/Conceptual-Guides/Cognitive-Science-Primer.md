# Cognitive Science Primer

Analyzing reaction-time and detection experiments, from each participant's trials to evaluating predictions on new participants.

## Overview

Cognitive science studies the mind as a system that takes in information, stores it, and acts on it. The field draws its evidence from many sources, including brain imaging, computational models, language data, and studies of patients. This primer covers one of the most common: behavioral experiments, in which people complete many short trials while software records how fast and how accurately they respond. Every step of that analysis is general statistics and machine learning, so the methods also apply to other studies that measure the same people more than once.

> Note: This article assumes familiarity with the median, standard deviation, and p-values. See <doc:Statistics-Primer> and <doc:Inferential-Statistics-Primer> for that vocabulary.

### What cognitive science studies

George Miller, one of the field's founders, traced it to the 1950s, when psychology, linguistics, computer science, neuroscience, and neighboring fields began asking the same question: how a mind represents and processes information. Alan Turing had already asked in 1950 whether a machine could think, and Allen Newell and Herbert Simon later described intelligence as symbol manipulation guided by search. Treating the mind as computation gave the field a shared vocabulary.

David Marr gave that vocabulary its structure. In *Vision* (1982) he separated three levels of explanation: what a system computes and why that computation suits its goal, which representation and algorithm carry it out, and how the algorithm is physically built. Theories at any of these levels can make predictions about behavior.

![Three stacked rows naming Marr's computational, algorithmic, and implementation levels, each with what it explains and the matching description of a cash register](diagram-cogsci-marr-levels)

Miller's 1956 paper estimated immediate memory at about seven items, counted in **chunks**, the groups people form from smaller units. That number is a historical estimate: it depends on the task, and later work by Nelson Cowan put the limit closer to four when grouping is prevented. Amos Tversky and Daniel Kahneman's 1974 work on how people judge probability rested on another kind of behavioral evidence, the answers people gave to carefully constructed questions.

The experiments in this primer share a design. A **trial** is one stimulus and one response. A **participant** completes many trials in each **condition** the experiment compares. The two measurements recorded most often are **reaction time**, in milliseconds, and accuracy. The running example is a modern version of a task J. Ridley Stroop reported in 1935. Stroop found that naming the ink colors of conflicting color words, such as the word RED printed in blue ink, took longer than naming the colors of plain patches. Current versions compare individual trials: congruent ones, where the word and ink match, and incongruent ones, where they conflict.

### The participant is the unit

Trials from the same person are not independent. A participant who is fast on one trial tends to be fast on other trials too, so treating 100 trials from 12 people as 1,200 independent observations overstates how much evidence the data holds. One common design summarizes each participant first, one value per condition, and then compares those summaries across people. Analyses usually summarize correct trials only and report accuracy alongside reaction time, because a participant can trade accuracy for speed.

One participant's correct Stroop trials show the first step. The median is a common summary for reaction times because it resists extreme values:

```swift
import Quiver

// One participant's reaction times on correct trials, in milliseconds
let congruentTrials = [598.0, 621.0, 607.0, 640.0, 589.0, 615.0, 630.0]
let incongruentTrials = [688.0, 702.0, 675.0, 731.0, 694.0, 1480.0, 710.0]

congruentTrials.median()  // 615.0
incongruentTrials.median()  // 702.0
incongruentTrials.mean()  // ≈ 811.4 — pulled up by the 1,480 ms trial
```

The participant's **Stroop effect** is `702 − 615 = 87` milliseconds. The means would have reported a gap of about 197 milliseconds, mostly because of one slow trial. The slow trial still moved the median, from `698` without it to `702` with it, because it changed which values sit in the middle, but it moved the mean far more.

![One participant's seven congruent and seven incongruent reaction times as dots on a millisecond axis, with medians at 615 and 702, an 87 millisecond Stroop effect between them, and the incongruent mean pulled to 811 by a single 1,480 millisecond trial](diagram-cogsci-participant-trials)

### Spread that resists slow trials

Reaction times are skewed: most responses cluster near a typical speed, and a few run far longer. The standard deviation squares every distance from the mean, so one slow trial dominates it. The **median absolute deviation** measures spread as the median distance from the median instead:

```swift
import Quiver

let incongruentTrials = [688.0, 702.0, 675.0, 731.0, 694.0, 1480.0, 710.0]

incongruentTrials.standardDeviation()  // ≈ 295.3
incongruentTrials.medianAbsoluteDeviation()  // 14.0
incongruentTrials.medianAbsoluteDeviation(scaled: true)  // ≈ 20.76
```

Without the 1,480 ms trial, the standard deviation of the other six is about `19.3`, so that one trial inflated it about fifteenfold. Over the same change the median absolute deviation moved only from `11` to `14`. Passing `scaled: true` multiplies the raw value by `1.4826`, which puts it on the same scale as a standard deviation when the data is normal.

That scale supports a common screening rule: flag a trial more than about three scaled deviations from the participant's median, here `702 ± 62`. The 1,480 ms trial falls well outside. A flag marks a trial for review, not a diagnosis. A slow response can come from a lapse of attention, a missed key press, or a genuinely hard trial, and the data alone does not say which.

![Bars comparing the standard deviation, 19.3 without and 295.3 with the slow trial, against the scaled median absolute deviation, 16.3 and 20.8, beside the incongruent trials with a shaded band from 640 to 764 milliseconds and the 1,480 millisecond trial flagged outside it](diagram-cogsci-resistant-spread)

### Comparing two conditions within subjects

The Stroop task is a **within-subjects** design: every participant sees both conditions. Each person contributes one difference, and the question becomes whether the mean of those differences in the population differs from zero.

Twelve participants' median reaction times, one array per condition, in the same participant order:

```swift
import Quiver

// Median reaction time per participant, in milliseconds
let congruent = [615.0, 645.0, 588.0, 701.0, 634.0, 659.0,
                 597.0, 676.0, 620.0, 648.0, 690.0, 605.0]
let incongruent = [702.0, 667.0, 641.0, 805.0, 652.0, 744.0,
                   638.0, 731.0, 740.0, 679.0, 768.0, 614.0]

if let interval = incongruent.pairedConfidenceInterval(against: congruent) {
    interval.lower  // ≈ 35.7
    interval.upper  // ≈ 81.5
}
```

The mean paired difference is `58.6` milliseconds, with a 95% confidence interval from `35.7` to `81.5`. The interval estimates the population mean of the participant-level differences, and it is stated in the units of the measurement, which a p-value is not. The two-sided paired t-test and the paired effect size complete the report:

```swift
if let result = incongruent.pairedTTest(against: congruent) {
    print(result)
}
// HypothesisTest: paired t-test, t = 5.633, df = 11, p = 0.0002

incongruent.pairedCohensD(against: congruent)  // ≈ 1.63
```

The test assumes the participants' differences are independent of each other and roughly normal. The effect size divides the mean difference of `58.6` milliseconds by the standard deviation of the differences, `36.0`. A value of about `1.6` is large, but it describes these twelve illustrative participants. It says nothing about **reliability**, whether each person's effect would come out the same if they were tested again.

![A slope chart of twelve participants rising from congruent to incongruent reaction times, beside the twelve differences as dots with a mean of 58.6 milliseconds and a 95 percent confidence interval from 35.7 to 81.5](diagram-cogsci-paired-differences)

> Important: The interval excludes zero exactly when the two-sided paired t-test rejects at `0.05`. They are two views of the same calculation. Report the interval, because "a mean difference of 58.6 ms, 95% CI 35.7 to 81.5 ms" carries the size of the effect, and "p = 0.0002" does not.

### When normality is in doubt

With twelve participants, the normality assumption is hard to check. A **permutation test** drops it and asks a direct question: if the condition labels meant nothing, how often would the mean difference come out this large.

In this study, each participant's congruent and incongruent trials were intermixed in an order randomized independently for that person, the standard design for the task. That randomization is what makes the condition labels exchangeable under the null hypothesis, and it is the justification for the sign flips below. If the labels are arbitrary, any participant's difference is as likely to be negative as positive. The test flips the sign of each difference in every possible pattern and counts how many patterns produce a mean at least as extreme as the one observed:

```swift
if let result = incongruent.pairedPermutationTest(against: congruent, seed: 42) {
    print(result)
}
// HypothesisTest: paired permutation test, d̄ = 58.583, p = 0.0005
```

Twelve participants give `2¹² = 4,096` sign patterns, few enough to check every one, so the p-value is exact and the seed has no effect. All twelve differences are positive, so only two patterns reach a mean of `58.6` milliseconds in either direction: the observed one and its mirror image. That gives `2 / 4,096 ≈ 0.0005`, in line with the t-test, without assuming normality.

![A histogram of the mean difference across all 4,096 sign patterns, centered on zero, with the observed mean of 58.6 milliseconds and its mirror image marked at the two extreme ends](diagram-cogsci-sign-flips)

> Note: This exact test requires all `2ⁿ` sign patterns to be equally likely under the null hypothesis. Independently randomizing the condition order for each participant can justify that reference distribution. A fixed counterbalancing scheme alone does not, and the test should then follow the scheme that was actually used.

### More than two groups

Some experiments assign each participant to one condition only. In a **between-subjects** design, three groups might receive different instructions — respond quickly, respond accurately, or no instruction — and each person contributes one median reaction time. A one-way analysis of variance tests whether the group means differ, and **omega squared** estimates how much of the variation is associated with group membership:

```swift
import Quiver

// Median reaction time per participant, in milliseconds
let instructionGroups = [
    [540.0, 562.0, 528.0, 575.0, 551.0],  // speed
    [598.0, 612.0, 585.0, 620.0, 604.0],  // no instruction
    [655.0, 640.0, 672.0, 661.0, 648.0]   // accuracy
]

if let result = instructionGroups.oneWayANOVA() {
    print(result)
}
// HypothesisTest: one-way ANOVA, F = 60.940, df = (2, 12), p < 0.0001

instructionGroups.omegaSquared()  // ≈ 0.889
```

The test assumes independent participants, roughly normal scores within each group, and similar spread across groups. Under those assumptions, omega squared estimates that about 89% of the population variance in participant median reaction times is associated with group membership. The sample ratio, eta squared, is about 91%. Attributing that variance to the instructions themselves requires that participants were randomly assigned to groups. Omega squared subtracts the between-group variation that chance alone would produce, so it reads lower than the simpler ratio of explained to total variance, which overstates the effect in small samples.

![Three groups of five participants' median reaction times, for speed, no instruction, and accuracy instructions, with group means of 551.2, 603.8, and 655.2 milliseconds and omega squared of about 0.889](diagram-cogsci-between-groups)

> Important: One-way analysis of variance assumes the groups contain different people. When the same participants appear in every condition, their scores are related, and the test reports the wrong p-value. That design calls for repeated-measures analysis of variance or a mixed-effects model, and a mixed-effects model fitted to individual trials can also account for variation across both participants and stimuli. Quiver provides neither. For two within-subject conditions, the paired methods above apply.

### Many comparisons at once

A study rarely asks one question. If five measures are tested independently at `alpha = 0.05` and none has a real effect, the chance that at least one comes out significant by luck is `1 − 0.95⁵ ≈ 23%`. **Multiple-testing correction** adjusts each p-value to control an error rate across the whole set. The Holm method controls the **family-wise error rate**, the probability of even one false rejection:

```swift
import Quiver

// p-values from five measures tested in the same study
let pValues = [0.012, 0.034, 0.21, 0.047, 0.003]

pValues.adjustedPValues(method: .holm)
// ≈ [0.048, 0.102, 0.21, 0.102, 0.015]
```

Before correction, four of the five measures fall below `0.05`. After correction, two do. The adjusted values come back in the original order, so each still lines up with its measure. The Benjamini-Hochberg method controls a different target, the expected share of false discoveries among the results declared significant. That guarantee holds under independence or certain forms of positive dependence. See <doc:Hypothesis-Testing> for both methods.

![Five measures sorted by raw p-value, each drawn as a grey raw dot joined to its Holm-adjusted value; measures 5 and 1 stay below the 0.05 line at 0.015 and 0.048, measures 2 and 4 move above it to 0.102, and measure 3 stays at 0.21](diagram-cogsci-holm-correction)

### Detection and confidence

Perception experiments often ask whether a participant can detect a faint signal. In a tone-detection task, a quiet tone plays on half the trials, and after each trial the listener rates their confidence that a tone was present, from 1 for certainly not to 6 for certainly yes. The question is how well those ratings separate tone trials from silent ones.

The **receiver operating characteristic curve** answers it by treating every rating as a possible cutoff. At each cutoff it plots the share of tone trials the listener would have called present, the **hit rate**, against the share of silent trials they would have called present, the **false-alarm rate**. The **area under the curve** summarizes the whole curve in one number:

```swift
import Quiver

// Confidence ratings: 1 = certainly no tone, 6 = certainly a tone
let ratings = [6.0, 5.0, 5.0, 4.0, 6.0, 3.0, 5.0, 2.0,
               2.0, 1.0, 3.0, 1.0, 4.0, 2.0, 1.0, 3.0]
let tonePresent = [1, 1, 1, 1, 1, 1, 1, 1,
                   0, 0, 0, 0, 0, 0, 0, 0]

ratings.rocAUC(actual: tonePresent)  // ≈ 0.898
```

The area is the probability that a randomly chosen tone trial received a higher rating than a randomly chosen silent trial, with ties counted as half. Ratings unrelated to the tone give `0.5` in expectation, and perfect separation gives `1.0`. The area describes how well the ratings rank the trials, not the percentage of correct responses at any single cutoff. A single cutoff shows that: treating a rating of 4 or higher as yes gives a hit rate of 75% and a false-alarm rate of 12.5%.

![Paired bars of tone and silent trial counts at each confidence rating from 1 to 6 with a cutoff line at 4, beside the ROC curve with area 0.898 shaded, the chance diagonal, and the cutoff point at a 75 percent hit rate and 12.5 percent false-alarm rate](diagram-cogsci-roc-curve)

Under the signal-detection model, a listener's evidence for tone and silence follows two fixed distributions, and moving the decision cutoff moves along one curve without changing it. That separates sensitivity from willingness to say yes. Real listeners can differ in both, and different rating habits can produce different empirical curves. Calling `rocCurve(actual:)` on the same ratings returns every point on the curve, ready to chart. See <doc:Evaluation-Metrics> for how one point relates to a confusion matrix.

### Generalizing to new participants

Some studies go further and fit models that predict a participant's response, or decode the condition from their behavior. Cross-validation estimates how well such a model works on data it was not trained on, and with repeated measures the choice of folds decides which question it answers. Ordinary folds assign trials at random, so trials from the same person can land in both the training and the validation set. That leakage lets the model score well by learning individual habits, which overstates performance when the goal is new people.

Grouping the folds by participant keeps every person's trials on one side of each split. The first step is the split itself:

```swift
import Quiver

// Twelve trials from four participants
let participants = ["p01", "p01", "p01", "p02", "p02", "p02",
                    "p03", "p03", "p03", "p04", "p04", "p04"]
let trials = [[0.61, 4.0], [0.58, 5.0], [0.72, 3.0], [0.66, 4.0],
              [0.70, 2.0], [0.64, 5.0], [0.59, 6.0], [0.75, 2.0],
              [0.62, 4.0], [0.68, 3.0], [0.71, 3.0], [0.57, 5.0]]

let folds = trials.groupedKFoldIndices(groups: participants, k: 4, seed: 42)
for fold in folds {
    print(fold.validation)
}
// [0, 1, 2]
// [6, 7, 8]
// [9, 10, 11]
// [3, 4, 5]
```

With four participants and four folds, each fold holds out exactly one person. With more participants than folds, a fold can hold out more than one person, and the folds differ in size by at most one participant. Any preprocessing, such as scaling the features, and the model itself are fitted inside each training fold, so nothing from the held-out person reaches them.

![Two grids of four folds by twelve trials grouped under four participants; in the row-level grid the validation trials are scattered across every participant, and in the grouped grid each fold's validation trials are one participant's three trials](diagram-cogsci-grouped-folds)

Scoring held-out predictions should use the predicted probabilities, not only the predicted labels. **Log loss** rewards confident correct predictions and penalizes confident wrong ones heavily. The complete loop, continuing from the trials and folds above, fits a scaler and a logistic regression on each training fold and scores the participant held out of it:

```swift
// Condition of each trial: 0 = congruent, 1 = incongruent
let condition = [0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0]

var participantLosses: [Double] = []
for fold in folds {
    var trainFeatures: [[Double]] = []
    var trainLabels: [Int] = []
    for index in fold.train {
        trainFeatures.append(trials[index])
        trainLabels.append(condition[index])
    }
    var heldOutFeatures: [[Double]] = []
    var heldOutLabels: [Int] = []
    for index in fold.validation {
        heldOutFeatures.append(trials[index])
        heldOutLabels.append(condition[index])
    }
    let scaler = StandardScaler.fit(features: trainFeatures)
    let model = try LogisticRegression.fit(features: scaler.transform(trainFeatures), labels: trainLabels)
    let probabilities = model.predictProbabilities(scaler.transform(heldOutFeatures))
    participantLosses.append(probabilities.logLoss(actual: heldOutLabels))
}

participantLosses  // ≈ [0.135, 0.123, 0.123, 0.324]
participantLosses.mean()  // ≈ 0.176
```

Each entry is one held-out participant's log loss, in fold order: p01, p03, p04, then p02. The scaler learns its means and spreads from the training fold only, so the held-out person's trials never shape the scaling. Predicting `0.5` on every trial scores `log(2) ≈ 0.693`, so the model beats guessing for every participant. It does worst on p02, whose fastest incongruent trial looks like a congruent one.

Combining the scores is a choice to state. Averaging one score per participant gives each person equal weight, while pooling all held-out trials weights people by their trial counts. Here every participant contributed three trials, so the two agree, but they differ when trial counts differ. See <doc:Train-Test-Split> for more on fold loops and <doc:Logistic-Regression> for the model.

### From experiments to models

The methods in this primer cover the analysis of a behavioral experiment: summarize each participant, compare conditions with an interval and a test, correct for many comparisons, and evaluate any model on people it has not seen. Some theories that experiments test share mathematical ideas with other parts of Quiver. Joshua Tenenbaum and colleagues proposed in 2011 that people learn by Bayesian inference over structured knowledge. Quiver's models are far simpler, but the posterior update covered in <doc:Probability-Primer> and applied per class in <doc:Naive-Bayes> shows the basic rule. Andy Clark's account describes the brain as a hierarchy that predicts its input and learns from prediction error. <doc:Residual-Model> illustrates the underlying quantity, the gap between expected and observed values.

The statistical methods are not specific to cognitive science. Paired differences, grouped validation, and multiple-testing correction apply unchanged to other studies that measure the same people repeatedly or test many outcomes at once. See <doc:Experiment-Analysis> for each method's options, edge cases, and examples outside cognitive science. See <doc:Machine-Learning-Primer> for the modeling vocabulary that the last section relies on.

> Experiment: **The Quiver Notebook** is the right place to see what a single participant can do to a result. Add a thirteenth participant to the Stroop example whose incongruent median is 40 milliseconds faster than their congruent one, then rerun the interval, the t-test, and the permutation test. The interval widens to roughly 24 to 78 milliseconds, and the exact permutation p-value rises from about `0.0005` to about `0.0024`, because sign patterns that include the new negative difference can now reach or exceed the observed mean in absolute value. See <doc:Quiver-Notebook>.
