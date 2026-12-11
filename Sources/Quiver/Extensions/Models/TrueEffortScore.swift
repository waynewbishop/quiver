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

/// `TrueEffortScore` models a runner's effort using three components: a `Ridge` baseline to
/// predict heart rate from workload, a `ResidualModel` to measure the gap, and a
/// `Pipeline<KNearestNeighbors>` to classify effort. It tracks session history, scores runs in
/// real time, and updates the baseline as new data is collected.
///
/// The design classifies every misleading effect by which signal lies and in which direction:
/// inflating effects (heat, drift, altitude) push heart rate up and surface as the baseline
/// residual, and once a baseline exists they are kept out of the effort band; masking effects
/// fool heart rate and are caught from movement: a fast descent by the classifier, a slow, steep
/// descent by the running-descent floor, and a power-hike by the walking gate; session-level
/// effects (intervals, duration) are applied at `finalize()`. Heart rate can lower a moment's
/// band but never raise it, so the score measures mechanical load.
///
/// Construct empty for a cold start or decode a saved model to resume. Persistence is synthesized
/// `Codable`, so a caller uses `JSONEncoder` and `JSONDecoder` as with any Quiver model. Heart
/// rate is the baseline's regression target and never one of its inputs, so the baseline cannot
/// explain heart rate with heart rate. The classifier does read heart rate, capped at the
/// baseline's expectation once a baseline exists.
public struct TrueEffortScore: Codable, Equatable, CustomStringConvertible, Sendable {

    // MARK: Trained models (the composed Quiver half)

    /// The effort classifier, seeded from the population anchors and any personal labeled samples.
    /// Frozen after seeding, since re-fitting it on its own predictions would be self-training.
    public private(set) var classifier: Pipeline<KNearestNeighbors>

    /// The personal expected-heart-rate baseline, derived from `history`. nil at cold start; read
    /// its `equation()`, `coefficients`, and `conditioning` once present.
    public private(set) var baseline: TESBaseline?

    // MARK: Owned history

    /// The runner's accumulated workouts — the data the baseline is fit on, and the thing to
    /// persist. Grows as `finalize()` folds each run in; bounded by `historyWindow`,
    /// `minimumHistoryRuns`, and `historyLimit`.
    public private(set) var history: [Workout]

    /// How far back, in seconds, from the newest run the baseline learns. Runs that start earlier
    /// drop off, so the baseline keeps pace with a runner who is improving. nil keeps every run.
    public let historyWindow: TimeInterval?

    /// The fewest recent runs kept even when they fall outside `historyWindow`, so a runner
    /// returning from a break keeps a baseline.
    public let minimumHistoryRuns: Int

    /// The most workouts retained, oldest dropping off first, applied after the window and the
    /// floor. It bounds the refit cost for a runner who logs many runs. nil keeps all.
    public let historyLimit: Int?

    /// Sessions logged — the cold-start to established axis. The caller decides what "established"
    /// means; the model only reports the count.
    public var sessionCount: Int { history.count }

    // MARK: Runner threshold

    /// The runner's critical speed in metres per second, their own threshold, or nil to read pace
    /// against the absolute anchors as 1.8 did. Seed it with `setCriticalSpeed(_:asOf:)`, from
    /// `criticalSpeed(fiveKSeconds:)` or `estimateCriticalSpeed(from:)`; once set, `finalize()`
    /// refines it from the runner's best efforts. A model saved before 1.9.0 decodes as nil.
    public internal(set) var criticalSpeed: Double?

    /// The date of the last effort that supported `criticalSpeed`, which starts its hold.
    public internal(set) var criticalSpeedDate: Date?

    // MARK: Configuration

    public let lambda: Double   // Ridge L2 penalty
    public let k: Int           // KNN neighbors

    // MARK: Live run state (transient; not encoded)

    /// Where the current run takes place, `.outdoor` unless set. Set it before the first sample:
    /// an indoor run records every grade as `indoorGrade` and is scored but not folded into
    /// history. Ending the run (`finalize()` or `discardRun()`) resets it to `.outdoor`. Changing
    /// it mid-run affects only later samples, and `finalize()` reads the value at the end.
    public var location: WorkoutLocation = .outdoor

    private var liveMoments: [Workout.Moment] = []
    private var lastSampleTime: Date?
    private var runStartDate: Date?
    private var paused = false
    private var pausedAt: Date?
    private var accumulatedElapsed: TimeInterval = 0   // wall clock, includes pauses
    private var accumulatedTimer: TimeInterval = 0     // active time, excludes pauses

    /// One hour held at threshold defines a score of 100: 0.75 × 3600 = 2700.
    static let scoreAnchor = EffortClass.threshold.weight * 3600.0

    /// The active-time floor, in seconds, below which a run is too short to score or keep.
    static let minimumTimerSeconds: TimeInterval = 60

    /// The shortest hold, in seconds, that counts as a real band when measuring transitions.
    /// Anything briefer is a classifier flicker at a boundary, not a change of effort.
    static let minimumBandSeconds: TimeInterval = 10

    /// The grade, in percent, recorded for every sample of an indoor run. The watch cannot sense
    /// treadmill incline, so an indoor run is scored as level ground at the usual 0.5% setting;
    /// an incline the runner sets on the belt is not reflected.
    public static let indoorGrade = 0.5

    // MARK: Codable (transient live-run state is excluded)

    private enum CodingKeys: String, CodingKey {
        case classifier, baseline, history, historyWindow, minimumHistoryRuns, historyLimit
        case lambda, k
        case criticalSpeed, criticalSpeedDate
    }

    public static func == (lhs: TrueEffortScore, rhs: TrueEffortScore) -> Bool {
        lhs.classifier == rhs.classifier && lhs.baseline == rhs.baseline
            && lhs.history == rhs.history && lhs.historyWindow == rhs.historyWindow
            && lhs.minimumHistoryRuns == rhs.minimumHistoryRuns
            && lhs.historyLimit == rhs.historyLimit
            && lhs.lambda == rhs.lambda && lhs.k == rhs.k
            && lhs.criticalSpeed == rhs.criticalSpeed
            && lhs.criticalSpeedDate == rhs.criticalSpeedDate
    }

    // MARK: Construction

    /// A brand-new runner: empty history, no personal baseline yet. The classifier is anchor-
    /// seeded from the population set, so a score exists from the first tick; `baseline == nil` is
    /// the cold-start tell.
    ///
    /// The default `historyWindow` is 28 days, with a floor of 8 runs and a cap of 60.
    ///
    /// - Precondition: `k <= anchorSamples.count`, `historyWindow > 0` when set, and
    ///   `minimumHistoryRuns >= 0`.
    public init(
        lambda: Double = 0.01,
        k: Int = 3,
        historyWindow: TimeInterval? = 28 * 86_400,
        minimumHistoryRuns: Int = 8,
        historyLimit: Int? = 60
    ) {
        precondition(k <= Self.anchorSamples.count,
                     "k (\(k)) must not exceed the anchor sample count (\(Self.anchorSamples.count)).")
        Self.checkHistoryBounds(window: historyWindow, minimumRuns: minimumHistoryRuns)
        self.lambda = lambda
        self.k = k
        self.historyWindow = historyWindow
        self.minimumHistoryRuns = minimumHistoryRuns
        self.historyLimit = historyLimit
        self.history = []
        self.baseline = nil
        self.classifier = Self.seedClassifier(personalRows: [], personalLabels: [], k: k)
    }

    /// Seeds from existing workouts and optional personal labeled samples, then fits the baseline
    /// once. Each labeled sample is a classifier feature row
    /// `[heartRate, pace, cadence, grade, verticalOscillation]`, appended to the bundled anchors,
    /// so the classifier never trains on less than the anchor set.
    ///
    /// - Precondition: `labeledSamples.count == labels.count`, `historyWindow > 0` when set, and
    ///   `minimumHistoryRuns >= 0`.
    /// - Throws: `TESError.insufficientLabeledSamples` when k exceeds the labeled example count;
    ///   `TESError.baselineDiverged` if the seed fit diverges.
    public init(
        history: [Workout],
        labeledSamples: [[Double]] = [],
        labels: [EffortClass] = [],
        lambda: Double = 0.01,
        k: Int = 3,
        historyWindow: TimeInterval? = 28 * 86_400,
        minimumHistoryRuns: Int = 8,
        historyLimit: Int? = 60
    ) throws {
        precondition(labeledSamples.count == labels.count,
                     "labeledSamples.count must equal labels.count.")
        Self.checkHistoryBounds(window: historyWindow, minimumRuns: minimumHistoryRuns)
        let available = Self.anchorSamples.count + labeledSamples.count
        guard k <= available else {
            throw TESError.insufficientLabeledSamples(k: k, available: available)
        }
        self.lambda = lambda
        self.k = k
        self.historyWindow = historyWindow
        self.minimumHistoryRuns = minimumHistoryRuns
        self.historyLimit = historyLimit
        self.classifier = Self.seedClassifier(
            personalRows: labeledSamples, personalLabels: labels, k: k)
        self.history = Self.trimmed(history, window: historyWindow,
                                    minimumRuns: minimumHistoryRuns, limit: historyLimit)
        self.baseline = try Self.fitBaseline(history: self.history, lambda: lambda)
    }

    // MARK: Recording a live run

    /// Records one moment from its raw signals, stamped with an absolute time. The delta is derived
    /// internally, so the caller never tracks it. A non-positive delta is dropped, which self-
    /// discards a duplicate or out-of-order callback. The first sample of a run carries zero load
    /// but stamps the start; a post-resume gap advances wall clock only, never timer time or the
    /// run's start. `hrTrust` is the optical-sensor reliability, clamped to `0...1`; a fully
    /// doubted reading classifies on the kinematic signals alone. A sample with no heart rate at
    /// all is recorded with any `heartRate` and an `hrTrust` of 0: it is scored on movement and
    /// kept out of the baseline fit. Grade is signed, negative for downhill; on an indoor run it
    /// is recorded as `indoorGrade` whatever the caller supplies.
    public mutating func record(
        heartRate: Double,
        pace: Double,
        cadence: Double,
        grade: Double,
        verticalOscillation: Double,
        altitude: Double,
        at time: Date,
        hrTrust: Double = 1.0
    ) {
        guard !paused else { return }

        let delta: TimeInterval
        if let last = lastSampleTime {
            delta = time.timeIntervalSince(last)
            guard delta > 0 else { return }
        } else {
            delta = 0
            if runStartDate == nil {
                runStartDate = time
            } else if let resumedFrom = pausedAt {
                accumulatedElapsed += time.timeIntervalSince(resumedFrom)
            }
        }

        liveMoments.append(Workout.Moment(
            heartRate: heartRate, pace: pace, cadence: cadence,
            grade: location == .indoor ? Self.indoorGrade : grade,
            verticalOscillation: verticalOscillation, altitude: altitude,
            hrTrust: Swift.min(1.0, Swift.max(0.0, hrTrust)), deltaTime: delta))
        lastSampleTime = time
        pausedAt = nil
        if delta > 0 {
            accumulatedElapsed += delta
            accumulatedTimer += delta
        }
    }

    /// Pauses the run. The paused span counts toward wall-clock `elapsedTime` but not `timerTime`.
    public mutating func pause() {
        guard !paused else { return }
        paused = true
        pausedAt = lastSampleTime
    }

    /// Resumes the run. The next recorded sample re-seeds the clock across the paused gap.
    public mutating func resume() {
        paused = false
        lastSampleTime = nil
    }

    /// Discards the in-progress run without folding it into history.
    public mutating func discardRun() { clearLiveRun() }

    // MARK: Live readouts

    /// The live True Effort Score, climbing through the run against the fixed 2700 anchor.
    public var currentScore: Double { rawScore(moments: liveMoments) }

    /// The classifier's effort band for the latest recorded sample, nil before the first sample.
    public var currentEffort: EffortClass? {
        liveMoments.last.map { effortClass(for: $0) }
    }

    /// Observed minus expected heart rate for the latest sample, nil before a baseline exists.
    public var currentResidual: Double? {
        guard let moment = liveMoments.last, let baseline else { return nil }
        let scaled = baseline.scaler.transform([moment.regressionFeatures])[0]
        return baseline.residualModel.residual(features: scaled, observed: moment.heartRate)
    }

    /// The latest sample's signals as z-scores against the classifier's training distribution, so
    /// a UI can spot which signal is an outlier — a large negative `grade` with a near-zero
    /// `heartRate` is the downhill signature. Vertical oscillation is read relative to the
    /// runner's typical value once a baseline exists, as the classifier reads it. nil before the
    /// first sample.
    public var currentSignals: EffortSignals? {
        guard let moment = liveMoments.last else { return nil }
        let z = classifier.scaler.transform([classifierRow(for: moment)])[0]
        return EffortSignals(
            heartRate: z[0], pace: z[1], cadence: z[2], grade: z[3], verticalOscillation: z[4])
    }

    public var sampleCount: Int { liveMoments.count }
    public var elapsedTime: TimeInterval { accumulatedElapsed }
    public var timerTime: TimeInterval { accumulatedTimer }
    public var isPaused: Bool { paused }

    // MARK: Finalization

    /// Closes the run: returns the breakdown, folds the run into history, and re-fits the baseline
    /// from the accumulated history (the classifier stays frozen). A set `criticalSpeed` is then
    /// refined from the history; the run itself is scored against the value it started with. An indoor run returns its
    /// breakdown but leaves history and the baseline untouched. Returns nil when active
    /// `timerTime` is under 60 seconds, in which case the run is cleared and not kept. The first
    /// sample of a run only marks its start, so a scorable run needs samples spanning at least
    /// 60 seconds of active time.
    public mutating func finalize() -> TESResult? {
        guard timerTime >= Self.minimumTimerSeconds else {
            clearLiveRun()
            return nil
        }

        let moments = liveMoments
        let start = runStartDate ?? lastSampleTime ?? Date(timeIntervalSince1970: 0)
        let result = buildResult(moments: moments)

        if location == .outdoor {
            history = Self.trimmed(history + [Workout(moments: moments, startDate: start)],
                                   window: historyWindow, minimumRuns: minimumHistoryRuns,
                                   limit: historyLimit)
            if let refit = try? Self.fitBaseline(history: history, lambda: lambda) {
                baseline = refit
            }
            refineCriticalSpeed(asOf: start)
        }

        clearLiveRun()
        return result
    }

    // MARK: CustomStringConvertible

    public var description: String {
        let state = baseline?.conditioning.map { String(format: "conditioning=%.1f", $0) } ?? "cold start"
        return "TrueEffortScore: \(sessionCount) session(s), "
            + "currentScore=\(Int(currentScore.rounded())), \(state)"
    }
}

// MARK: - Internal machinery

extension TrueEffortScore {

    /// Seeds the classifier from the bundled anchor rows plus any personal labeled rows.
    static func seedClassifier(
        personalRows: [[Double]],
        personalLabels: [EffortClass],
        k: Int
    ) -> Pipeline<KNearestNeighbors> {
        Pipeline<KNearestNeighbors>.fit(
            features: anchorSamples + personalRows,
            labels: (anchorLabels + personalLabels).map(\.ordinal),
            k: k)
    }

    /// The fewest heart-rate trust a moment needs to train the baseline. A doubted or missing
    /// reading would teach the baseline a heart rate the sensor never measured.
    static let baselineMinimumTrust = 0.5

    /// How far, in beats per minute, a reading can sit from the baseline's expectation before it
    /// is treated as a sensor artefact. Fitness changes within the history window move heart rate
    /// a few beats; a wrist sensor reading low, or locked onto cadence, misses by 20 or more.
    static let heartRateArtifactGap = 20.0

    /// The anchors' median vertical oscillation, in centimeters, the value a runner's own typical
    /// reading is mapped to.
    static let anchorVerticalOscillation = anchorSamples.map { $0[4] }.median() ?? 0

    /// Fits the personal baseline over a history, standardizing then fitting atomically. Moments
    /// with heart-rate trust under `baselineMinimumTrust` are left out. A second pass refits
    /// without the moments that sit more than `heartRateArtifactGap` from the first fit, provided
    /// at least half remain, so a run of artefacts cannot pull the expectation toward itself.
    /// Returns nil when no moment qualifies. Throws `TESError.baselineDiverged` if the descent
    /// diverges.
    static func fitBaseline(history: [Workout], lambda: Double) throws -> TESBaseline? {
        let trusted = history.flatMap(\.moments).filter { $0.hrTrust >= baselineMinimumTrust }
        guard !trusted.isEmpty else { return nil }

        var fit = try fitHeartRate(moments: trusted, lambda: lambda)
        let kept = trusted.filter { moment in
            let scaled = fit.scaler.transform([moment.regressionFeatures])[0]
            let expected = fit.ridge.predict([scaled])[0]
            return abs(moment.heartRate - expected) <= heartRateArtifactGap
        }
        var trained = trusted
        if kept.count < trusted.count, kept.count * 2 >= trusted.count {
            fit = try fitHeartRate(moments: kept, lambda: lambda)
            trained = kept
        }
        let heartRates = trained.map(\.heartRate)
        let heartRateRange = heartRates.min().flatMap { low in heartRates.max().map { low...$0 } }

        let runningOscillation = history.flatMap(\.moments)
            .filter { walkingEffort(for: $0) == nil && $0.verticalOscillation > 0 }
            .map(\.verticalOscillation)
        let shift = runningOscillation.median().map { anchorVerticalOscillation - $0 }

        let condition = fit.scaled.transposed().multiplyMatrix(fit.scaled).conditionNumber
        return TESBaseline(
            lambda: lambda,
            scaler: fit.scaler,
            heartRateModel: fit.ridge,
            residualModel: ResidualModel(model: fit.ridge),
            conditionNumberValue: condition.isFinite ? condition : nil,
            verticalOscillationShift: shift,
            trainedHeartRateRange: heartRateRange)
    }

    /// Standardizes the moments' workload features and fits the Ridge from workload to heart rate.
    private static func fitHeartRate(moments: [Workout.Moment], lambda: Double) throws -> (
        scaler: StandardScaler, scaled: [[Double]], ridge: Ridge
    ) {
        let features = moments.map(\.regressionFeatures)
        let heartRates = moments.map(\.heartRate)
        let scaler = StandardScaler.fit(features: features)
        let scaled = scaler.transform(features)

        let ridge: Ridge
        do {
            // Ridge adds λ to the mean squared error, so its shrinkage does not fade as history
            // grows; a light λ keeps the expected-heart-rate slopes close to the data. With so
            // little penalty the default step and tolerance stop at the iteration cap before
            // converging, which would quietly shrink the slopes again, so both are set here. A
            // step of 0.1 is stable for five standardized features.
            ridge = try Ridge.fit(
                features: scaled, targets: heartRates, lambda: lambda,
                learningRate: 0.1, tolerance: 1e-9)
        } catch let error as GradientDescentError {
            throw TESError.baselineDiverged(error)
        }
        return (scaler, scaled, ridge)
    }

    /// Keeps the workouts the baseline learns from. History is in run order. Runs that start within
    /// `window` of the newest run are kept; when fewer than `minimumRuns` qualify, the most recent
    /// `minimumRuns` are kept instead. `limit` then caps the count, oldest dropping first.
    static func trimmed(_ history: [Workout], window: TimeInterval?, minimumRuns: Int,
                        limit: Int?) -> [Workout] {
        var kept = history
        if let window, let newest = history.map(\.startDate).max() {
            let cutoff = newest.addingTimeInterval(-window)
            let recent = history.filter { $0.startDate >= cutoff }
            kept = recent.count >= minimumRuns ? recent : Array(history.suffix(minimumRuns))
        }
        if let limit, kept.count > limit { kept = Array(kept.suffix(limit)) }
        return kept
    }

    /// Checks the history bounds a caller passes to either initializer.
    private static func checkHistoryBounds(window: TimeInterval?, minimumRuns: Int) {
        if let window { precondition(window > 0, "historyWindow must be positive.") }
        precondition(minimumRuns >= 0, "minimumHistoryRuns must not be negative.")
    }

    /// Classifies one moment. Once a personal baseline exists, the classifier reads heart rate no
    /// higher than the baseline expects for the work, so heat or drift cannot lift the band; that
    /// excess stays visible in the residual instead. Altitude is a baseline feature, so altitude
    /// the runner's history covers is already in the expectation. A reading below expected passes
    /// through, unless it sits more than `heartRateArtifactGap` below, where a wrist sensor reading
    /// low is likelier than a body working that much more easily; that reading is treated as
    /// fully doubted. The rule holds only while the expectation lies within the heart rates the
    /// baseline was trained on, since an extrapolated expectation is no evidence of a bad
    /// sensor. A doubted reading moves toward the runner's own expected heart rate. Before
    /// a baseline exists, a doubted reading moves toward the anchor mean. Walking moments are
    /// labeled by the walking gate first and never reach the classifier. A running descent reads
    /// no lower than its vertical speed sets, through `runningDescentFloor(for:)`.
    func effortClass(for moment: Workout.Moment) -> EffortClass {
        if let walking = Self.walkingEffort(for: moment) { return walking }
        var row = classifierRow(for: moment)
        if let expected = expectedHeartRate(for: moment) {
            let gap = row[0] - expected
            let believable = baseline?.trainedHeartRateRange?.contains(expected) ?? false
            let trust = believable && gap < -Self.heartRateArtifactGap ? 0 : moment.hrTrust
            row[0] = expected + trust * Swift.min(0, gap)
        } else {
            row[0] = moment.hrTrust * row[0] + (1 - moment.hrTrust) * trainingHeartRateMean
        }
        let band = EffortClass(clampingOrdinal: classifier.predict([row])[0])
        guard let floor = Self.runningDescentFloor(for: moment), floor.ordinal > band.ordinal else {
            return band
        }
        return floor
    }

    /// The classifier features for one moment, with vertical oscillation moved by the baseline's
    /// `verticalOscillationShift` so the runner's typical reading lands on the anchors' typical one,
    /// and pace scaled by `paceScale` so the runner's critical speed lands on the anchors'. The
    /// walking gate and the descent floor read the raw moment, since walking and eccentric load are
    /// about how the body moves, not fitness. Personal labeled samples are taken as recorded, so
    /// label them in the anchors' frame when a critical speed is set.
    private func classifierRow(for moment: Workout.Moment) -> [Double] {
        var row = moment.classifierFeatures
        if let shift = baseline?.verticalOscillationShift { row[4] += shift }
        row[1] *= paceScale
        return row
    }

    /// The baseline's expected heart rate for one moment's workload, nil at cold start.
    private func expectedHeartRate(for moment: Workout.Moment) -> Double? {
        guard let baseline,
              let scaled = baseline.scaler.transform([moment.regressionFeatures]).first
        else { return nil }
        return baseline.heartRateModel.predict([scaled]).first
    }

    /// The training heart-rate mean in beats per minute, read from the pipeline's scaler. The
    /// model's stored training rows are already standardized, so averaging them gives about
    /// zero, not a heart rate; the blend above needs the raw mean.
    private var trainingHeartRateMean: Double {
        classifier.scaler.means[0]
    }

    /// The fixed-anchor score for classified moments: 100 × Σ(weight·Δt) / 2700.
    func rawScore(moments: [Workout.Moment]) -> Double {
        guard !moments.isEmpty else { return 0 }
        let load = moments.reduce(0.0) { $0 + effortClass(for: $1).weight * $1.deltaTime }
        return (load / Self.scoreAnchor) * 100.0
    }

    /// Resets all transient live-run state.
    mutating func clearLiveRun() {
        location = .outdoor
        liveMoments = []
        lastSampleTime = nil
        runStartDate = nil
        paused = false
        pausedAt = nil
        accumulatedElapsed = 0
        accumulatedTimer = 0
    }

    /// Assembles the finalized breakdown.
    private func buildResult(moments: [Workout.Moment]) -> TESResult {
        let classes = moments.map { effortClass(for: $0) }

        var cumulative = 0.0
        var loadCurve: [Double] = []
        loadCurve.reserveCapacity(moments.count)
        for (cls, moment) in zip(classes, moments) {
            cumulative += cls.weight * moment.deltaTime
            loadCurve.append(cumulative)
        }

        let totalTime = moments.reduce(0.0) { $0 + $1.deltaTime }
        var distribution: [EffortClass: Double] = [:]
        if totalTime > 0 {
            for (cls, moment) in zip(classes, moments) {
                distribution[cls, default: 0] += moment.deltaTime / totalTime
            }
        }

        let score = Self.sessionScore(
            ordinals: classes.map { Double($0.ordinal) }, durations: moments.map(\.deltaTime))

        return TESResult(
            adjusted: score.adjusted,
            raw: score.raw,
            averageHeartRate: timeWeightedMeanHeartRate(moments: moments, totalTime: totalTime),
            meanResidual: weightedMeanResidual(moments: moments),
            expectedHeartRate: weightedMeanExpectedHeartRate(moments: moments),
            effortDistribution: distribution,
            varianceMultiplier: score.varianceMultiplier,
            durationFactor: score.durationFactor,
            transitionLoad: score.transitionLoad,
            loadCurve: loadCurve,
            timerTime: accumulatedTimer,
            elapsedTime: accumulatedElapsed,
            baseline: baseline)
    }

    /// Σ(Δt·heartRate) / Σ(Δt), the recorded heart rate averaged over active time. `finalize()`
    /// only builds a result from at least 60 active seconds, so `totalTime` is always positive.
    private func timeWeightedMeanHeartRate(moments: [Workout.Moment], totalTime: TimeInterval) -> Double {
        var numerator = 0.0
        for moment in moments {
            numerator += moment.deltaTime * moment.heartRate
        }
        return numerator / totalTime
    }

    /// Σ(hrTrust·Δt·expected) / Σ(hrTrust·Δt). nil without a fitted baseline.
    private func weightedMeanExpectedHeartRate(moments: [Workout.Moment]) -> Double? {
        var numerator = 0.0, denominator = 0.0
        for moment in moments {
            guard let expected = expectedHeartRate(for: moment) else { return nil }
            let weight = moment.hrTrust * moment.deltaTime
            numerator += weight * expected
            denominator += weight
        }
        return denominator > 0 ? numerator / denominator : nil
    }

    /// Σ(hrTrust·Δt·residual) / Σ(hrTrust·Δt). nil without a fitted baseline.
    private func weightedMeanResidual(moments: [Workout.Moment]) -> Double? {
        guard let baseline else { return nil }
        var numerator = 0.0, denominator = 0.0
        for moment in moments {
            let scaled = baseline.scaler.transform([moment.regressionFeatures])[0]
            let residual = baseline.residualModel.residual(
                features: scaled, observed: moment.heartRate)
            let weight = moment.hrTrust * moment.deltaTime
            numerator += weight * residual
            denominator += weight
        }
        return denominator > 0 ? numerator / denominator : nil
    }

    /// Scores a band timeline: the raw load against the fixed anchor, the three session terms,
    /// and the adjusted headline, raw × variance × duration + 0.1 × transition load. The result
    /// builder calls this after classifying each moment, so the scoring math can be checked from
    /// bands alone, independent of the classifier and its anchors.
    static func sessionScore(ordinals: [Double], durations: [TimeInterval]) -> (
        raw: Double, varianceMultiplier: Double, durationFactor: Double,
        transitionLoad: Double, adjusted: Double
    ) {
        let load = zip(ordinals, durations).reduce(0.0) {
            $0 + EffortClass(clampingOrdinal: Int($1.0)).weight * $1.1
        }
        let raw = (load / scoreAnchor) * 100.0
        let variance = varianceMultiplier(ordinals: ordinals, durations: durations)
        let duration = durationFactor(totalTimerSeconds: durations.reduce(0, +))
        let transition = transitionLoad(ordinals: ordinals, durations: durations)
        return (raw, variance, duration, transition, raw * variance * duration + transition * 0.1)
    }

    /// 1 + min(0.35, 0.25·v), excluding the first five minutes of elapsed time from the variance.
    static func varianceMultiplier(ordinals: [Double], durations: [TimeInterval]) -> Double {
        var elapsed = 0.0
        var steadyState: [Double] = []
        for (ordinal, seconds) in zip(ordinals, durations) {
            elapsed += seconds
            if elapsed >= 300 { steadyState.append(ordinal) }
        }
        return 1.0 + Swift.min(0.35, (steadyState.variance() ?? 0) * 0.25)
    }

    /// 1 + 0.1·ln(minutes/45), gated at 45 minutes of active time.
    static func durationFactor(totalTimerSeconds: TimeInterval) -> Double {
        let minutes = totalTimerSeconds / 60.0
        guard minutes > 45 else { return 1.0 }
        return 1.0 + 0.1 * Foundation.log(minutes / 45.0)
    }

    /// Σ|Δclass| for jumps of two or more bands between held bands, after debouncing. Counting
    /// raw consecutive moments instead would score every boundary flicker as a surge, and the
    /// inflation would grow with the sample rate.
    static func transitionLoad(ordinals: [Double], durations: [TimeInterval]) -> Double {
        let bands = debouncedBands(ordinals: ordinals, durations: durations)
        return zip(bands, bands.dropFirst()).map { abs($1 - $0) }.filter { $0 >= 2 }.reduce(0, +)
    }

    /// Collapses per-moment bands into the sequence of bands actually held. A band held for less
    /// than `minimumBandSeconds` (summed moment durations, so the rule is the same at any sample
    /// rate) merges into the band before it. A short band at the very start of a run has nothing
    /// before it, so it takes the first band that is held long enough; if none is, the bands
    /// stand as recorded.
    static func debouncedBands(ordinals: [Double], durations: [TimeInterval]) -> [Double] {
        var runs: [(band: Double, seconds: TimeInterval)] = []
        for (band, seconds) in zip(ordinals, durations) {
            if let last = runs.last, last.band == band {
                runs[runs.count - 1].seconds += seconds
            } else {
                runs.append((band, seconds))
            }
        }

        let firstHeldBand = runs.first { $0.seconds >= minimumBandSeconds }?.band
        var held: [Double] = []
        for run in runs {
            let band: Double
            if run.seconds >= minimumBandSeconds {
                band = run.band
            } else if let previous = held.last {
                band = previous
            } else {
                band = firstHeldBand ?? run.band
            }
            if held.last != band { held.append(band) }
        }
        return held
    }
}
