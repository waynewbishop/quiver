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

// Critical speed: the runner's own threshold, the running counterpart of cycling's and Stryd's
// critical power. The anchors describe one runner profile in absolute pace, so a much faster or
// slower runner is misjudged: a 17-minute 5K runner's easy pace sits on the anchors' threshold
// rows. With a critical speed set, the classifier reads pace relative to it, mapping the runner's
// threshold onto the anchors' threshold. Nothing about the runner is fixed in code: the value is
// seeded from a race time, estimated from the runner's best efforts, and refined after each run.
// Without one, scoring is unchanged from 1.8.

extension TrueEffortScore {

    // MARK: The anchor frame

    /// The anchors' own critical speed in metres per second, derived from the median pace of the
    /// `.threshold` anchor rows. A runner's pace is scaled so their critical speed lands here.
    public static let anchorCriticalSpeed: Double = {
        let paces = zip(anchorSamples, anchorLabels)
            .filter { $0.1 == .threshold }
            .map { $0.0[1] }
        return TrueEffortScore.speed(fromPace: paces.median() ?? 4.8)
    }()

    // MARK: Estimation constants

    /// The short and long best-effort windows, in seconds, of the two-point critical-speed model.
    static let criticalSpeedWindows: (short: TimeInterval, long: TimeInterval) = (180, 720)

    /// Critical speed as a share of 5K race speed. A 5K is run a little above critical speed.
    static let fiveKCriticalSpeedShare = 0.95

    /// Plausible critical speeds, in metres per second, from a 10:00/km jogger to beyond world
    /// class; an estimate outside this range is a recording fault, not a runner.
    static let plausibleCriticalSpeed: ClosedRange<Double> = 1.6...6.8

    /// The fastest believable moment speed, in metres per second; a faster reading is a GPS jump.
    static let maximumMomentSpeed = 8.0

    /// Grade-adjusted speed factors per percent of grade. Climbing costs more than descending
    /// returns, so an uphill speed counts for more and a downhill speed for a little less.
    static let gradeAdjustment = (uphill: 0.033, downhill: 0.018, limit: 15.0)

    /// The most critical speed can rise from one run, as a share; a guard against a recording
    /// fault, loose enough that a stale seed catches up within a few hard runs.
    static let criticalSpeedMaximumRise = 0.05

    /// How close, as a share, an estimate must come to the current value to count as supporting
    /// it, which restarts the hold.
    static let criticalSpeedSupportTolerance = 0.02

    /// How long, in seconds, critical speed holds without a supporting effort before it declines.
    static let criticalSpeedHold: TimeInterval = 90 * 86_400

    /// The most critical speed can fall from one run once the hold has lapsed, as a share.
    static let criticalSpeedMaximumDecline = 0.02

    // MARK: Public API

    /// Critical speed, in metres per second, from a 5K race time in seconds.
    ///
    /// - Precondition: `seconds > 0`.
    public static func criticalSpeed(fiveKSeconds seconds: TimeInterval) -> Double {
        precondition(seconds > 0, "A 5K time must be positive.")
        return 5000 / seconds * fiveKCriticalSpeedShare
    }

    /// Estimates critical speed, in metres per second, from workouts with the two-point model:
    /// the runner's best grade-adjusted average speed over 3 and over 12 minutes, anywhere in the
    /// workouts, gives CS = (d₁₂ − d₃) / (t₁₂ − t₃). Easy running alone estimates about the easy
    /// speed, so only hard efforts move an established value up. Walking is left out, so a
    /// run-walk session counts only through a running block of 12 minutes or more. Returns nil
    /// when no workout holds 12 minutes of unbroken running or the estimate is implausible.
    public static func estimateCriticalSpeed(from workouts: [Workout]) -> Double? {
        let windows = criticalSpeedWindows
        let short = workouts.compactMap { bestAverageSpeed(in: $0.moments, over: windows.short) }.max()
        let long = workouts.compactMap { bestAverageSpeed(in: $0.moments, over: windows.long) }.max()
        guard let short, let long else { return nil }
        let estimate = (long * windows.long - short * windows.short) / (windows.long - windows.short)
        return plausibleCriticalSpeed.contains(estimate) ? estimate : nil
    }

    /// Sets the runner's critical speed in metres per second, or clears it with nil, which returns
    /// the classifier to the absolute anchors. `date` starts the hold; pass the date of the race
    /// or effort the value comes from.
    ///
    /// - Precondition: a set value lies within `plausibleCriticalSpeed`.
    public mutating func setCriticalSpeed(_ speed: Double?, asOf date: Date = Date()) {
        if let speed {
            precondition(Self.plausibleCriticalSpeed.contains(speed),
                         "Critical speed \(speed) m/s is outside \(Self.plausibleCriticalSpeed).")
        }
        criticalSpeed = speed
        criticalSpeedDate = speed == nil ? nil : date
    }

    /// The runner's threshold pace in minutes per kilometre, read from `criticalSpeed`.
    public var thresholdPace: Double? { criticalSpeed.map(Self.pace(fromSpeed:)) }

    // MARK: Internal machinery

    /// Refines a set critical speed from the history after a run. An estimate at or above the
    /// current value rises to it (by at most `criticalSpeedMaximumRise`) and restarts the hold.
    /// A lower estimate holds the value until `criticalSpeedHold` has passed since the last
    /// supporting effort, then lets it fall by at most `criticalSpeedMaximumDecline` per run.
    /// An unset value stays unset: refinement never switches the scaling on by itself.
    mutating func refineCriticalSpeed(asOf date: Date) {
        guard let current = criticalSpeed,
              let estimate = Self.estimateCriticalSpeed(from: history) else { return }
        if estimate >= current * (1 - Self.criticalSpeedSupportTolerance) {
            criticalSpeed = Swift.max(current,
                                      Swift.min(estimate, current * (1 + Self.criticalSpeedMaximumRise)))
            criticalSpeedDate = date
        } else if let since = criticalSpeedDate, date.timeIntervalSince(since) > Self.criticalSpeedHold {
            criticalSpeed = Swift.max(estimate, current * (1 - Self.criticalSpeedMaximumDecline))
        }
    }

    /// The pace multiplier that moves this runner's pace into the anchors' frame: 1 when no
    /// critical speed is set. A faster runner's pace is lengthened, a slower runner's shortened.
    var paceScale: Double {
        criticalSpeed.map { $0 / Self.anchorCriticalSpeed } ?? 1
    }

    /// Metres per second from minutes per kilometre.
    static func speed(fromPace pace: Double) -> Double { 1000 / (pace * 60) }

    /// Minutes per kilometre from metres per second.
    static func pace(fromSpeed speed: Double) -> Double { 1000 / (speed * 60) }

    /// One moment's grade-adjusted speed in metres per second; 0 for a stopped or faulty reading.
    static func gradeAdjustedSpeed(_ moment: Workout.Moment) -> Double {
        guard moment.pace > 0, moment.pace.isFinite else { return 0 }
        let raw = speed(fromPace: moment.pace)
        guard raw <= maximumMomentSpeed else { return 0 }
        let grade = Swift.min(gradeAdjustment.limit, Swift.max(-gradeAdjustment.limit, moment.grade))
        let perPercent = grade >= 0 ? gradeAdjustment.uphill : gradeAdjustment.downhill
        return raw * (1 + perPercent * grade)
    }

    /// The best average grade-adjusted speed over any unbroken stretch of running at least
    /// `duration` seconds long, nil when no stretch is that long. A moment the walking gate
    /// labels ends the stretch, so a run-walk session's walks never pull the estimate down: its
    /// running blocks count only when one alone lasts the window.
    static func bestAverageSpeed(in moments: [Workout.Moment], over duration: TimeInterval) -> Double? {
        var start = 0
        var time = 0.0, distance = 0.0
        var best: Double?
        for end in moments.indices {
            if walkingEffort(for: moments[end]) != nil {
                start = end + 1
                time = 0
                distance = 0
                continue
            }
            time += moments[end].deltaTime
            distance += gradeAdjustedSpeed(moments[end]) * moments[end].deltaTime
            while start < end, time - moments[start].deltaTime >= duration {
                time -= moments[start].deltaTime
                distance -= gradeAdjustedSpeed(moments[start]) * moments[start].deltaTime
                start += 1
            }
            if time >= duration { best = Swift.max(best ?? 0, distance / time) }
        }
        return best
    }
}
