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

// MARK: - Signal Detection

/// Sensitivity and response bias for a yes/no detection task.
///
/// In a detection task, some trials contain a signal (a studied word, a tone, a tumor on a scan)
/// and the rest do not. Each "yes" or "no" response lands in one of four cells: a hit or a miss on
/// signal trials, a false alarm or a correct rejection on noise trials. Accuracy alone mixes two
/// separate things. One observer may be better at telling signal from noise, while another may
/// simply say "yes" more often. Signal detection theory separates them.
///
/// ``dPrime`` (d′) measures sensitivity: how far apart the signal and noise distributions sit, in
/// standard deviations. It is `z(hit rate) - z(false-alarm rate)`, where `z` is the standard
/// normal quantile. A value of 0 means no ability to tell them apart, and values around 2 or more
/// mean strong separation. ``criterion`` (c) measures response bias:
/// `-(z(hit rate) + z(false-alarm rate)) / 2`. A positive value means a conservative observer who
/// needs strong evidence before saying "yes", and a negative value means a liberal one.
///
/// A hit rate of exactly 1 or a false-alarm rate of exactly 0 makes `z` infinite, which happens
/// often with small trial counts. The ``Correction`` applied before taking `z` keeps both
/// measures finite. The observed rates stay available as ``hitRate`` and ``falseAlarmRate``.
///
/// Example:
/// ```swift
/// import Quiver
///
/// // 40 studied words and 40 new words in a recognition test.
/// let memory = SignalDetection(hits: 32, misses: 8, falseAlarms: 6, correctRejections: 34)
/// print(memory)
/// // SignalDetection: d′ = 1.816, c = 0.092 (hit rate 0.800, false-alarm rate 0.150)
/// ```
///
/// > Tip: The same four cells form a ``ConfusionMatrix``, where a hit is a true positive and a
/// > false alarm is a false positive. A classifier's ``ROCCurve`` traces the hit and false-alarm
/// > rates across every threshold instead of a single one.
public struct SignalDetection: Codable, CustomStringConvertible, Equatable, Sendable {

    /// How the rates are adjusted before taking the normal quantile.
    public enum Correction: String, Codable, Equatable, Sendable {
        /// Adds 0.5 to every cell, so the rates become `(hits + 0.5) / (signal trials + 1)` and
        /// `(falseAlarms + 0.5) / (noise trials + 1)`. Applied to every result, whether or not a
        /// rate is extreme, which keeps the estimates comparable across observers.
        case logLinear
        /// Leaves rates strictly between 0 and 1 unchanged, and replaces a rate of 0 with
        /// `0.5 / trials` and a rate of 1 with `(trials - 0.5) / trials`. Matches the hand
        /// calculation whenever no rate is extreme.
        case extremesOnly
    }

    public var description: String {
        "SignalDetection: d′ = \(String(format: "%.3f", dPrime)), c = \(String(format: "%.3f", criterion)) "
            + "(hit rate \(String(format: "%.3f", hitRate)), false-alarm rate \(String(format: "%.3f", falseAlarmRate)))"
    }

    /// Signal trials answered "yes".
    public let hits: Int

    /// Signal trials answered "no".
    public let misses: Int

    /// Noise trials answered "yes".
    public let falseAlarms: Int

    /// Noise trials answered "no".
    public let correctRejections: Int

    /// The correction applied before taking the normal quantile.
    public let correction: Correction

    /// The observed hit rate, `hits / (hits + misses)`, before any correction.
    public let hitRate: Double

    /// The observed false-alarm rate, `falseAlarms / (falseAlarms + correctRejections)`, before
    /// any correction.
    public let falseAlarmRate: Double

    /// The hit rate after ``correction``, used to compute ``dPrime`` and ``criterion``.
    public let adjustedHitRate: Double

    /// The false-alarm rate after ``correction``, used to compute ``dPrime`` and ``criterion``.
    public let adjustedFalseAlarmRate: Double

    /// Sensitivity: `z(adjustedHitRate) - z(adjustedFalseAlarmRate)`.
    public let dPrime: Double

    /// Response bias: `-(z(adjustedHitRate) + z(adjustedFalseAlarmRate)) / 2`.
    public let criterion: Double

    /// Computes sensitivity and response bias from the four response counts.
    ///
    /// - Parameters:
    ///   - hits: Signal trials answered "yes". Must not be negative.
    ///   - misses: Signal trials answered "no". Must not be negative.
    ///   - falseAlarms: Noise trials answered "yes". Must not be negative.
    ///   - correctRejections: Noise trials answered "no". Must not be negative.
    ///   - correction: The adjustment applied before taking the normal quantile. Defaults to
    ///     `.logLinear`.
    public init(
        hits: Int,
        misses: Int,
        falseAlarms: Int,
        correctRejections: Int,
        correction: Correction = .logLinear
    ) {
        precondition(hits >= 0 && misses >= 0 && falseAlarms >= 0 && correctRejections >= 0,
            "Response counts must not be negative")
        precondition(hits + misses > 0, "There must be at least one signal trial (hits + misses)")
        precondition(falseAlarms + correctRejections > 0,
            "There must be at least one noise trial (falseAlarms + correctRejections)")

        self.hits = hits
        self.misses = misses
        self.falseAlarms = falseAlarms
        self.correctRejections = correctRejections
        self.correction = correction

        let signalTrials = Double(hits + misses)
        let noiseTrials = Double(falseAlarms + correctRejections)
        self.hitRate = Double(hits) / signalTrials
        self.falseAlarmRate = Double(falseAlarms) / noiseTrials

        let hitAdjusted = Self.adjustedRate(count: Double(hits), trials: signalTrials, correction: correction)
        let falseAlarmAdjusted = Self.adjustedRate(
            count: Double(falseAlarms), trials: noiseTrials, correction: correction
        )
        self.adjustedHitRate = hitAdjusted
        self.adjustedFalseAlarmRate = falseAlarmAdjusted

        // Both adjusted rates lie strictly inside (0, 1), so the quantiles always exist.
        let zHit = Distributions.normal.quantile(p: hitAdjusted, mean: 0.0, standardDeviation: 1.0) ?? 0.0
        let zFalseAlarm = Distributions.normal.quantile(
            p: falseAlarmAdjusted, mean: 0.0, standardDeviation: 1.0
        ) ?? 0.0
        self.dPrime = zHit - zFalseAlarm
        self.criterion = -(zHit + zFalseAlarm) / 2.0
    }

    /// Applies a correction that moves a rate strictly inside `(0, 1)`.
    ///
    /// - Parameters:
    ///   - count: The number of "yes" responses.
    ///   - trials: The number of trials of this type. Must be positive.
    ///   - correction: The adjustment to apply.
    /// - Returns: The adjusted rate, strictly between 0 and 1.
    private static func adjustedRate(count: Double, trials: Double, correction: Correction) -> Double {
        switch correction {
        case .logLinear:
            return (count + 0.5) / (trials + 1.0)
        case .extremesOnly:
            if count == 0.0 {
                return 0.5 / trials
            }
            if count == trials {
                return (trials - 0.5) / trials
            }
            return count / trials
        }
    }
}
