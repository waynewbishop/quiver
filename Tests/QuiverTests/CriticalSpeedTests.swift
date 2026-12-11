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

final class CriticalSpeedTests: XCTestCase {

    // MARK: - Helpers

    private let day: TimeInterval = 86_400
    private let origin = Date(timeIntervalSince1970: 1_000_000)

    /// Minutes per kilometre from metres per second.
    private func pace(_ speed: Double) -> Double { 1000 / (speed * 60) }

    /// One-second moments, each block held at a speed in metres per second.
    private func moments(_ blocks: [(seconds: Int, speed: Double, grade: Double)]) -> [Workout.Moment] {
        blocks.flatMap { block in
            (0..<block.seconds).map { _ in
                Workout.Moment(heartRate: 150, pace: pace(block.speed), cadence: 175,
                               grade: block.grade, verticalOscillation: 7.5, altitude: 100,
                               hrTrust: 1, deltaTime: 1)
            }
        }
    }

    /// Records one outdoor run through the public API and finalizes it.
    private func run(_ tes: inout TrueEffortScore, at start: Date,
                     _ blocks: [(seconds: Int, speed: Double)]) {
        var t = 0.0
        for block in blocks {
            for _ in 0..<block.seconds {
                tes.record(heartRate: 150, pace: pace(block.speed), cadence: 175, grade: 0,
                           verticalOscillation: 7.5, altitude: 100,
                           at: start.addingTimeInterval(t))
                t += 1
            }
        }
        XCTAssertNotNil(tes.finalize())
    }

    /// A 17-minute 5K runner's flat easy running: 4:30/km, 135 bpm, 170 spm.
    private let fastEasy = Workout.Moment(heartRate: 135, pace: 4.5, cadence: 170, grade: 0,
                                          verticalOscillation: 7.8, altitude: 100, hrTrust: 1,
                                          deltaTime: 1)

    // MARK: - The anchor frame

    // The anchors' critical speed comes from their own threshold rows (median 4:54/km)
    func testAnchorCriticalSpeedIsDerivedFromThresholdRows() {
        XCTAssertEqual(TrueEffortScore.anchorCriticalSpeed, 1000 / (4.9 * 60), accuracy: 1e-9)
    }

    // MARK: - Seeding and estimation

    func testFiveKSeed() {
        XCTAssertEqual(TrueEffortScore.criticalSpeed(fiveKSeconds: 1200), 5000.0 / 1200 * 0.95,
                       accuracy: 1e-9)
    }

    // 3 minutes at 5.0 m/s then 9 at 4.5: d₁₂ − d₃ = 2430 m over 540 s, so CS = 4.5 m/s
    func testTwoPointEstimate() throws {
        let workout = Workout(moments: moments([(180, 5.0, 0), (540, 4.5, 0)]), startDate: origin)
        let estimate = try XCTUnwrap(TrueEffortScore.estimateCriticalSpeed(from: [workout]))
        XCTAssertEqual(estimate, 4.5, accuracy: 1e-6)
    }

    // The best efforts may come from different runs
    func testEstimateCombinesBestEffortsAcrossRuns() throws {
        let short = Workout(moments: moments([(180, 5.0, 0)]), startDate: origin)
        let long = Workout(moments: moments([(720, 4.625, 0)]), startDate: origin + day)
        let estimate = try XCTUnwrap(TrueEffortScore.estimateCriticalSpeed(from: [short, long]))
        XCTAssertEqual(estimate, 4.5, accuracy: 1e-6)
    }

    func testEstimateNeedsTwelveMinutes() {
        let workout = Workout(moments: moments([(600, 4.0, 0)]), startDate: origin)
        XCTAssertNil(TrueEffortScore.estimateCriticalSpeed(from: [workout]))
    }

    // A climb counts for more than its raw speed, a descent for a little less
    func testGradeAdjustedSpeed() {
        let uphill = moments([(1, 3.0, 5)])[0]
        let downhill = moments([(1, 3.0, -5)])[0]
        XCTAssertEqual(TrueEffortScore.gradeAdjustedSpeed(uphill), 3.0 * 1.165, accuracy: 1e-9)
        XCTAssertEqual(TrueEffortScore.gradeAdjustedSpeed(downhill), 3.0 * 0.91, accuracy: 1e-9)
    }

    // A GPS jump is ignored rather than inflating the best effort
    func testGPSJumpIsIgnored() {
        let jump = moments([(1, 20.0, 0)])[0]
        XCTAssertEqual(TrueEffortScore.gradeAdjustedSpeed(jump), 0)
    }

    // MARK: - Run-walk and slower runners
    //
    // Shaped on a real rehab run-walk recorded by a Stryd pod: walks at about 1.35 m/s and
    // 108 spm, running blocks of 8:45 at 2.4 to 2.6 m/s and 158 to 162 spm, VO about 5.5 cm.

    /// One-second moments for (seconds, speed, cadence) blocks on flat ground.
    private func blocks(_ list: [(seconds: Int, speed: Double, cadence: Double)]) -> [Workout.Moment] {
        list.flatMap { block in
            (0..<block.seconds).map { _ in
                Workout.Moment(heartRate: 130, pace: pace(block.speed), cadence: block.cadence,
                               grade: 0, verticalOscillation: 5.5, altitude: 10, hrTrust: 1,
                               deltaTime: 1)
            }
        }
    }

    // Walks end the window, so 8:45 running blocks never make 12 minutes: no estimate, rather
    // than one dragged down to about 2 m/s by the walking
    func testRunWalkSessionGivesNoEstimate() {
        let session = Workout(moments: blocks([(300, 1.35, 108), (525, 2.45, 160), (120, 1.35, 108),
                                               (525, 2.5, 160), (300, 1.35, 108)]),
                              startDate: origin)
        XCTAssertNil(TrueEffortScore.estimateCriticalSpeed(from: [session]))
    }

    // A walk break splits the run: the 12-minute best is the steady block alone, and the
    // 3-minute best the surge after the walk. CS = (2.4·720 − 3.0·180) / 540 = 2.2 m/s
    func testWalkBreakSplitsTheWindow() throws {
        let run = Workout(moments: blocks([(720, 2.4, 160), (60, 1.35, 108), (180, 3.0, 168)]),
                          startDate: origin)
        let estimate = try XCTUnwrap(TrueEffortScore.estimateCriticalSpeed(from: [run]))
        XCTAssertEqual(estimate, 2.2, accuracy: 1e-6)
    }

    // Any runner holding their own critical speed is read at the anchors' threshold pace
    func testCriticalSpeedLandsOnTheAnchorsThreshold() {
        for fiveK in [17.0, 25.0, 35.0] {
            var tes = TrueEffortScore()
            let speed = TrueEffortScore.criticalSpeed(fiveKSeconds: fiveK * 60)
            tes.setCriticalSpeed(speed, asOf: origin)
            XCTAssertEqual(pace(speed) * tes.paceScale,
                           pace(TrueEffortScore.anchorCriticalSpeed), accuracy: 1e-9)
        }
    }

    // A 35:00 5K runner at their own threshold, about 7:22/km, read Tempo against the absolute
    // anchors; against their own critical speed it reads Threshold
    func testSlowRunnerAtThresholdReadsThreshold() {
        let speed = TrueEffortScore.criticalSpeed(fiveKSeconds: 35 * 60)
        let atThreshold = Workout.Moment(heartRate: 158, pace: pace(speed), cadence: 162, grade: 0,
                                         verticalOscillation: 5.6, altitude: 10, hrTrust: 1,
                                         deltaTime: 1)
        var tes = TrueEffortScore()
        XCTAssertEqual(tes.effortClass(for: atThreshold), .tempo)
        tes.setCriticalSpeed(speed, asOf: origin)
        XCTAssertEqual(tes.effortClass(for: atThreshold), .threshold)
    }

    // Walking is about how the body moves, not fitness: the gate reads it the same either way
    func testWalkingIsUnchangedByCriticalSpeed() {
        let walk = blocks([(1, 1.35, 108)])[0]
        var tes = TrueEffortScore()
        let before = tes.effortClass(for: walk)
        tes.setCriticalSpeed(TrueEffortScore.criticalSpeed(fiveKSeconds: 35 * 60), asOf: origin)
        XCTAssertEqual(tes.effortClass(for: walk), before)
        XCTAssertEqual(before, .recovery)
    }

    // MARK: - Classification

    // Without a critical speed, scoring is unchanged from 1.8
    func testNoCriticalSpeedLeavesClassificationUnchanged() {
        let tes = TrueEffortScore()
        XCTAssertNil(tes.criticalSpeed)
        XCTAssertEqual(tes.paceScale, 1)
        XCTAssertEqual(tes.effortClass(for: fastEasy), .tempo)
    }

    // The fast runner's easy running reads Tempo against the absolute anchors, Easy against
    // their own threshold
    func testFastRunnersEasyPaceReadsEasy() throws {
        var tes = TrueEffortScore()
        tes.setCriticalSpeed(TrueEffortScore.criticalSpeed(fiveKSeconds: 17 * 60), asOf: origin)
        XCTAssertEqual(tes.effortClass(for: fastEasy), .easy)
        XCTAssertEqual(try XCTUnwrap(tes.thresholdPace), 3.58, accuracy: 0.01)
    }

    // Clearing the value returns to the anchors
    func testClearingCriticalSpeed() {
        var tes = TrueEffortScore()
        tes.setCriticalSpeed(4.0, asOf: origin)
        tes.setCriticalSpeed(nil)
        XCTAssertNil(tes.criticalSpeed)
        XCTAssertNil(tes.criticalSpeedDate)
        XCTAssertEqual(tes.effortClass(for: fastEasy), .tempo)
    }

    // MARK: - Refinement

    // An unset value stays unset however hard the runs: refinement never switches scaling on
    func testFinalizeDoesNotSetAnUnsetValue() {
        var tes = TrueEffortScore()
        run(&tes, at: origin, [(180, 5.0), (540, 4.5), (60, 3.0)])
        XCTAssertNil(tes.criticalSpeed)
    }

    // A hard run raises a stale seed at once, by at most 5% per run, and restarts the hold
    func testHardRunRaisesCriticalSpeed() throws {
        var tes = TrueEffortScore()
        tes.setCriticalSpeed(3.0, asOf: origin)
        let runDate = origin + 5 * day
        run(&tes, at: runDate, [(180, 5.0), (540, 4.5), (60, 3.0)])
        XCTAssertEqual(try XCTUnwrap(tes.criticalSpeed), 3.15, accuracy: 1e-9)
        XCTAssertEqual(tes.criticalSpeedDate, runDate)
    }

    // Easy running holds the value for 90 days, then lets it fall by at most 2% per run
    func testEasyRunsHoldThenDecline() throws {
        var tes = TrueEffortScore()
        tes.setCriticalSpeed(4.0, asOf: origin)
        run(&tes, at: origin + 10 * day, [(900, 3.0)])
        XCTAssertEqual(try XCTUnwrap(tes.criticalSpeed), 4.0, accuracy: 1e-9)
        run(&tes, at: origin + 100 * day, [(900, 3.0)])
        XCTAssertEqual(try XCTUnwrap(tes.criticalSpeed), 3.92, accuracy: 1e-9)
        XCTAssertEqual(tes.criticalSpeedDate, origin)
    }

    // An indoor run is scored but never refines the value
    func testIndoorRunDoesNotRefine() throws {
        var tes = TrueEffortScore()
        tes.setCriticalSpeed(3.0, asOf: origin)
        tes.location = .indoor
        run(&tes, at: origin + day, [(180, 5.0), (540, 4.5)])
        XCTAssertEqual(try XCTUnwrap(tes.criticalSpeed), 3.0, accuracy: 1e-9)
    }

    // MARK: - Persistence

    func testCodableRoundTripKeepsCriticalSpeed() throws {
        var tes = TrueEffortScore()
        tes.setCriticalSpeed(4.2, asOf: origin)
        let decoded = try JSONDecoder().decode(TrueEffortScore.self,
                                               from: JSONEncoder().encode(tes))
        XCTAssertEqual(decoded, tes)
        XCTAssertEqual(decoded.criticalSpeed, 4.2)
        XCTAssertEqual(decoded.criticalSpeedDate, origin)
    }

    // A model saved before 1.9.0 has no critical speed and decodes as nil
    func testModelSavedBeforeCriticalSpeedDecodesAsNil() throws {
        var tes = TrueEffortScore()
        tes.setCriticalSpeed(4.2, asOf: origin)
        var json = try XCTUnwrap(JSONSerialization.jsonObject(
            with: JSONEncoder().encode(tes)) as? [String: Any])
        json.removeValue(forKey: "criticalSpeed")
        json.removeValue(forKey: "criticalSpeedDate")
        let decoded = try JSONDecoder().decode(
            TrueEffortScore.self, from: JSONSerialization.data(withJSONObject: json))
        XCTAssertNil(decoded.criticalSpeed)
        XCTAssertNil(decoded.criticalSpeedDate)
    }
}
