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

final class GroupedKFoldTests: XCTestCase {

    // Seven participants with uneven trial counts, interleaved in the data order.
    private let participants = ["p1", "p2", "p1", "p3", "p4", "p2", "p5", "p6", "p7",
                                "p3", "p1", "p6", "p7", "p4", "p5", "p2"]
    private var rows: [Int] { Array(0..<participants.count) }

    func testReturnsKFolds() {
        XCTAssertEqual(rows.groupedKFoldIndices(groups: participants, k: 3, seed: 42).count, 3)
    }

    // Every row appears in exactly one validation fold.
    func testEveryRowValidatedExactlyOnce() {
        let folds = rows.groupedKFoldIndices(groups: participants, k: 3, seed: 7)
        var seen = [Int: Int]()
        for fold in folds {
            for index in fold.validation {
                seen[index, default: 0] += 1
            }
        }
        XCTAssertEqual(seen.count, participants.count)
        XCTAssertTrue(seen.values.allSatisfy { $0 == 1 })
    }

    // No participant ever has rows on both sides of a fold.
    func testGroupsNeverCrossTheSplit() {
        for seed in UInt64(0)..<20 {
            let folds = rows.groupedKFoldIndices(groups: participants, k: 4, seed: seed)
            for fold in folds {
                let trainGroups = Set(fold.train.map { participants[$0] })
                let validationGroups = Set(fold.validation.map { participants[$0] })
                XCTAssertTrue(trainGroups.isDisjoint(with: validationGroups))
                XCTAssertEqual(fold.train.count + fold.validation.count, participants.count)
            }
        }
    }

    func testFoldsBalancedByGroupCount() {
        // Seven groups in three folds: 3, 2, 2 groups.
        let folds = rows.groupedKFoldIndices(groups: participants, k: 3, seed: 42)
        let groupCounts = folds.map { Set($0.validation.map { participants[$0] }).count }
        XCTAssertEqual(groupCounts, [3, 2, 2])
    }

    func testIndicesAscendingWithinSets() {
        for fold in rows.groupedKFoldIndices(groups: participants, k: 3, seed: 3) {
            XCTAssertEqual(fold.train, fold.train.sorted())
            XCTAssertEqual(fold.validation, fold.validation.sorted())
        }
    }

    func testSameSeedSameFolds() {
        let first = rows.groupedKFoldIndices(groups: participants, k: 3, seed: 11)
        let second = rows.groupedKFoldIndices(groups: participants, k: 3, seed: 11)
        XCTAssertEqual(first.map { $0.validation }, second.map { $0.validation })
    }

    func testDifferentSeedsChangeAssignment() {
        let assignments = Set((UInt64(0)..<10).map { seed in
            rows.groupedKFoldIndices(groups: participants, k: 3, seed: seed).map { $0.validation }
        })
        XCTAssertGreaterThan(assignments.count, 1)
    }

    func testOneGroupPerFoldIsLeaveOneGroupOut() {
        let groups = [1, 1, 2, 2, 3, 3]
        let folds = [0, 1, 2, 3, 4, 5].groupedKFoldIndices(groups: groups, k: 3, seed: 0)
        let validationGroups = folds.map { Set($0.validation.map { groups[$0] }) }
        XCTAssertTrue(validationGroups.allSatisfy { $0.count == 1 })
        XCTAssertEqual(Set(validationGroups.flatMap { $0 }), [1, 2, 3])
    }

    func testRowLevelAndGroupedFoldsAnswerDifferentQuestions() {
        // Row-level folds put the same participant on both sides; grouped folds never do.
        let rowFolds = rows.kFoldIndices(k: 4, seed: 42)
        let leaks = rowFolds.contains { fold in
            !Set(fold.train.map { participants[$0] })
                .isDisjoint(with: Set(fold.validation.map { participants[$0] }))
        }
        XCTAssertTrue(leaks)
    }
}
