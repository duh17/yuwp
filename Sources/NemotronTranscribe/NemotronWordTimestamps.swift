// Nemotron 3.5 Transcribe — timed subtitle items from one encoder pass.
//
// Runs the CTC timestamp head on the speech-encoder states the transcript was
// generated from, aligns the transcript (NemotronTimestampAlignment) and turns
// the timed units into Yuwp's display items.

import Foundation
import MLX
import NativeASR

struct NemotronWordTimestamps {
    let head: NemotronTimestampHead
    let fusion: NemotronTranscribeConfig.Fusion

    private typealias Alignment = NemotronTimestampAlignment

    func items(transcript: String, encoded: NemotronPerception.Output, duration: Double) -> [ForcedAlignItem] {
        var units = Alignment.units(for: transcript)
        let characterMode = Alignment.unitMode(for: Alignment.words(in: transcript)) == .characters
        for index in units.indices {
            let unit = units[index]
            let tokens = characterMode && !Alignment.isTag(unit.text)
                ? head.tokens(character: unit.text) ?? []
                : head.tokens(word: unit.text)
            units[index].tokens = tokens.allSatisfy { $0 >= 0 && $0 < head.blankID } ? tokens : []
        }
        let aligned = units.indices.filter { !units[$0].tokens.isEmpty }
        guard !aligned.isEmpty, encoded.asrStates.dim(1) > 0 else { return [] }

        // Compact CTC problem: blank is column 0, then the transcript's pieces.
        let pieces = Array(Set(aligned.flatMap { units[$0].tokens })).sorted()
        var columnOf: [Int: Int] = [:]
        for (offset, piece) in pieces.enumerated() { columnOf[piece] = offset + 1 }
        var labels = [0]
        var stateUnit: [Int?] = [nil]
        for index in aligned {
            for token in units[index].tokens {
                labels += [columnOf[token] ?? 0, 0]
                stateUnit += [index, nil]
            }
        }
        let columns = pieces.count + 1
        let logProbs = head.logProbabilities(
            states: encoded.asrStates, columns: [head.blankID] + pieces,
            core: fusion.chunkFrames, context: (fusion.leftContextFrames, fusion.rightContextFrames)
        )
        let frames = logProbs.count / columns
        let step = duration / Double(frames)
        let greedy = (0 ..< frames).map { frame -> Int in
            var best = 0
            for column in 1 ..< columns where logProbs[frame * columns + column] > logProbs[frame * columns + best] {
                best = column
            }
            return best
        }

        // Every frame is support and no speaker prior is added: the
        // reference's no-speaker mode. Yuwp's transcripts carry no speaker tags,
        // and restricting one untagged stream to a single diarized speaker (the
        // reference default when speaker logits exist) misplaces the other
        // speakers' words.
        let searched = Alignment.bandedSearch(
            logProbs: logProbs, columns: columns, labels: labels, positions: Array(0 ..< frames), greedy: greedy
        )
        guard let path = searched.path else { return [] }

        var firstFrame: [Int: Int] = [:]
        var lastFrame: [Int: Int] = [:]
        for (frame, state) in path.enumerated() where state >= 0 {
            guard let unit = stateUnit[state] else { continue }
            if firstFrame[unit] == nil { firstFrame[unit] = frame }
            lastFrame[unit] = frame
        }
        let rows: [(start: Double, end: Double)] = aligned.map { index in
            let start = Double(firstFrame[index] ?? 0) * step
            let end = min(Double((lastFrame[index] ?? 0) + 1) * step, start + Alignment.maximumTokenSeconds)
            return (start, end)
        }
        let limit = Double(Alignment.maxWordEncoderFrames * head.upsamplingFactor) * min(step, 0.08)
        let refined = Alignment.refine(rows, limit: limit)
        return displayItems(units: units, aligned: aligned, times: refined, mergeLatinRuns: characterMode)
    }

    /// Timed units as display items: punctuation stays with its unit, units the
    /// head cannot spell ride on their neighbour, and Latin letters of a
    /// Chinese or Japanese transcript re-join into their word.
    private func displayItems(
        units: [Alignment.Unit], aligned: [Int], times: [(start: Double, end: Double)], mergeLatinRuns: Bool
    ) -> [ForcedAlignItem] {
        var timeOf: [Int: (start: Double, end: Double)] = [:]
        for (index, time) in zip(aligned, times) { timeOf[index] = time }
        var items: [(item: ForcedAlignItem, word: Int, compact: Bool)] = []
        var pending = ""
        for (index, unit) in units.enumerated() {
            guard let time = timeOf[index] else {
                if let last = items.last {
                    let item = last.item
                    let text = item.text + unit.display
                    items[items.count - 1].item = ForcedAlignItem(text: text, startTime: item.startTime, endTime: item.endTime)
                } else {
                    pending += unit.display
                }
                continue
            }
            if mergeLatinRuns, let last = items.last, last.word == unit.word, !last.compact, !unit.compact {
                let item = last.item
                items[items.count - 1].item = ForcedAlignItem(
                    text: item.text + unit.display, startTime: item.startTime, endTime: max(item.endTime, time.end)
                )
                continue
            }
            items.append((ForcedAlignItem(text: pending + unit.display, startTime: time.start, endTime: time.end),
                          unit.word, unit.compact))
            pending = ""
        }
        return items.map(\.item)
    }
}
