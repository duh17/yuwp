// Cohere Transcribe 2 — scripts a decode may not write.
//
// With the auto language token, a short live window of Chinese (or of the quiet edge of
// one) often decodes as Japanese: kana inside Chinese and English text. When a session
// names the languages it may be in, greedy decoding skips every token that writes kana
// unless Japanese is one of them, and every token that writes Hangul unless Korean is.
// Han is shared by Chinese and Japanese and is never suppressed. Byte-fallback tokens
// carry no script and stay allowed. Ported from Oppi's CohereKit.

import Foundation
import MLX

/// Scripts a greedy decode may not write.
public struct CohereSuppressedScripts: OptionSet, Sendable, Hashable {
    public let rawValue: UInt8

    public init(rawValue: UInt8) {
        self.rawValue = rawValue
    }

    public static let kana = Self(rawValue: 1 << 0)
    public static let hangul = Self(rawValue: 1 << 1)

    /// The scripts no language in `languages` writes: kana unless Japanese is one, Hangul
    /// unless Korean is. Without any language, every script stays allowed.
    public init(allowing languages: [String]) {
        let codes = languages.compactMap { CohereTranscriber.promptLanguage($0) }
        guard !codes.isEmpty else {
            self = []
            return
        }
        var scripts: Self = [.kana, .hangul]
        if codes.contains("ja") { scripts.remove(.kana) }
        if codes.contains("ko") { scripts.remove(.hangul) }
        self = scripts
    }

    /// Whether a token's text writes a character of one of these scripts.
    func suppresses(_ piece: String) -> Bool {
        piece.contains { character in
            (contains(.kana) && Self.isKana(character)) || (contains(.hangul) && Self.isHangul(character))
        }
    }

    static func isKana(_ character: Character) -> Bool {
        guard let scalar = character.unicodeScalars.first else { return false }
        switch scalar.value {
        case 0x3040 ... 0x30FF, 0x31F0 ... 0x31FF, 0xFF66 ... 0xFF9F: return true
        default: return false
        }
    }

    static func isHangul(_ character: Character) -> Bool {
        guard let scalar = character.unicodeScalars.first else { return false }
        switch scalar.value {
        case 0x1100 ... 0x11FF, 0x3130 ... 0x318F, 0xA960 ... 0xA97F, 0xAC00 ... 0xD7AF, 0xD7B0 ... 0xD7FF:
            return true
        default:
            return false
        }
    }
}
