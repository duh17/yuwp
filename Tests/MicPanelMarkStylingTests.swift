import AppKit
import Testing
@testable import Yuwp

@Suite("MicPanel final-pass marks")
struct MicPanelMarkStylingTests {
    @Test func changedWordsUseGreenFillAndUnderline() throws {
        let styling = MicPanelMarkStyling.resolve(isHighContrast: false)
        let attributes = styling.wordAttributes
        let fill = try #require(attributes[.backgroundColor] as? NSColor)
        let underlineStyle = try #require(attributes[.underlineStyle] as? Int)
        let underlineColor = try #require(attributes[.underlineColor] as? NSColor)

        #expect(fill == MicPanelMarkStyling.green.withAlphaComponent(0.28))
        #expect(underlineStyle == NSUnderlineStyle.single.rawValue)
        #expect(underlineColor == MicPanelMarkStyling.green)
    }

    @Test func caseAndPunctuationUseGreenTextAndDottedUnderline() throws {
        let styling = MicPanelMarkStyling.resolve(isHighContrast: false)
        let attributes = styling.quietAttributes
        let textColor = try #require(attributes[.foregroundColor] as? NSColor)
        let underlineStyle = try #require(attributes[.underlineStyle] as? Int)
        let underlineColor = try #require(attributes[.underlineColor] as? NSColor)

        #expect(textColor == MicPanelMarkStyling.green)
        #expect(underlineStyle == NSUnderlineStyle([.single, .patternDot]).rawValue)
        #expect(underlineColor == MicPanelMarkStyling.green.withAlphaComponent(0.6))
        #expect(attributes[.backgroundColor] == nil)
    }

    @Test func increaseContrastStrengthensFillsAndUnderlines() throws {
        let styling = MicPanelMarkStyling.resolve(isHighContrast: true)
        let word = styling.wordAttributes
        let quiet = styling.quietAttributes

        #expect(
            (word[.backgroundColor] as? NSColor)
                == MicPanelMarkStyling.green.withAlphaComponent(0.42)
        )
        #expect((word[.underlineStyle] as? Int) == NSUnderlineStyle.thick.rawValue)
        #expect(
            (quiet[.underlineColor] as? NSColor)
                == MicPanelMarkStyling.green.withAlphaComponent(0.9)
        )
        #expect(
            (quiet[.underlineStyle] as? Int)
                == NSUnderlineStyle([.thick, .patternDot]).rawValue
        )
    }
}
