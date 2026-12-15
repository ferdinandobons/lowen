import AppKit

// Inspect the exact attributes passed to NSTextView, without opening a browser.
@main struct WebTextTest {
    @MainActor static func main() throws {
        _ = NSApplication.shared
        let target = "https://example.org/wiki/A_(book)"
        func check(_ text:NSAttributedString, _ word:String, _ url:String?) {
            let range = (text.string as NSString).range(of:word)
            precondition(range.location != NSNotFound, "Missing \(word)")
            text.enumerateAttributes(in:range) { attributes, _, _ in
                precondition((attributes[.link] as? URL)?.absoluteString == url)
                precondition((attributes[.underlineStyle] as? Int ?? 0) == 0)
                if let url {
                    precondition(attributes[.cursor] as? NSCursor == .pointingHand)
                    precondition(attributes[.foregroundColor] as? NSColor == WebText.color)
                    precondition(attributes[.toolTip] as? String == url)
                }
                precondition((attributes[.paragraphStyle] as? NSParagraphStyle)?.alignment == .left)
            }
        }
        let sources = WebText.results([
            WebSource(title:"📝 Résumé",url:target),
            WebSource(title:"[untrusted](https://different.example/)",url:"file:///etc/hosts")
        ])
        check(sources, "Résumé", target)
        check(sources, target, target)
        check(sources, "untrusted", nil)
        let markdown = try AttributedString(
            markdown:"☕ [**Reference**](\(target)), (\(target)). \u{60}https://code.example\u{60} [Local](file:///tmp/test)",
            options:.init(interpretedSyntax:.inlineOnlyPreservingWhitespace))
        let answer = WebText.answer(markdown)
        check(answer,"Reference",target)
        check(answer,target,target)
        check(answer,"). ",nil)
        check(answer,"code.example","https://code.example")
        check(answer,"Local",nil)
        // Offsets after a styled run with emoji are UTF-16. Styles can be
        // reused, but the next run and the next answer must never inherit a URL.
        let more = try AttributedString(
            markdown:"[👩🏽‍💻 Docs](\(target)) **After** café https://two.example/a and https://three.example/b.",
            options:.init(interpretedSyntax:.inlineOnlyPreservingWhitespace))
        let links = WebText.answer(more)
        check(links,"Docs",target)
        check(links,"After",nil)
        check(links,"two.example","https://two.example/a")
        check(links,"three.example","https://three.example/b")
        check(WebText.answer(AttributedString("Independent")),"Independent",nil)
        for sample in ["`curl https://plain.example`", "```\nhttps://plain.example\n```"] {
            let code = try AttributedString(markdown:sample,options:.init(interpretedSyntax:.inlineOnlyPreservingWhitespace))
            check(WebText.answer(code,source:sample),"plain.example",nil)
        }
        for value in ["javascript:alert(1)", "data:text/html,test", "https://a@b", "https://a:pwd@b",
                      "https:///empty", "https://x\\@y", "https://example.com/\nmore", "mailto:a@b"] {
            precondition(WebText.destination(value) == nil)
        }
        precondition(WebText.linkStyle[.underlineStyle] as? Int == 0)
        print("PASS: left-aligned sources, blue links, hand cursor, no underlines, code and unsafe links stay plain")
    }
}
