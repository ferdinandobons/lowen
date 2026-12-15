import AppKit
import SwiftUI

/// A web address never becomes an app, file or command link.
enum WebText {
    static func destination(_ raw: String) -> URL? {
        guard !raw.isEmpty, raw.utf8.count <= 4096,
              !raw.contains(where:{ $0.isWhitespace || $0 == "\\" }),
              let url = URL(string:raw, encodingInvalidCharacters:false),
              ["https", "http"].contains(url.scheme?.lowercased() ?? ""),
              url.user == nil, url.password == nil, url.host?.isEmpty == false else { return nil }
        return url
    }

    private static let address = try! NSRegularExpression(pattern:#"(?i)\bhttps?://[^\s<>"`]+"#)
    static let color = NSColor(srgbRed:0.60, green:0.83, blue:1, alpha:1)
    // Override AppKit's default underline in both the text and the view.
    static let linkStyle: [NSAttributedString.Key:Any] = [
        .foregroundColor:color, .underlineStyle:0, .cursor:NSCursor.pointingHand
    ]
    // Share immutable styles only. Link destinations always belong to one run.
    private static let body = style(15)
    private static let bold = style(15, .bold)
    private static let codeFont = NSFont.monospacedSystemFont(ofSize:14, weight:.regular)
    private static let title = style(13, .medium)
    private static let sourceLine = style(12,space:9)
    private static let newline = NSAttributedString(string:"\n",attributes:style(12))

    private static func style(_ size: CGFloat, _ weight: NSFont.Weight = .regular,
                              space: CGFloat = 0) -> [NSAttributedString.Key:Any] {
        let paragraph = NSMutableParagraphStyle()
        paragraph.alignment = .left
        paragraph.lineSpacing = size == 15 ? 4 : 2
        paragraph.paragraphSpacing = space
        return [
            .font:NSFont.systemFont(ofSize:size,weight:weight),
            .foregroundColor:NSColor.labelColor, .paragraphStyle:paragraph.copy()
        ]
    }

    private static func addLink(_ url: URL, to attributes: inout [NSAttributedString.Key:Any]) {
        attributes.merge(linkStyle) { _, value in value }
        attributes[.link] = url
        attributes[.toolTip] = url.absoluteString
    }

    static func results(_ sources: [WebSource]) -> NSAttributedString {
        let result = NSMutableAttributedString()
        for (index, source) in sources.enumerated() {
            let url = destination(source.url)
            let label = "\(index + 1).  " + source.title
            var heading = title, details = sourceLine
            if let url {
                addLink(url, to:&heading)
                addLink(url, to:&details)
            }
            result.append(NSAttributedString(string:label, attributes:heading))
            result.append(newline)
            let suffix = index == sources.count - 1 ? "" : "\n"
            result.append(NSAttributedString(string:source.url + suffix,attributes:details))
        }
        return result
    }

    /// A URL in single backticks is often a citation. Keep commands and code
    /// blocks literal. Never infer destinations from arbitrary tool output.
    static func answer(_ markdown: AttributedString, source: String = "") -> NSAttributedString {
        let result = NSMutableAttributedString()
        let hasFences = source.contains("```") || source.contains("~~~")
        for run in markdown.runs {
            let text = String(markdown[run.range].characters)
            let intent = run.inlinePresentationIntent ?? []
            let code = intent.contains(.code)
            var attributes = intent.contains(.stronglyEmphasized) ? bold : body
            if code {
                attributes[.font] = codeFont
            } else if intent.contains(.emphasized), let font = attributes[.font] as? NSFont {
                attributes[.font] = NSFontManager.shared.convert(font, toHaveTrait:.italicFontMask)
            }
            if intent.contains(.strikethrough) { attributes[.strikethroughStyle] = NSUnderlineStyle.single.rawValue }
            if let link = run.link, let url = destination(link.absoluteString) {
                addLink(url, to:&attributes)
            } else if code && !hasFences && run.link == nil, let url = destination(text) {
                addLink(url, to:&attributes)
            }
            let start = result.length
            result.append(NSAttributedString(string:text,attributes:attributes))
            if !code && run.link == nil && text.contains("://") {
                for match in address.matches(in:text,range:NSRange(location:0,length:result.length-start)) {
                    var value = (text as NSString).substring(with:match.range)
                    while let c = value.last, ".,;:!?".contains(c) { value.removeLast() }
                    for (left,right): (Character,Character) in [("(",")"),("[","]"),("{","}")] {
                        var extra = value.reduce(0) { $0 + ($1 == right ? 1 : $1 == left ? -1 : 0) }
                        while extra > 0 && value.last == right { value.removeLast(); extra -= 1 }
                    }
                    guard let url = destination(value) else { continue }
                    var link: [NSAttributedString.Key:Any] = [:]
                    addLink(url, to:&link)
                    result.addAttributes(link,range:NSRange(location:start+match.range.location,length:value.utf16.count))
                }
            }
        }
        return result
    }
}

/// NSTextView provides native link hit testing, pointing-hand cursors, keyboard
/// navigation and selection. Plain answers stay on the lighter SwiftUI text path.
struct WebTextView: NSViewRepresentable {
    let content: NSAttributedString

    func makeNSView(context: Context) -> NSTextView {
        let view = NSTextView(usingTextLayoutManager:false)
        view.isEditable = false
        view.isSelectable = true
        view.drawsBackground = false
        view.isHorizontallyResizable = false
        view.isVerticallyResizable = false
        view.textContainerInset = .zero
        view.textContainer?.lineFragmentPadding = 0
        view.textContainer?.widthTracksTextView = false
        view.textContainer?.heightTracksTextView = false
        view.linkTextAttributes = WebText.linkStyle
        view.setContentCompressionResistancePriority(.defaultLow,for:.horizontal)
        return view
    }

    func updateNSView(_ view: NSTextView, context: Context) {
        guard let storage = view.textStorage, !storage.isEqual(to:content) else { return }
        // A newly closed Markdown span can restyle earlier text. Append only
        // when both the text and all previous link attributes still match.
        let length = storage.length
        if length > 0 && length < content.length &&
            storage.isEqual(to:content.attributedSubstring(from:NSRange(location:0,length:length))) {
            storage.append(content.attributedSubstring(from:NSRange(location:length,length:content.length-length)))
        } else {
            storage.setAttributedString(content)
        }
        view.invalidateIntrinsicContentSize()
        view.window?.invalidateCursorRects(for:view)
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView view: NSTextView, context: Context) -> CGSize? {
        guard let width = proposal.width, width.isFinite, width > 0,
              let container = view.textContainer, let layout = view.layoutManager else { return nil }
        if container.containerSize.width != width {
            container.containerSize = CGSize(width:width,height:CGFloat.greatestFiniteMagnitude)
        }
        layout.ensureLayout(for:container)
        return CGSize(width:width,height:ceil(layout.usedRect(for:container).height))
    }
}
