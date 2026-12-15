import AppKit
import PDFKit
import CoreText

@main struct ImageTextTest {
    @MainActor static func main() async throws {
        let screenshot = URL(fileURLWithPath:CommandLine.arguments[1])
        func recognized(_ text: String) -> Bool {
            text.localizedCaseInsensitiveContains("Lowen")
        }
        let chat = Conversation()
        chat.draft = "Summarize"
        chat.importText(from:[screenshot])
        precondition(chat.readingAttachment)
        chat.send(web:false, files:false, commands:false)
        while chat.readingAttachment { try await Task.sleep(nanoseconds:50_000_000) }
        guard chat.draft.hasPrefix("Summarize\n\nImage text:\n"),
              recognized(chat.draft),
              !chat.running, chat.lines.isEmpty else {
            throw NSError(domain:"OCR failed: " + (chat.importNote ?? "no result"),code:1)
        }
        let draft = chat.draft
        chat.importText(from:[URL(string:"https://example.com/image.jpg")!])
        while chat.readingAttachment { try await Task.sleep(nanoseconds:50_000_000) }
        precondition(chat.draft == draft && chat.importNote == DocumentText.Failure.invalid.errorDescription)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:true)
        let reader = DocumentText()
        for ext in DocumentText.extensions {
            let file = dir.appendingPathComponent("test." + ext)
            try "Résumé 日本語".write(to:file, atomically:true, encoding:.utf8)
            let value = try await reader.read(file)
            precondition(value == "Document text:\nRésumé 日本語")
        }
        let long = dir.appendingPathComponent("long.txt")
        try String(repeating:"A",count:6001).write(to:long,atomically:true,encoding:.utf8)
        chat.importText(from:[long])
        while chat.readingAttachment { try await Task.sleep(nanoseconds:50_000_000) }
        precondition(chat.draft == draft && chat.importNote == DocumentText.Failure.long.errorDescription)
        let small = dir.appendingPathComponent("test.txt")
        chat.importText(from:[small,long])
        while chat.readingAttachment { try await Task.sleep(nanoseconds:50_000_000) }
        precondition(chat.draft == draft && chat.importNote == DocumentText.Failure.long.errorDescription)
        let batch = Conversation()
        batch.importText(from:[small,screenshot])
        while batch.readingAttachment { try await Task.sleep(nanoseconds:50_000_000) }
        let pair = batch.draft
        guard !pair.isEmpty else { print(batch.importNote ?? "No result"); exit(1) }
        precondition(pair.hasPrefix("[File 1] Document text:\nRésumé 日本語\n\n[File 2] Image text:"))
        let tooMany = try? await reader.readBatch(Array(repeating:small,count:6))
        precondition(tooMany == nil)
        let mixed = dir.appendingPathComponent("mixed.pdf")
        var box = CGRect(x:0,y:0,width:940,height:680)
        let context = CGContext(mixed as CFURL, mediaBox:&box,nil)!
        context.beginPDFPage(nil)
        let title = NSAttributedString(string:"Native document text", attributes:[.font:NSFont.systemFont(ofSize:26)])
        context.textPosition = CGPoint(x:60, y:580)
        CTLineDraw(CTLineCreateWithAttributedString(title),context)
        context.endPDFPage()
        context.beginPDFPage(nil)
        let source = CGImageSourceCreateWithURL(screenshot as CFURL,nil)!
        context.draw(CGImageSourceCreateImageAtIndex(source,0,nil)!, in:box)
        context.endPDFPage()
        context.closePDF()
        chat.importText(from:[mixed])
        chat.cancelAttachment()
        precondition(!chat.readingAttachment && chat.draft == draft)
        chat.importText(from:[mixed])
        while chat.readingAttachment { try await Task.sleep(nanoseconds:50_000_000) }
        guard chat.draft.contains("PDF text:\n[Page 1]\nNative document text"),
              recognized(chat.draft.components(separatedBy:"[Page 2]").last ?? ""),
              chat.draft.contains("[Page 2]"), !chat.running else {
            print(chat.importNote ?? "", chat.draft.suffix(600))
            exit(1)
        }
        print("PASS: mixed PDF, document formats, size guard and cancellation")
        print("PASS: OCR, review before send, draft preserved, remote input refused")
    }
}
