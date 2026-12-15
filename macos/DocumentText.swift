import Foundation
import PDFKit
import UniformTypeIdentifiers

/// Read the user's explicit selection only. No path or binary goes to the model.
actor DocumentText {
    // Keep batches serial even if the user replaces a scan while Vision is stopping.
    private nonisolated let images = ImageText()
    nonisolated func cancelRecognition() { images.cancel() }

    static let extensions = ["txt", "md", "markdown", "csv", "tsv"]
    static let types: [UTType] = [.image, .pdf] + extensions.compactMap { UTType(filenameExtension:$0) }
    static func isTextOnly(_ urls: [URL]) -> Bool {
        urls.count <= 5 && urls.allSatisfy { extensions.contains($0.pathExtension.lowercased()) }
    }

    enum Failure: LocalizedError {
        case batch, invalid, locked, long, empty, encoding, pages
        var errorDescription: String? {
            switch self {
            case .batch: return "Select 1–5 local files at a time."
            case .invalid: return "Choose a local PDF, TXT, Markdown, CSV, TSV or image up to 25 MB."
            case .locked: return "This PDF is locked or does not allow copying."
            case .long: return "More than 6,000 characters in this selection. Select a shorter excerpt and paste it here."
            case .empty: return "No readable text found. Try a clearer scan or another document."
            case .encoding: return "Save the document as UTF-8 text and try again."
            case .pages: return "Choose a PDF with up to 20 pages. Export a smaller range in Preview."
            }
        }
    }

    // Import sequentially to bound peak memory. Commit only after every file succeeds.
    func readBatch(_ urls: [URL]) throws -> String {
        guard (1...5).contains(urls.count) else { throw Failure.batch }
        var result = ""
        for (index, url) in urls.enumerated() {
            try Task.checkCancellation()
            let text = try autoreleasepool { try read(url) }
            if index > 0 { result += "\n\n" }
            if urls.count > 1 { result += "[File \(index + 1)] " }
            result += text
            if urls.count > 1 && result.count > 6000 { throw Failure.long }
        }
        return result
    }

    func read(_ url: URL) throws -> String {
        try Task.checkCancellation()
        guard url.isFileURL,
              let info = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
              info.isRegularFile == true, let size = info.fileSize, size <= 25_000_000
        else { throw Failure.invalid }
        let ext = url.pathExtension.lowercased()
        let text: String
        let label: String
        if ext == "pdf" {
            text = try pdf(url)
            label = "PDF"
        } else if Self.extensions.contains(ext) {
            guard size <= 120_000 else { throw Failure.long }
            let data = try Data(contentsOf:url)
            guard let value = String(data:data, encoding:.utf8), !value.contains("\0") else { throw Failure.encoding }
            text = value.trimmingCharacters(in:.whitespacesAndNewlines.union(CharacterSet(charactersIn:"\u{FEFF}")))
            label = "Document"
        } else {
            text = try images.read(url)
            label = "Image"
        }
        guard !text.isEmpty else { throw Failure.empty }
        guard text.count <= 6000 else { throw Failure.long }
        return label + " text:\n" + text
    }

    private func pdf(_ url: URL) throws -> String {
        guard let doc = PDFDocument(url:url), doc.pageCount > 0 else { throw Failure.invalid }
        guard !doc.isLocked, doc.allowsCopying else { throw Failure.locked }
        guard doc.pageCount <= 20 else { throw Failure.pages }
        var result = ""
        var readable = false
        for index in 0..<doc.pageCount {
            try Task.checkCancellation()
            let text: String = try autoreleasepool {
                guard let page = doc.page(at:index) else { throw Failure.invalid }
                let embedded = (page.string ?? "").trimmingCharacters(in:.whitespacesAndNewlines)
                if !embedded.isEmpty { return embedded }
                let bounds = page.bounds(for:.cropBox)
                guard bounds.width > 0, bounds.height > 0, bounds.width.isFinite, bounds.height.isFinite
                else { throw Failure.invalid }
                let scale = 2048 / max(bounds.width, bounds.height)
                let size = CGSize(width:bounds.width * scale, height:bounds.height * scale)
                let thumb = page.thumbnail(of:size, for:.cropBox)
                guard let image = thumb.cgImage(forProposedRect:nil, context:nil, hints:nil) else { throw Failure.invalid }
                return try images.recognize(image)
            }
            if !text.isEmpty { readable = true }
            result += (index == 0 ? "" : "\n\n") + "[Page \(index + 1)]\n"
            result += text.isEmpty ? "[No readable text]" : text
            guard result.count <= 6000 else { throw Failure.long }
        }
        guard readable else { throw Failure.empty }
        return result
    }
}
