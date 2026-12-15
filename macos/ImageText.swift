import Foundation
import ImageIO
import Vision
import UniformTypeIdentifiers
import os

struct ImageText: Sendable {
    // One serial reader owns the request. Cancel must also work during perform().
    private let active = OSAllocatedUnfairLock<VNRecognizeTextRequest?>(initialState:nil)
    func cancel() {
        let current = active.withLock { $0 }
        current?.cancel()
    }

    func read(_ url: URL) throws -> String {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let type = CGImageSourceGetType(source), UTType(type as String)?.conforms(to:.image) == true
        else { throw DocumentText.Failure.invalid }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 2048
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
        else { throw DocumentText.Failure.invalid }
        return try recognize(image)
    }

    func recognize(_ image: CGImage) throws -> String {
        do {
            return try recognize(image, level:.accurate)
        } catch {
            try Task.checkCancellation()
            let text = try recognize(image, level:.fast)
            return text.isEmpty ? "" : "[Fast OCR — check for recognition errors]\n" + text
        }
    }

    private func recognize(_ image: CGImage, level: VNRequestTextRecognitionLevel) throws -> String {
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = level
        request.automaticallyDetectsLanguage = true
        try active.withLock {
            try Task.checkCancellation()
            $0 = request
        }
        defer { active.withLock { $0 = nil } }
        try VNImageRequestHandler(cgImage:image).perform([request])
        try Task.checkCancellation()
        return (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
            .joined(separator:"\n").trimmingCharacters(in:.whitespacesAndNewlines)
    }
}
