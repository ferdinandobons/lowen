import AppKit
import SwiftUI

struct ModelLocation {
    let directory: URL
    var found: Bool
    static let model = "Qwen4-35B-A3B-GSQ"
    static let selection = "selectedGSQFolder"
    static let home = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("models", isDirectory: true)
    static let managed = home.appendingPathComponent("Lowen/Qwen4-GSQ", isDirectory: true)
    static let download = managed.appendingPathComponent(model, isDirectory: true)
    static var standard: URL {
        let custom = ProcessInfo.processInfo.environment["LOWEN_MODEL"] ?? ""
        return custom.isEmpty ? home.appendingPathComponent(model, isDirectory: true)
            : URL(fileURLWithPath: (custom as NSString).expandingTildeInPath, isDirectory: true)
    }
    // Resolve the folder and validate its files together, once per operation.
    static var current: ModelLocation {
        if let path = UserDefaults.standard.string(forKey: selection), path.hasPrefix("/") {
            let folder = URL(fileURLWithPath:path, isDirectory:true)
            return ModelLocation(directory:folder, found:hasFiles(folder))
        }
        let folder = standard
        if hasFiles(folder) { return ModelLocation(directory:folder, found:true) }
        if ownsDownload && hasFiles(download) { return ModelLocation(directory:download, found:true) }
        return ModelLocation(directory:folder, found:false)
    }
    var displayName: String {
        let folder = directory.lastPathComponent
        return folder == Self.model ? "Qwen4-35B-A3B" : folder
    }
    static func hasFiles(_ dir: URL) -> Bool {
        let fm = FileManager.default
        guard ["config.json","tokenizer.json"].allSatisfy({ fm.isReadableFile(atPath: dir.appendingPathComponent($0).path) }),
              let data = try? Data(contentsOf: dir.appendingPathComponent("gsq.json")),
              let spec = try? JSONSerialization.jsonObject(with: data) as? [String:Any] else { return false }
        return ["gguf","ngram_gguf"].allSatisfy { key in
            guard let path = spec[key] as? String, !path.isEmpty else { return false }
            return fm.isReadableFile(atPath: URL(fileURLWithPath: path, relativeTo: dir).standardizedFileURL.path)
        }
    }

    private static let tokenKey = "managedGSQReceipt"
    private static let receipt = managed.appendingPathComponent(".managed")
    private static var safePath: Bool {
        managed.resolvingSymlinksInPath().path == home.resolvingSymlinksInPath()
            .appendingPathComponent("Lowen/Qwen4-GSQ").path
    }
    static var ownsDownload: Bool {
        guard safePath, let token = UserDefaults.standard.string(forKey: tokenKey),
              UUID(uuidString: token) != nil, receipt.resolvingSymlinksInPath().path == receipt.path,
              let text = try? String(contentsOf: receipt, encoding: .utf8) else { return false }
        return text == token
    }
    static func prepareDownload() throws {
        if ownsDownload { return }
        guard safePath else { throw CocoaError(.fileWriteNoPermission) }
        let fm = FileManager.default
        try fm.createDirectory(at: managed.deletingLastPathComponent(), withIntermediateDirectories: true)
        try fm.createDirectory(at: managed, withIntermediateDirectories: false)
        let token = UUID().uuidString
        try Data(token.utf8).write(to: receipt, options: .withoutOverwriting)
        UserDefaults.standard.set(token, forKey: tokenKey)
    }
    static func trashDownload() throws {
        guard ownsDownload else { throw CocoaError(.fileWriteNoPermission) }
        let known: Set<String> = [".managed", ".DS_Store", model, ".\(model).setup",
                                  model + "-RCO-IQ3_XXS-partial", "Qwen4-35B-A3B-ngram"]
        let files = try FileManager.default.contentsOfDirectory(atPath: managed.path)
        guard Set(files).isSubset(of: known) else {
            throw NSError(domain: "Lowen", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Unexpected files in the download folder. Review the folder in Finder first."
            ])
        }
        try FileManager.default.trashItem(at: managed, resultingItemURL: nil)
        UserDefaults.standard.removeObject(forKey: tokenKey)
    }
}

struct ModelManager: View {
    @Binding var location: ModelLocation
    let busy: Bool
    @Binding var operation: Bool
    let onVerified: (ModelLocation) -> Void
    @State private var note = ""
    @State private var confirmDownload = false
    @State private var confirmTrash = false
    @State private var process: Process?
    @State private var cancelling = false
    @AppStorage("selectedGSQFolder") private var selection = ""
    @AppStorage("managedGSQReceipt") private var receipt = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            Text(location.directory.path).font(.caption).foregroundStyle(.secondary)
                .lineLimit(1).truncationMode(.middle).textSelection(.enabled)
            HStack {
                Menu("Select model") {
                    Button("Choose GSQ folder…") { choose() }
                    if ModelLocation.hasFiles(ModelLocation.standard) {
                        Button("Default folder") { check(ModelLocation.standard) }
                    }
                    if !receipt.isEmpty && ModelLocation.ownsDownload && ModelLocation.hasFiles(ModelLocation.download) {
                        Button("App download") { check(ModelLocation.download) }
                    }
                }.fixedSize()
                Button("Verify files") { check(location.directory) }
                if !ModelLocation.hasFiles(ModelLocation.download) {
                    Button(receipt.isEmpty ? "Download…" : "Resume…") { confirmDownload = true }
                }
                if !receipt.isEmpty && ModelLocation.ownsDownload {
                    Button("Remove download…", role: .destructive) { confirmTrash = true }
                }
            }.disabled(operation || busy)
            if operation {
                HStack {
                    ProgressView().controlSize(.small)
                    Button("Cancel") { cancel() }.disabled(cancelling)
                }
            }
            if !note.isEmpty { Text(note).font(.callout).textSelection(.enabled).fixedSize(horizontal:false, vertical:true) }
        }
        .alert("Download Qwen4-35B-A3B?", isPresented: $confirmDownload) {
            Button("Cancel", role: .cancel) {}
            Button("Download") { check(ModelLocation.download, download: true) }
        } message: {
            Text("Hugging Face · ISTA-DASLab weights and Q8_0 table, plus mlx-community tokenizer and configuration. About 37 GB. Allow 40 GB free for a new download. Existing installations are kept separately.")
        }
        .alert("Move the app download to Trash?", isPresented: $confirmTrash) {
            Button("Cancel", role: .cancel) {}
            Button("Move to Trash", role: .destructive) {
                guard !busy, !operation else { return }
                do {
                    let current = location.directory
                    try ModelLocation.trashDownload()
                    if current.standardizedFileURL == ModelLocation.download.standardizedFileURL {
                        UserDefaults.standard.removeObject(forKey: ModelLocation.selection)
                    }
                    onVerified(.current)
                    note = "Download moved to Trash."
                } catch { note = error.localizedDescription }
            }
        } message: {
            Text("This moves the entire folder at \(ModelLocation.managed.path), including any partial downloads. Other folders stay in place.")
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in cancel() }
    }

    private func choose() {
        let picker = NSOpenPanel()
        picker.canChooseFiles = false
        picker.canChooseDirectories = true
        picker.message = "Select the Qwen4-35B-A3B GSQ folder containing gsq.json."
        if picker.runModal() == .OK, let url = picker.url { check(url) }
    }

    private func cancel() {
        guard let task = process, task.isRunning else { return }
        cancelling = true
        let pid = task.processIdentifier
        if pid > 1 && getpgid(pid) == pid { kill(-pid, SIGTERM) }
        else { task.terminate() }
    }

    private func check(_ folder: URL, download: Bool = false) {
        guard !busy, !operation, let root = Bundle.main.resourceURL?.appendingPathComponent("engine") else { return }
        let task = Process(), pipe = Pipe()
        task.executableURL = root.appendingPathComponent(".venv/bin/python")
        task.arguments = ["-IBu", root.appendingPathComponent("scripts/setup_model.py").path]
            + (download ? ["--managed", "--download-model"] : ["--verify-model", folder.path])
        var env = ProcessInfo.processInfo.environment
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        env["LOWEN_LAUNCHER"] = "1"
        env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        task.environment = env
        task.standardInput = FileHandle.nullDevice
        task.standardOutput = pipe
        task.standardError = pipe
        do {
            if download { try ModelLocation.prepareDownload() }
            try task.run()
        } catch { note = error.localizedDescription; return }
        process = task
        operation = true
        cancelling = false
        note = download ? "Checking free space…" : "Checking model files…"
        Task { @MainActor in
            var failure: String?
            do {
                for try await line in pipe.fileHandleForReading.bytes.lines {
                    if line.hasPrefix("Setup stopped:") { failure = String(line.prefix(350)) }
                    if !line.isEmpty { note = String(line.prefix(240)) }
                }
            } catch { failure = error.localizedDescription }
            await Task.detached { task.waitUntilExit() }.value
            if cancelling { note = download ? "Stopped. Resume when ready." : "Check cancelled." }
            else if task.terminationStatus == 0 && failure == nil && ModelLocation.hasFiles(folder) {
                selection = folder.path
                onVerified(ModelLocation(directory:folder,found:true))
                note = "Model files verified."
            } else {
                if folder.standardizedFileURL == location.directory.standardizedFileURL { location.found = false }
                note = failure ?? "Could not verify the model. \(note)"
            }
            operation = false
            process = nil
        }
    }
}
