import AppKit
import SwiftUI

enum ReleaseError: String, LocalizedError {
    case metadata = "Could not verify release information from GitHub."
    case verification = "Update rejected. Check the signature, notarization and version."
    case space = "Keep at least 5 GB free before downloading an update."
    case system = "This release needs a newer version of macOS."
    case install = "Cannot replace this app. Install the release manually from GitHub."
    var errorDescription: String? { rawValue }
}

struct MacRelease: Equatable, Sendable {
    let version: String
    let asset: URL?
    let size: Int
    static let repository = "ferdinandobons/lowen"
    static let identifier = "com.ferdinandobons.lowen"
    static let current = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? ""

    static func components(_ raw: String) throws -> [Int] {
        let numbers = raw.components(separatedBy: ".").compactMap(Int.init)
        guard numbers.count == 3, numbers.allSatisfy({ $0 >= 0 }),
              numbers.map(String.init).joined(separator: ".") == raw else { throw ReleaseError.metadata }
        return numbers
    }

    static func parse(_ data: Data, current: String) throws -> MacRelease? {
        struct Release: Decodable {
            struct Asset: Decodable { let name, browser_download_url: String; let size: Int }
            let draft, prerelease: Bool
            let tag_name: String
            let assets: [Asset]
        }
        let release = try JSONDecoder().decode(Release.self, from: data)
        let tag = release.tag_name
        guard !release.draft, !release.prerelease, tag.hasPrefix("v") else { throw ReleaseError.metadata }
        let version = String(tag.dropFirst())
        guard try components(current).lexicographicallyPrecedes(components(version)) else { return nil }
        guard let file = release.assets.first(where: { $0.name == "Lowen.dmg" }) else {
            return MacRelease(version: version, asset: nil, size: 0)
        }
        let expected = "https://github.com/\(repository)/releases/download/\(tag)/Lowen.dmg"
        guard file.browser_download_url == expected, (1...500_000_000).contains(file.size) else {
            throw ReleaseError.metadata
        }
        return MacRelease(version: version, asset: URL(string: expected), size: file.size)
    }

    static func run(_ tool: String, _ arguments: [String]) throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: tool)
        process.arguments = arguments
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        process.standardInput = FileHandle.nullDevice
        try process.run()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { throw ReleaseError.verification }
    }

    static func verify(_ url: URL, image: Bool) throws {
        let id = identifier + (image ? ".dmg" : "")
        let requirement = """
        anchor apple generic and identifier "\(id)" and certificate leaf[subject.OU] = "J3JKK4VDD6"
        and certificate leaf[field.1.2.840.113635.100.6.1.13] exists and notarized
        """
        try run("/usr/bin/codesign", ["--verify", "--strict"] + (image ? [] : ["--deep"]) + ["-R=" + requirement, url.path])
    }

    func verifyApp(_ app: URL) throws {
        guard try app.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink == false else {
            throw ReleaseError.verification
        }
        try Self.verify(app, image: false)
        let metadata = app.appendingPathComponent("Contents/Info.plist")
        guard let plist = try PropertyListSerialization.propertyList(from: Data(contentsOf: metadata), format: nil) as? [String:Any],
              plist["CFBundleIdentifier"] as? String == Self.identifier,
              plist["CFBundleShortVersionString"] as? String == version,
              plist["CFBundleVersion"] as? String == version else { throw ReleaseError.verification }
        if let minimum = plist["LSMinimumSystemVersion"] as? String {
            let os = ProcessInfo.processInfo.operatingSystemVersion
            let current = "\(os.majorVersion).\(os.minorVersion).\(os.patchVersion)"
            if current.compare(minimum, options: .numeric) == .orderedAscending { throw ReleaseError.system }
        }
    }

    func prepare() async throws -> URL {
        let fs = FileManager.default
        let staging = fs.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        guard let asset, let space = try fs.attributesOfFileSystem(forPath: fs.temporaryDirectory.path)[.systemFreeSize] as? NSNumber,
              space.int64Value >= 5_000_000_000 else { throw ReleaseError.space }
        try fs.createDirectory(at: staging, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        let image = staging.appendingPathComponent("Lowen.dmg")
        let mount = staging.appendingPathComponent("volume")
        let app = staging.appendingPathComponent("Lowen.app")
        var mounted = false
        do {
            try await ReleaseTransport.download(asset, size: size, to: image)
            try Self.verify(image, image: true)
            try fs.createDirectory(at: mount, withIntermediateDirectories: false)
            try Self.run("/usr/bin/hdiutil", ["attach", "-readonly", "-nobrowse", "-noautoopen", "-mountpoint", mount.path, image.path])
            mounted = true
            let source = mount.appendingPathComponent("Lowen.app")
            try verifyApp(source)
            try fs.copyItem(at: source, to: app)
            try Self.run("/usr/bin/hdiutil", ["detach", mount.path])
            mounted = false
            try verifyApp(app)
            try fs.removeItem(at: image)
            return app
        } catch {
            if mounted {
                do {
                    try Self.run("/usr/bin/hdiutil", ["detach", mount.path])
                    mounted = false
                } catch { /* Leave the mounted volume untouched. */ }
            }
            // Never recurse into a mount point, even when detach fails.
            if !mounted { try? fs.removeItem(at: staging) }
            throw error
        }
    }

    func install(_ app: URL) throws {
        let installed = Bundle.main.bundleURL
        let dest = installed.deletingLastPathComponent().standardizedFileURL.path
        guard ["/Applications", FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Applications").path].contains(dest),
              installed.lastPathComponent == "Lowen.app",
              installed.resolvingSymlinksInPath().path == installed.path,
              try Self.components(Self.current).lexicographicallyPrecedes(Self.components(version)) else {
            throw ReleaseError.install
        }
        try Self.verify(installed, image: false)
        try verifyApp(app)
        // Same-volume atomic exchange. On failure the installed application remains intact.
        guard renamex_np(app.path, installed.path, UInt32(RENAME_SWAP)) == 0 else { throw ReleaseError.install }
        if (try? FileManager.default.trashItem(at: app, resultingItemURL: nil)) != nil {
            try? FileManager.default.removeItem(at: app.deletingLastPathComponent())
        }
    }
}

private final class ReleaseTransport: NSObject, URLSessionDownloadDelegate, Sendable {
    let limit: Int64
    init(_ limit: Int) { self.limit = Int64(limit) }
    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
        let allowed = ["github.com", "api.github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"]
        guard let url = request.url, url.scheme == "https", allowed.contains(url.host ?? ""),
              url.user == nil, url.password == nil, url.port == nil else { return completionHandler(nil) }
        completionHandler(request)
    }
    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {}
    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
                    totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
        if totalBytesWritten > limit { downloadTask.cancel() }
    }

    static func download(_ url: URL, size: Int?, to target: URL) async throws {
        let limit = size ?? 2_000_000
        let config = URLSessionConfiguration.ephemeral
        config.httpShouldSetCookies = false
        config.urlCredentialStorage = nil
        config.timeoutIntervalForResource = size == nil ? 30 : 900
        let session = URLSession(configuration: config)
        defer { session.invalidateAndCancel() }
        let (temp, response) = try await session.download(from: url, delegate: ReleaseTransport(limit))
        guard (response as? HTTPURLResponse)?.statusCode == 200,
              let actual = try temp.resourceValues(forKeys: [.fileSizeKey]).fileSize,
              actual <= limit, size == nil || actual == size else { throw ReleaseError.metadata }
        try FileManager.default.moveItem(at: temp, to: target)
    }

    static func check() async throws -> MacRelease? {
        let url = URL(string: "https://api.github.com/repos/\(MacRelease.repository)/releases/latest")!
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try await download(url, size: nil, to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        return try MacRelease.parse(Data(contentsOf: file), current: MacRelease.current)
    }
}

@MainActor
private final class UpdateState: ObservableObject {
    static let shared = UpdateState()
    @Published var working = false
    @Published var status = ""
    @Published var release: MacRelease?
    @Published var prepared: URL?

    func check() {
        guard !working, prepared == nil else { return }
        working = true
        release = nil
        UserDefaults.standard.set(Date(), forKey: "lastReleaseCheck")
        status = "Checking GitHub…"
        Task {
            defer { working = false }
            do {
                release = try await ReleaseTransport.check()
                if let release {
                    status = release.asset == nil ? "Version \(release.version) has no Mac installer yet." : "Version \(release.version) available."
                } else { status = "Up to date." }
            } catch { status = error.localizedDescription }
        }
    }

    func download() {
        guard let release, !working, prepared == nil else { return }
        working = true
        status = "Downloading and verifying…"
        Task {
            defer { working = false }
            do {
                prepared = try await release.prepare()
                status = "Version \(release.version) verified. Reopen Lowen after installing."
            } catch { status = error.localizedDescription }
        }
    }

    func discard() {
        if let prepared { try? FileManager.default.removeItem(at: prepared.deletingLastPathComponent()) }
        prepared = nil
        status = ""
    }
}

@MainActor
struct UpdateSettings: View {
    let busy: Bool
    @StateObject private var state = UpdateState.shared
    @AppStorage("automaticReleaseChecks") private var automatic = false
    @State private var confirm = false

    static func checkOnLaunch() {
        let settings = UserDefaults.standard
        guard settings.bool(forKey: "automaticReleaseChecks") else { return }
        let last = settings.object(forKey: "lastReleaseCheck") as? Date ?? .distantPast
        if Date().timeIntervalSince(last) >= 86400 { UpdateState.shared.check() }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Updates · \(MacRelease.current)").font(.headline)
                Spacer()
                if state.working { ProgressView().controlSize(.small) }
                if let app = state.prepared, let release = state.release {
                    Button("Discard") { state.discard() }
                    Button("Install & Quit…") { confirm = true }.disabled(busy)
                        .alert("Install Lowen \(release.version) and quit?", isPresented: $confirm) {
                            Button("Cancel", role: .cancel) {}
                            Button("Install & Quit") {
                                guard !busy, state.prepared == app else { return }
                                do {
                                    try release.install(app)
                                    state.prepared = nil
                                    NSApp.terminate(nil)
                                } catch { state.status = error.localizedDescription }
                            }
                        } message: { Text("Save your work first. Reopen the app from Applications. Model files stay in place.") }
                } else {
                    Button("Check Now") { state.check() }.disabled(state.working)
                    if let release = state.release, release.asset != nil {
                        Button("Download (\(release.size / 1_000_000) MB)") { state.download() }.disabled(state.working || busy)
                    }
                }
            }
            Toggle("Check GitHub at launch, at most once a day", isOn: $automatic)
            Link("Releases on GitHub", destination: URL(string: "https://github.com/\(MacRelease.repository)/releases")!)
            if !state.status.isEmpty { Text(state.status).foregroundStyle(.secondary).textSelection(.enabled) }
        }
    }
}
