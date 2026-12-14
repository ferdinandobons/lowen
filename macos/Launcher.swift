import AppKit
import SwiftUI

private final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

@main
struct LowMemInfer: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    var body: some Scene {
        Window("LowMemInfer", id: "launcher") {
            Launcher()
        }
        .windowResizability(.contentSize)
        .commands { CommandGroup(replacing: .newItem) {} }
    }
}

private struct Launcher: View {
    @State private var offline = true
    @State private var error: String?

    private func launch(_ action: String) {
        guard let command = Bundle.main.url(forResource: action, withExtension: "command"),
              let terminal = NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.apple.Terminal")
        else {
            error = "Terminal or a required command is missing. Check your installation."
            return
        }
        NSWorkspace.shared.open([command], withApplicationAt: terminal,
                                configuration: NSWorkspace.OpenConfiguration()) { _, failure in
            if let failure {
                DispatchQueue.main.async { error = failure.localizedDescription }
            }
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(nsImage: NSApplication.shared.applicationIconImage)
                    .resizable().frame(width: 56, height: 56)
                VStack(alignment: .leading, spacing: 3) {
                    Text("LowMemInfer").font(.title.bold())
                    let memory = ProcessInfo.processInfo.physicalMemory / 1_073_741_824
                    Text("Apple Silicon · \(memory) GB unified memory")
                        .foregroundStyle(.secondary)
                }
            }
            Divider()
            HStack {
                Button("Open Chat") { launch(offline ? "Offline" : "Chat") }
                    .buttonStyle(.borderedProminent).keyboardShortcut(.defaultAction)
                Toggle("Offline", isOn: $offline).toggleStyle(.switch)
                Spacer()
                Button("Set Up Model") { launch("Setup") }
            }
            Text(offline ? "Web and file tools are off. Setup asks before downloading the model."
                         : "Chat can search the web and read public pages automatically. File tools ask for approval.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack {
                Button("Check Mac") { launch("Check") }
                Button("Start API Server") { launch("Serve") }
                Menu("Benchmark") {
                    Button("Run Locally") { launch("Benchmark") }
                    Button("Run and Review for GitHub…") { launch("Share") }
                }.fixedSize()
            }
            Text("Actions open in Terminal. Run one model at a time. Use /exit in chat or Control-C in the server to stop it. Closing this window leaves Terminal running.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if let error { Text(error).foregroundStyle(.red).textSelection(.enabled) }
            Divider()
            Link("Quick start and coding agent integrations",
                 destination: URL(string: "https://github.com/ferdinandobons/lowmeminfer#quick-start")!)
        }
        .padding(24).frame(width: 466)
    }
}
