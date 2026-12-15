import AppKit
import SwiftUI

struct MacMemory {
    static func available() -> Double? {
        var vm = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: vm) / MemoryLayout<integer_t>.size)
        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }
        let n = Int(count)
        let result = withUnsafeMutablePointer(to: &vm) {
            $0.withMemoryRebound(to: integer_t.self, capacity: n) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return nil }
        let pages = Int64(vm.internal_page_count) - Int64(vm.purgeable_count) + Int64(vm.wire_count) + Int64(vm.compressor_page_count)
        return max(0, Double(ProcessInfo.processInfo.physicalMemory) - Double(max(0,pages)) * Double(vm_kernel_page_size)) / 1e9
    }
    static func footprint(_ pid: Int32?) -> Double? {
        guard let pid else { return nil }
        var info = rusage_info_v2()
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
                proc_pid_rusage(pid, RUSAGE_INFO_V2, $0)
            }
        }
        return status == 0 ? Double(info.ri_phys_footprint) / 1e9 : nil
    }
}

private struct ToolEvent: Decodable {
    let type, text: String
    let url: URL?
    let cache: CacheSample?
}
private struct Report: Decodable {
    let decode_tps, ttft_s, peak_mlx_gb, cache_gb: Double
    let swapout_mb: Int?
}

@MainActor final class Tools: ObservableObject {
    @Published var task = ""
    @Published var status = ""
    @Published var check = ""
    @Published var cache: CacheSample?
    @Published var report = ""
    @Published var link: URL?
    @Published var serving = false
    private var child: Process?
    private var pipe: Pipe?
    private var stopped = false
    var running: Bool { child != nil }
    var enginePID: Int32? { task == "serve" || task == "benchmark" ? child?.processIdentifier : nil }
    func stop() {
        guard let child, child.isRunning else { return }
        stopped = true
        status = "Stopping…"
        if serving { child.interrupt() } else { child.terminate() }
        Task {
            try? await Task.sleep(for:.seconds(8))
            if child.isRunning { child.terminate() }
        }
    }
    func run(_ action: String, location: ModelLocation = .current) {
        guard !running, let root = Bundle.main.resourceURL else { return }
        let proc = Process(), events = Pipe(), lifetime = Pipe()
        proc.executableURL = root.appendingPathComponent("engine/.venv/bin/python")
        proc.arguments = ["-IB", "-u", "-m", "lowen.desktop_tools", action]
        proc.currentDirectoryURL = FileManager.default.homeDirectoryForCurrentUser
        var env = ProcessInfo.processInfo.environment
        env["LOWEN_MODEL"] = location.found ? location.directory.path : nil
        env["HF_HUB_OFFLINE"] = "1"
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        env["LOWEN_DYNAMIC_MEMORY"] = UserDefaults.standard.bool(forKey:"adaptiveMemory") ? "1" : "0"
        proc.environment = env
        proc.standardInput = lifetime
        proc.standardOutput = events
        proc.standardError = FileHandle.nullDevice
        do { try proc.run() } catch { status = error.localizedDescription; return }
        child = proc
        pipe = lifetime
        task = action
        stopped = false
        if action == "benchmark" { report = ""; link = nil }
        if action == "check" || action == "disk" { check = "" }
        status = action == "serve" ? "Loading API server…" : action == "benchmark" ? "Measuring 64 tokens locally…" : "Checking this Mac…"
        Task {
            var received = false
            do {
                for try await line in events.fileHandleForReading.bytes.lines {
                    guard !stopped else { continue }
                    let e = try JSONDecoder().decode(ToolEvent.self, from:Data(line.utf8))
                    switch e.type {
                    case "ready": serving = true; status = e.text
                    case "memory": if cache != e.cache { cache = e.cache }
                    case "status": status = e.text
                    case "check": check = e.text; status = ""; received = true
                    case "error": status = e.text; received = true
                    case "benchmark":
                        _ = try JSONDecoder().decode(Report.self, from:Data(e.text.utf8))
                        report = e.text
                        link = e.url
                        status = ""
                        received = true
                    default: break
                    }
                }
            } catch {
                if proc.isRunning { proc.terminate() }
                status = "Could not read the engine response."
                received = true
            }
            await Task.detached { proc.waitUntilExit() }.value
            if stopped { status = "" }
            else if !received { status = "The engine stopped unexpectedly. Check your Mac and try again." }
            child = nil
            pipe = nil
            serving = false
            cache = nil
            task = ""
        }
    }
}

struct ToolPanel: View {
    @ObservedObject var tools: Tools
    let found, busy: Bool
    @State private var review = false
    @State private var saveError = ""
    var body: some View {
        VStack(alignment:.leading,spacing:14) {
            HStack {
                Label("Mac & memory",systemImage:"cpu").font(.headline)
                Spacer()
                Button("Check Mac") { tools.run("check") }.disabled(busy || tools.running)
                Button("Test SSD") { tools.run("disk") }.disabled(!found || busy || tools.running)
                    .help("Read 64 MB from the selected model")
            }
            if !tools.check.isEmpty { Text(tools.check).textSelection(.enabled).lineSpacing(4) }
            Divider()
            HStack {
                Label("Local API",systemImage:"server.rack").font(.headline)
                Spacer()
                Button("Start server") { tools.run("serve") }.disabled(!found || busy || tools.running)
            }
            if tools.serving {
                ForEach(["http://127.0.0.1:8000/v1","http://127.0.0.1:8000"],id:\.self) { url in
                    HStack {
                        Text(url.hasSuffix("v1") ? "OpenAI" : "Anthropic")
                        Text(verbatim:url).font(.system(.callout, design:.monospaced)).textSelection(.enabled)
                        Button("Copy") { NSPasteboard.general.clearContents(); NSPasteboard.general.setString(url,forType:.string) }
                    }
                }
            }
            Divider()
            HStack {
                Label("Benchmark",systemImage:"gauge.with.dots.needle.67percent").font(.headline)
                Spacer()
                Button("Run locally") { tools.run("benchmark") }.disabled(!found || busy || tools.running)
            }
            Text("64 fixed tokens · No upload · Close chat before testing.").font(.caption).foregroundStyle(.secondary)
            if let r = try? JSONDecoder().decode(Report.self, from:Data(tools.report.utf8)) {
                Text(String(format:"%.2f tokens/s   ·   %.2f s to first token   ·   %.2f GB peak MLX",r.decode_tps,r.ttft_s,r.peak_mlx_gb)).monospacedDigit()
                Text(String(format:"%.2f GB cache",r.cache_gb) + "   ·   System swap out: " + (r.swapout_mb.map { "\($0) MB" } ?? "unavailable"))
                HStack {
                    Button("Save JSON…") {
                        let panel = NSSavePanel()
                        panel.nameFieldStringValue = "Lowen-benchmark.json"
                        if panel.runModal() == .OK, let url = panel.url {
                            do { try tools.report.write(to:url, atomically:true, encoding:.utf8); saveError = "" }
                            catch { saveError = error.localizedDescription }
                        }
                    }
                    Button("Review for GitHub…") { review = true }
                }
                if !saveError.isEmpty { Text(saveError) }
            }
            if !tools.status.isEmpty || tools.running {
                HStack {
                    if tools.running && !tools.serving { ProgressView().controlSize(.small) }
                    Text(tools.status).textSelection(.enabled)
                    Spacer()
                    if tools.running { Button(tools.task == "serve" ? "Stop server" : "Cancel") { tools.stop() } }
                }
            }
        }.sheet(isPresented:$review) {
            VStack(alignment:.leading,spacing:14) {
                Text("Review your report").font(.title2.bold())
                ScrollView { Text(tools.report).font(.system(.body,design:.monospaced)).textSelection(.enabled) }
                Text("Opening a draft sends this report to GitHub and may save it in browser history. Posting makes it public with your username.")
                HStack {
                    Button("Cancel") { review = false }
                    Spacer()
                    if let url = tools.link, url.scheme == "https", url.host == "github.com", url.path == "/ferdinandobons/lowen/issues/new" {
                        Button("Open GitHub draft") { NSWorkspace.shared.open(url); review = false }
                    }
                }
            }.padding(24).frame(width:530,height:480)
        }
    }
}
