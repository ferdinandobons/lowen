import AppKit
import SwiftUI

private final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationWillFinishLaunching(_ notification: Notification) {
        NSApp.appearance = NSAppearance(named: .darkAqua)
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

@main
struct Lowen: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var chat = Conversation()
    @StateObject private var tools = Tools()
    @AppStorage("showMenuBar") private var menu = false
    var body: some Scene {
        Window("Lowen", id: "launcher") {
            Launcher(chat:chat, tools:tools).preferredColorScheme(.dark).tint(.white)
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 980, height: 720)
        .windowResizability(.contentMinSize)
        .commands { CommandGroup(replacing: .newItem) {} }
        MenuBarExtra(isInserted:$menu) {
            Text("Lowen · " + (chat.running ? "Chat" : tools.serving ? "API running" : tools.running ? "Working" : "Idle"))
            if let free = MacMemory.available() { Text(String(format:"%.2f GB available", free)) }
            Button("Show Lowen") {
                NSApp.activate(ignoringOtherApps:true)
                NSApp.windows.first(where: { $0.canBecomeMain })?.makeKeyAndOrderFront(nil)
            }
            if tools.serving { Button("Stop API server") { tools.stop() } }
            if chat.running && !chat.busy { Button("Unload model") { chat.stop() } }
        } label: {
            Image("LowenMenu").renderingMode(.original).accessibilityLabel("Lowen")
        }
    }
}

struct MemoryReadout: View, Equatable {
    let pid: Int32?
    let cache: CacheSample?
    let adaptive: Bool
    private let accent = Color(red:0.60,green:0.83,blue:1)

    private func metric(_ label: String, _ amount: Double?) -> some View {
        HStack(spacing:4) {
            Text(label).foregroundStyle(.secondary)
            Spacer(minLength:2)
            Text(amount.map { String(format:"%.2f GB", $0) } ?? "—")
                .monospacedDigit().fontWeight(.medium)
        }.accessibilityElement(children:.combine)
    }

    var body: some View {
        VStack(alignment:.leading, spacing:10) {
            TimelineView(.periodic(from:.now, by:pid == nil ? 15 : 4)) { _ in
                VStack(alignment:.leading,spacing:7) {
                    metric("Available on Mac", MacMemory.available())
                        .help("Estimated RAM available to all apps, including reclaimable file cache. Swap is excluded.")
                    if let pid {
                        metric("Model engine", MacMemory.footprint(pid))
                            .help("Memory used by the engine, including the expert cache and GPU buffers.")
                    }
                }
            }
            if let cache {
                VStack(alignment:.leading,spacing:6) {
                    HStack(spacing:3) {
                        Text("Expert cache").foregroundStyle(.secondary)
                        Spacer(minLength:2)
                        Text(String(format:"%.2f / %.2f GB", Double(cache.used)/1e9, Double(cache.limit)/1e9))
                            .monospacedDigit().fontWeight(.medium)
                    }.minimumScaleFactor(0.85).lineLimit(1)
                    GeometryReader { area in
                        Capsule().fill(.white.opacity(0.1))
                            .overlay(alignment:.leading) {
                                Capsule().fill(cache.active ? accent : Color(white:0.65))
                                    .frame(width:area.size.width * cache.fraction)
                            }
                    }.frame(height:4)
                    Text("Included in model engine").font(.caption).foregroundStyle(.secondary)
                }
                .help("Expert data in memory / current cache limit. A full cache is normal.")
                .accessibilityElement(children:.combine)
            }
            if adaptive || cache?.active == true {
                let active = cache?.active == true
                HStack(spacing:5) {
                    Image(systemName:"waveform.path.ecg")
                    Text("Smart Memory").fontWeight(.semibold)
                    Spacer(minLength:0)
                    Text(cache?.status ?? "Enabled").font(.caption.bold())
                }
                .lineLimit(1).minimumScaleFactor(0.85)
                .foregroundStyle(active ? accent : Color(white:0.8))
                .padding(.horizontal,9).padding(.vertical,8)
                .background(active ? accent.opacity(0.13) : Color.white.opacity(0.055),in:RoundedRectangle(cornerRadius:9))
                .help("Smart Memory (Beta) adjusts the expert cache as other apps use or release memory. Active means the engine is monitoring RAM.")
                .accessibilityElement(children:.combine)
            }
        }.font(.callout)
    }
}

struct Launcher: View {
    static let headerHeight: CGFloat = 48
    let chat: Conversation
    @ObservedObject var tools: Tools
    @AppStorage("hasSeenSetup") private var seen = false
    @AppStorage("adaptiveMemory") private var adaptive = false
    @AppStorage("showMenuBar") private var menu = false
    @AppStorage("commandTools") private var commands = false
    @AppStorage("webSearchTools") private var web = true
    @AppStorage("searchProvider") private var provider = SearchProvider.parallel
    @AppStorage("fileTools") private var files = true
    @State private var location: ModelLocation
    @State private var showingChat: Bool
    @State private var operation = false
    @State private var selectedArchive: LocalTranscript?
    @State private var ran = false
    private var found: Bool { location.found }

    init(chat: Conversation, tools: Tools) {
        self.chat = chat
        self.tools = tools
        let initial = ModelLocation.current
        _location = State(initialValue:initial)
        _showingChat = State(initialValue:initial.found && UserDefaults.standard.bool(forKey:"hasSeenSetup"))
    }

    private var locked: Bool { tools.running || operation }
    private var editing: Bool { chat.readingAttachment || !chat.draft.isEmpty }
    private var icon: NSImage { NSApplication.shared.applicationIconImage }
    private let ram = ProcessInfo.processInfo.physicalMemory / 1_073_741_824
    private static let chip: String = {
        var bytes = [CChar](repeating: 0, count: 128)
        var count = bytes.count
        guard sysctlbyname("machdep.cpu.brand_string", &bytes, &count, nil, 0) == 0 else { return "Apple Silicon" }
        return String(cString: bytes)
    }()

    var body: some View {
        HStack(spacing:0) {
            VStack(alignment:.leading,spacing:8) {
                HStack(spacing:6) {
                    Image(nsImage:icon).resizable().frame(width:42,height:42)
                    Text("Lowen").font(.system(size:17,weight:.bold)).tracking(-0.4)
                }.frame(height:Self.headerHeight).padding(.bottom,8)
                tab(true,"Chat","bubble.left")
                tab(false,"Settings","slider.horizontal.3")
                Divider().padding(.vertical,5)
                ConversationList(chat:chat,selected:$selectedArchive,showingChat:$showingChat,
                                 currentTitle:chat.currentTitle,canChat:found && !locked)
                    .frame(maxHeight:.infinity,alignment:.top)
                if chat.running {
                    Button("End Chat & Unload") { chat.stop() }.disabled(chat.busy)
                }
                if tools.serving { Button("Stop API server") { tools.stop() } }
                Divider()
                HStack {
                    Label(Self.chip,systemImage:"cpu").font(.headline)
                    Spacer(minLength:2)
                    Text("\(ram) GiB").font(.callout.weight(.medium)).foregroundStyle(.secondary)
                }.lineLimit(1).minimumScaleFactor(0.8).padding(.top,8).padding(.bottom,3)
                    .help("Installed unified memory in GiB. Live readings below use decimal GB.")
                MemoryReadout(pid:chat.enginePID ?? tools.enginePID,cache:chat.running ? chat.cache : tools.cache,
                              adaptive:adaptive).equatable()
            }.padding(.horizontal,16).padding(.bottom,24).frame(width:216)
                .background(Color(white:0.095).ignoresSafeArea())
            Divider()
            if showingChat, let entry = selectedArchive {
                SavedChat(chat:chat,entry:entry,canChat:found && !locked) {
                    selectedArchive = nil
                    showingChat = found && !locked
                }.id(entry.id)
            } else if showingChat && (found || chat.running) {
                ChatPane(chat:chat,web:$web,provider:provider,files:files,commands:commands,icon:icon,modelName:location.displayName)
                    .ignoresSafeArea(.container,edges:.top)
            } else {
                ScrollView { settings.frame(maxWidth:680).frame(maxWidth:.infinity) }
            }
        }
        .frame(minWidth:820,minHeight:580).background(Color(white:0.13).ignoresSafeArea())
        .onAppear {
            guard !ran else { return }
            ran = true
            chat.modelDirectory = location.directory
            UpdateSettings.checkOnLaunch()
            if !seen { tools.run("check", location:location) }
        }
        .onReceive(NotificationCenter.default.publisher(for:Notification.Name("ChooseModel"))) { _ in showingChat = false }
        .onReceive(NotificationCenter.default.publisher(for:NSApplication.willTerminateNotification)) { _ in chat.stop(); tools.stop() }
        .onDisappear { chat.stop(); tools.stop() }
    }

    private func tab(_ selected:Bool,_ title:String,_ symbol:String) -> some View {
        Button { selectedArchive = nil; showingChat = selected; if selected { seen = true } } label: {
            Label(title,systemImage:symbol).font(.system(size:14,weight:.medium))
                .frame(maxWidth:.infinity,alignment:.leading).padding(11)
                .foregroundStyle(showingChat == selected ? Color.white : Color.white.opacity(0.72))
                .background(showingChat == selected ? Color.white.opacity(0.10) : .clear,in:RoundedRectangle(cornerRadius:10))
                .contentShape(Rectangle())
        }.buttonStyle(.plain).disabled(selected && (!found || locked))
    }

    private func card<Content:View>(@ViewBuilder content: () -> Content) -> some View {
        VStack(alignment:.leading,spacing:12,content:content).frame(maxWidth:.infinity,alignment:.leading)
            .padding(18).background(Color(white:0.17),in:RoundedRectangle(cornerRadius:16))
    }

    private func option(_ title: String, _ symbol: String, _ explanation: String,
                        _ binding: Binding<Bool>, beta: Bool = false) -> some View {
        HStack(alignment:.top,spacing:12) {
            Image(systemName:symbol).font(.system(size:15,weight:.medium))
                .foregroundStyle(binding.wrappedValue ? Color(red:0.60,green:0.83,blue:1) : .secondary)
                .frame(width:30,height:30)
                .background(.white.opacity(0.055),in:RoundedRectangle(cornerRadius:8))
            VStack(alignment:.leading,spacing:4) {
                HStack(spacing:6) {
                    Text(title).font(.headline)
                    if beta {
                        Text("Beta").font(.caption2.bold()).padding(.horizontal,6).padding(.vertical,2)
                            .background(.white.opacity(0.12),in:Capsule())
                    }
                }
                Text(explanation).font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal:false,vertical:true)
            }
            Spacer(minLength:12)
            Toggle(title,isOn:binding).labelsHidden().toggleStyle(.switch)
                .tint(Color(red:0.47,green:0.71,blue:0.88)).accessibilityLabel(title)
        }.padding(.vertical,2)
    }

    private var settings: some View {
        VStack(alignment:.leading,spacing:16) {
            HStack {
                Text(seen ? "Settings" : "Set up your Mac").font(.title.bold())
                Spacer()
                Button("Open Chat") { seen = true; selectedArchive = nil; showingChat = true }.disabled(!found || locked)
                    .buttonStyle(.borderedProminent).tint(Color(white:0.88)).foregroundStyle(.black)
            }
            if !seen {
                Text("Choose a model below. Lowen sizes the expert cache for your available memory before loading.").foregroundStyle(.secondary)
            }
            card {
                Label(found ? location.displayName : "Set Up Model",systemImage:"shippingbox").font(.headline)
                ModelManager(location:$location,busy:chat.running || tools.running || editing,operation:$operation) { next in
                    location = next
                    chat.modelDirectory = next.directory
                    tools.report = ""; tools.check = ""; tools.link = nil; tools.status = ""
                    if next.found { tools.run("check", location:next) }
                }
                if !found { Text("Choose an existing Qwen4 GSQ folder or download the model.").font(.callout) }
            }
            card {
                option("Smart Memory","waveform.path.ecg",
                       "Adjust the expert cache during chats and API requests as other apps use or release memory. Turn off to keep the startup limit.",
                       $adaptive,beta:true).disabled(chat.running || locked)
                Divider()
                option("Menu bar","menubar.rectangle",
                       "See available memory and stop the model or server while the app is open.",$menu)
            }
            card {
                Text("Chat tools").font(.title3.bold())
                Group {
                    option("Web search","globe",
                           "Send queries only to the selected service. The model can also open public pages directly.",$web)
                    if web {
                        HStack(spacing:12) {
                            Picker("Search service",selection:$provider) {
                                ForEach(SearchProvider.allCases,id:\.self) { service in
                                    Text(service.title).tag(service)
                                }
                            }.labelsHidden().accessibilityLabel("Search service").frame(width:145)
                            Text(provider == .parallel ? "No API key needed · Free usage limits apply" : "No API key needed")
                                .font(.caption).foregroundStyle(.secondary)
                        }.padding(.leading,42)
                    }
                    Divider()
                    option("File tools","doc.on.doc",
                           "Read text files or create new ones in ~/.lowen/files. Approve each action first.",$files)
                    Divider()
                    option("Commands","terminal",
                           "Run simple commands or trusted scripts in the same folder. Review each command before it runs. Scripts can overwrite files.",$commands)
                }.disabled(chat.running || locked)
                if web && (files || commands) {
                    Label("File reads and commands pause web access until a new chat.",systemImage:"lock")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if chat.running { Text("Unload the model before changing these settings.").font(.callout) }
            }
            card { ToolPanel(tools:tools,found:found,busy:chat.running || operation) }
            card { UpdateSettings(busy:chat.running || locked || editing || !chat.lines.isEmpty) }
            HStack {
                Link("Quick start",destination:URL(string:"https://github.com/ferdinandobons/lowen#quick-start")!)
                Spacer()
                Link("Connect a coding agent",destination:URL(string:"https://github.com/ferdinandobons/lowen/blob/main/docs/USAGE.md#coding-agents")!)
            }
        }.padding(24)
    }
}
