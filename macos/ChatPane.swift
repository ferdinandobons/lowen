import SwiftUI
import AppKit

struct ChatPane: View {
    @Bindable var chat: Conversation
    @Binding var web: Bool
    let provider: SearchProvider
    let files, commands: Bool
    @State private var changeWeb = false
    @State private var dropping = false
    let icon: NSImage
    let modelName: String
    @FocusState private var typing: Bool
    @State private var confirmStop = false

    private var webActive: Bool { web && !chat.webPaused }
    private var webState: String { chat.webPaused ? "Paused" : web ? "On" : "Off" }

    var body: some View {
        VStack(spacing:0) {
            HStack(spacing:10) {
                Button { NotificationCenter.default.post(name:Notification.Name("ChooseModel"),object:nil) } label: {
                    HStack(spacing:6) {
                        Text(modelName).font(.headline).lineLimit(1)
                        Image(systemName:"chevron.down").font(.caption2)
                    }
                }.buttonStyle(.plain).help("Choose model")
                Spacer()
                Menu {
                    Button("Export Markdown…") {
                        do { try exportChat(chat.transcript()) } catch { chat.issue = error.localizedDescription }
                    }.disabled(chat.busy || chat.lines.isEmpty)
                    Picker("Auto unload after inactivity", selection:$chat.idleMinutes) {
                        Text("Never").tag(0)
                        ForEach([5,15,30,60],id:\.self) { Text("\($0) minutes").tag($0) }
                    }
                } label: {
                    Image(systemName:"ellipsis.circle")
                }.menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                    .help("Export and auto unload").accessibilityLabel("Chat options")
                Button { chat.reset(); typing = true } label: {
                    Label("New chat",systemImage:"square.and.pencil")
                        .font(.callout.weight(.semibold))
                        .padding(.horizontal,12).frame(height:29)
                        .foregroundStyle(.black)
                        .background(Color(red:0.60,green:0.83,blue:1),in:Capsule())
                }.buttonStyle(.plain).keyboardShortcut("n").disabled(chat.busy || chat.readingAttachment)
            }.padding(.horizontal,24).frame(height:Launcher.headerHeight)
            Divider()
            if chat.lines.isEmpty {
                VStack(spacing:12) {
                    if !chat.busy && !chat.readingAttachment {
                        Image(nsImage:icon).resizable().frame(width:74,height:74)
                            .shadow(color:.black.opacity(0.22),radius:18,y:7)
                            .accessibilityHidden(true)
                        Text("How can I help?").font(.system(size:27,weight:.semibold))
                    }
                }.frame(maxWidth:.infinity,maxHeight:.infinity)
            } else {
                ScrollViewReader { reader in
                    ScrollView {
                        LazyVStack(alignment:.leading,spacing:16) {
                            ForEach(chat.lines) { line in ChatItem(line:line).equatable() }
                            Color.clear.frame(height:1).id("end")
                        }.frame(maxWidth:.infinity,alignment:.leading).padding(.horizontal,26).padding(.vertical,20)
                    }
                    .onAppear { reader.scrollTo("end",anchor:.bottom) }
                    .background { FollowResponse(line:chat.lines.last,reader:reader) }
                }
            }
            VStack(alignment:.leading,spacing:10) {
                if let issue = chat.issue {
                    Label(issue,systemImage:"exclamationmark.triangle")
                        .foregroundStyle(.white).textSelection(.enabled).fixedSize(horizontal:false,vertical:true)
                }
                if let request = chat.approval {
                    VStack(alignment:.leading,spacing:9) {
                        Label(request.requestsCommand ? "Run a command on this Mac?" : "File access requested",systemImage:"lock.shield").font(.headline)
                        if request.requestsCommand {
                            Text("Check the folder, command and every argument. Deny requests you don’t recognize, especially instructions from web pages or files.")
                                .font(.callout).fixedSize(horizontal:false,vertical:true)
                        }
                        ScrollView {
                            Text(verbatim:request.text ?? "").font(.body.monospaced()).textSelection(.enabled)
                                .fixedSize(horizontal:false,vertical:true)
                                .frame(maxWidth:.infinity,alignment:.leading)
                        }.frame(maxHeight:130)
                        HStack {
                            Button("Deny") { chat.decide(false) }.keyboardShortcut(.cancelAction)
                            Button("Allow once") { chat.decide(true) }
                        }
                    }.padding(14).background(.white.opacity(0.1),in:RoundedRectangle(cornerRadius:12))
                } else if chat.busy {
                    HStack {
                        ProgressView().controlSize(.small)
                        Text(chat.status.isEmpty ? "Generating…" : chat.status).font(.callout).foregroundStyle(.secondary)
                    }
                } else if !chat.running && !chat.lines.isEmpty {
                    Text(chat.idleEnded ? "Model unloaded after inactivity. Start a new chat to continue." : "Session ended. Start a new chat to continue.").foregroundStyle(.secondary)
                }
                if chat.webPaused {
                    Text("Web access paused after a file read or command. Start a new chat to resume.")
                        .font(.callout).foregroundStyle(.secondary)
                }
                if chat.readingAttachment {
                    HStack { ProgressView().controlSize(.small); Text("Reading text on this Mac…"); Button("Cancel") { chat.cancelAttachment() } }
                } else if let note = chat.importNote {
                    HStack {
                        Text(verbatim:note).font(.callout).foregroundStyle(.secondary)
                        Spacer()
                        Button { chat.importNote = nil } label: { Image(systemName:"xmark") }
                            .buttonStyle(.plain).accessibilityLabel("Dismiss")
                    }
                }
                VStack(alignment:.leading,spacing:10) {
                    DraftEditor(chat:chat, typing:$typing, submit:submit)
                    HStack(spacing:12) {
                    Button { chooseAttachment() } label: {
                        Image(systemName:"plus").font(.system(size:15,weight:.medium))
                            .frame(width:28,height:28).background(.secondary.opacity(0.10),in:Circle())
                    }.buttonStyle(.plain).disabled(!chat.canStartTurn).help("Read text from a document or image (⌘O)")
                        .accessibilityLabel("Import text").keyboardShortcut("o")
                    Button {
                        if chat.running { changeWeb = true } else { web.toggle() }
                    } label: {
                        Image(systemName:"globe")
                            .font(.system(size:16,weight:.medium))
                            .frame(width:30,height:30)
                            .foregroundStyle(webActive ? Color.black : Color.white.opacity(0.88))
                            .background(webActive ? Color.white : Color(white:0.23),in:Circle())
                            .contentShape(Circle())
                    }.buttonStyle(.plain).disabled(chat.busy || chat.readingAttachment)
                        .help("Web search · \(webState) · \(provider.title)")
                        .accessibilityLabel("Web search").accessibilityValue(webState)
                        .alert(web ? "Turn off web search?" : "Turn on web search?",isPresented:$changeWeb) {
                            Button("Start New Chat") {
                                chat.stop()
                                chat.clearTranscript()
                                web.toggle()
                            }
                            Button("Cancel", role:.cancel) {}
                        } message: {
                            Text("Changing web access clears this conversation and unloads the model. Your unsent draft will stay.")
                        }
                    Menu {
                        Picker("Thinking",selection:$chat.thinking) {
                            ForEach(ThinkingLevel.allCases,id:\.self) { level in
                                Text(level.title).tag(level)
                            }
                        }.pickerStyle(.inline)
                    } label: {
                        HStack(spacing:7) {
                            Image(systemName:"brain").accessibilityHidden(true)
                            Text("Thinking · \(chat.thinking.title)").lineLimit(1)
                            Image(systemName:"chevron.down").font(.caption2).accessibilityHidden(true)
                        }.font(.callout.weight(.semibold))
                            .padding(.horizontal,12).frame(height:30)
                            .foregroundStyle(chat.thinking == .off ? Color.white : Color.black)
                            .background(chat.thinking == .off ? Color(white:0.23) : Color.white,in:Capsule())
                            .overlay(Capsule().strokeBorder(.white.opacity(0.18)))
                            .contentShape(Capsule())
                    }.menuStyle(.button).buttonStyle(.plain).menuIndicator(.hidden).fixedSize()
                        .disabled(chat.busy || chat.readingAttachment)
                        .help("Set reasoning effort for the next message. Higher levels may take longer.")
                        .accessibilityLabel("Thinking").accessibilityValue(chat.thinking.title)
                    Spacer()
                    SendButton(chat:chat,confirmStop:$confirmStop,submit:submit)
                    }
                }.padding(13)
                    .background(Color(white:0.18),in:RoundedRectangle(cornerRadius:16))
                    .overlay(RoundedRectangle(cornerRadius:16).stroke(typing ? Color.white.opacity(0.46) : Color.secondary.opacity(0.26)))
                    .shadow(color:.black.opacity(0.04),radius:8,y:4)
            }.padding(.horizontal,22).padding(.bottom,19).padding(.top,12)
        }
        .contentShape(Rectangle())
        .overlay {
            if dropping && chat.canStartTurn {
                RoundedRectangle(cornerRadius:18).strokeBorder(Color.white,style:StrokeStyle(lineWidth:2,dash:[7]))
                    .background(Color.black.opacity(0.72))
                    .overlay(Label("Drop up to 5 files to extract text",systemImage:"doc.on.doc").font(.headline))
                    .padding(10).allowsHitTesting(false)
            }
        }
        .dropDestination(for:URL.self) { urls, _ in
            guard chat.canStartTurn, !urls.isEmpty, urls.allSatisfy({ $0.isFileURL }) else { return false }
            chat.importText(from:urls)
            return true
        } isTargeted: { dropping = $0 }
        .onAppear { typing = true }
        .onChange(of:chat.readingAttachment) { _,reading in if !reading { typing = true } }
        .onChange(of:chat.busy) { _,busy in if !busy { typing = true } }
        .alert("End this chat?",isPresented:$confirmStop) {
            Button("End Chat",role:.destructive) { chat.stop() }
            Button("Cancel",role:.cancel) {}
        } message: { Text("The model will unload. Your transcript will stay visible until you start a new chat.") }
    }

    private func chooseAttachment() {
        let picker = NSOpenPanel()
        picker.allowedContentTypes = DocumentText.types
        picker.prompt = "Extract Text"
        picker.message = "Choose up to 5 files (PDF, TXT, Markdown, CSV, TSV or images). Review the text before sending."
        picker.allowsMultipleSelection = true
        if picker.runModal() == .OK { chat.importText(from:picker.urls) }
    }

    private func submit() {
        if chat.canSend { chat.send(web:web, files:files, commands:commands, provider:provider) }
        typing = true
    }
}

// Keep draft edits local to the text field and the send button.
private struct DraftEditor: View {
    @Bindable var chat: Conversation
    let typing: FocusState<Bool>.Binding
    let submit: () -> Void

    var body: some View {
        TextField("Message Lowen",text:$chat.draft,axis:.vertical)
            .lineLimit(1...6).focused(typing).font(.system(size:15))
            .textFieldStyle(.plain).padding(.vertical,4).padding(.horizontal,4)
            .disabled(!chat.canEditDraft)
            .onKeyPress(.return, phases:[.down, .repeat]) { key in
                // A rejected field submission would select the entire draft.
                if let editor = NSApp.keyWindow?.firstResponder as? NSTextView {
                    guard !editor.hasMarkedText() else { return .ignored }
                    if key.modifiers.contains(.shift) {
                        editor.insertNewlineIgnoringFieldEditor(nil)
                        return .handled
                    }
                }
                return chat.busy ? .handled : .ignored
            }
            .onSubmit(submit)
    }
}

private struct SendButton: View {
    let chat: Conversation
    @Binding var confirmStop: Bool
    let submit: () -> Void

    var body: some View {
        Button {
            if chat.busy { confirmStop = true } else { submit() }
        } label: {
            Image(systemName:chat.busy ? "stop.circle.fill" : "arrow.up.circle.fill")
                .font(.system(size:30)).foregroundStyle(Color.white)
        }.buttonStyle(.plain).disabled(!chat.busy && !chat.canSend)
            .accessibilityLabel(chat.busy ? "Stop and unload model" : "Send message")
    }
}

// Observe the streaming tail separately so typing, scrolling and sidebar state
// do not all refresh for every token.
private struct FollowResponse: View {
    let line: ChatLine?
    let reader: ScrollViewProxy
    var body: some View {
        Color.clear
            .onChange(of:line?.id) { _,_ in reader.scrollTo("end",anchor:.bottom) }
            .onChange(of:line?.text.utf8.count) { _,_ in reader.scrollTo("end",anchor:.bottom) }
    }
}

struct ChatItem: View, Equatable {
    let line: ChatLine
    // Let ordinary prose skip Markdown parsing until a delimiter arrives.
    private static let delimiters = Set("&*:<[\\_`~".utf8)
    @ViewBuilder private var answer: some View {
        let text = line.text
        if !text.utf8.contains(where:Self.delimiters.contains) {
            Text(verbatim:text).lineSpacing(4)
        } else {
            let markdown = (try? AttributedString(markdown:text, options:.init(interpretedSyntax:.inlineOnlyPreservingWhitespace)))
                ?? AttributedString(text)
            if text.contains("://") || markdown.runs.contains(where:{ $0.link != nil }) {
                WebTextView(content:WebText.answer(markdown,source:text))
            } else {
                Text(markdown).lineSpacing(4)
            }
        }
    }
    var body: some View {
        Group {
            switch line.kind {
            case "user":
                Text(verbatim:line.text).padding(13).background(Color.white.opacity(0.12),in:RoundedRectangle(cornerRadius:15))
                    .frame(maxWidth:.infinity,alignment:.trailing)
            case "answer":
                answer.frame(maxWidth:.infinity,alignment:.leading)
            case "error":
                Label { Text(verbatim:line.text) } icon: { Image(systemName:"exclamationmark.triangle") }
                    .font(.callout).frame(maxWidth:.infinity,alignment:.leading)
            case "thinking":
                VStack(alignment:.leading,spacing:5) {
                    Text("Thinking").font(.caption.bold())
                    Text(verbatim:line.text).font(.callout)
                }.foregroundStyle(.secondary)
            case "sources":
                DisclosureGroup {
                    WebTextView(content:WebText.results(line.sources))
                        .frame(maxWidth:.infinity,alignment:.leading).padding(.top,5)
                } label: {
                    Label("Sources · \(line.sources.count)" + (line.text.isEmpty ? "" : " · \(line.text)"),
                          systemImage:"list.bullet").font(.callout.weight(.medium))
                }.frame(maxWidth:.infinity,alignment:.leading)
            case "tool":
                if line.text.contains("\n") {
                    DisclosureGroup {
                        Text(verbatim:line.text).font(.callout).foregroundStyle(.secondary)
                            .multilineTextAlignment(.leading).frame(maxWidth:.infinity,alignment:.leading)
                    } label: {
                        Label("Tool results",systemImage:"list.bullet").font(.callout)
                    }.frame(maxWidth:.infinity,alignment:.leading)
                } else if line.text.hasPrefix("Fetch · https://") {
                    WebTextView(content:WebText.answer(AttributedString(line.text)))
                        .frame(maxWidth:.infinity,alignment:.leading)
                } else {
                    Label { Text(verbatim:line.text) } icon: { Image(systemName:"wrench.and.screwdriver") }
                        .font(.callout).foregroundStyle(.secondary).frame(maxWidth:.infinity,alignment:.leading)
                }
            default:
                Text(verbatim:line.text).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
        }.font(.system(size:15)).textSelection(.enabled)
    }
}

@MainActor
private func exportChat(_ text:String) throws {
    let save = NSSavePanel()
    save.nameFieldStringValue = "Lowen.md"
    save.message = "Exports messages and answers, including any text you sent from files."
    if save.runModal() == .OK, let url = save.url {
        try text.write(to:url, atomically:true, encoding:.utf8)
    }
}

private struct DeleteChatButton: View {
    let chat: Conversation
    let id: UUID
    let current: Bool
    let title: String
    var compact = true
    let deleted: () -> Void
    @State private var hovering = false
    @State private var confirming = false
    @State private var failed = false

    private var effect: String {
        if !current { return "The saved copy will be permanently deleted. Your current chat and exports will stay." }
        if chat.hasSavedCopy { return "This will clear the open chat and permanently delete its saved copy. Your draft will stay." }
        return "This unsaved chat will be cleared from memory. Your draft and other chats will stay."
    }

    var body: some View {
        Button { confirming = true } label: {
            if compact {
                Image(systemName:"trash")
                    .font(.system(size:12,weight:.medium))
                    .foregroundStyle(hovering ? Color.white : Color.white.opacity(0.65))
                    .frame(width:26,height:28)
                    .background(.white.opacity(hovering ? 0.1 : 0),in:RoundedRectangle(cornerRadius:6))
                    .contentShape(Rectangle())
            } else {
                Label("Delete…",systemImage:"trash")
            }
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .accessibilityLabel("Delete chat \(title)")
        .help("Delete chat")
        .alert("Delete this chat?",isPresented:$confirming) {
            Button("Delete",role:.destructive) {
                do { try chat.deleteChat(id,current:current); deleted() }
                catch { failed = true }
            }
            Button("Cancel",role:.cancel) {}
        } message: { Text(verbatim:"“\(title)”\n\n\(effect)") }
        .alert("Couldn’t delete this chat.",isPresented:$failed) {
            Button("OK",role:.cancel) {}
        }
    }
}

private struct SavedRow: View {
    let chat: Conversation
    let entry: LocalTranscript
    let selected: Bool
    let open: () -> Void
    let deleted: () -> Void
    @State private var title = "Saved chat"
    var body: some View {
        HStack(spacing:2) {
            Button(action:open) {
                VStack(alignment:.leading,spacing:3) {
                    Text(verbatim:title).lineLimit(1).font(.callout.weight(.medium))
                    Text(entry.modified.formatted(date:.abbreviated,time:.shortened))
                        .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }.frame(maxWidth:.infinity,alignment:.leading).padding(8).contentShape(Rectangle())
            }.buttonStyle(.plain)
            DeleteChatButton(chat:chat,id:entry.id,current:false,title:title,deleted:deleted)
        }.padding(.trailing,4)
        .background(Color.white.opacity(selected ? 0.09 : 0),in:RoundedRectangle(cornerRadius:8))
        .task(id:entry.modified) {
            let item = entry
            let name = await Task.detached(priority:.utility) { try? item.title() }.value
            if !Task.isCancelled, let name { title = name }
        }
    }
}

struct ConversationList: View {
    @Bindable var chat: Conversation
    @Binding var selected: LocalTranscript?
    @Binding var showingChat: Bool
    let currentTitle: String?
    let canChat: Bool
    @State private var entries: [LocalTranscript] = []
    @State private var failed = false

    var body: some View {
        VStack(alignment:.leading,spacing:8) {
            Text("Conversations").font(.headline)
            Toggle("Save on this Mac",isOn:$chat.saveHistory)
                .toggleStyle(.switch).controlSize(.small).font(.callout)
                .disabled(chat.busy)
                .help("Save future messages and replies as plain text, including text from documents. Turning this off keeps saved chats.")
            ScrollView {
                LazyVStack(alignment:.leading,spacing:4) {
                    if let currentTitle {
                        HStack(spacing:2) {
                            Button { selected = nil; showingChat = true } label: {
                                VStack(alignment:.leading,spacing:3) {
                                    Text(verbatim:currentTitle)
                                        .font(.callout.weight(.medium)).lineLimit(1)
                                    Text(chat.approval != nil ? "Approval requested" : chat.busy ? "In progress…" :
                                         chat.hasSavedCopy ? "Current chat" : "Current chat · Not saved")
                                        .font(.caption).foregroundStyle(.secondary).lineLimit(1).minimumScaleFactor(0.9)
                                }.frame(maxWidth:.infinity,alignment:.leading).padding(8).contentShape(Rectangle())
                            }.buttonStyle(.plain).disabled(!canChat)
                            DeleteChatButton(chat:chat,id:chat.archiveID,current:true,title:currentTitle) {}
                                .disabled(!chat.canDeleteCurrent).id(chat.archiveID)
                        }.padding(.trailing,4)
                        .background(Color.white.opacity(showingChat && selected == nil ? 0.09 : 0),in:RoundedRectangle(cornerRadius:8))
                    }
                    ForEach(entries) { entry in
                        if entry.id != chat.archiveID {
                            SavedRow(chat:chat,entry:entry,selected:selected?.id == entry.id) {
                                selected = entry
                                showingChat = true
                            } deleted: {
                                entries.removeAll { $0.id == entry.id }
                                if selected?.id == entry.id {
                                    selected = nil
                                    showingChat = canChat
                                }
                            }
                        }
                    }
                    if failed {
                        Text("Couldn’t load saved chats.").font(.caption).foregroundStyle(.secondary)
                    } else if entries.isEmpty && currentTitle == nil {
                        Text(chat.saveHistory ? "New chats will appear here." : "History is off. New chats won’t be saved.")
                            .foregroundStyle(.secondary).font(.callout).frame(maxWidth:.infinity,alignment:.leading)
                    }
                }
            }
        }.task(id:chat.archiveRevision) {
            let result = await Task.detached(priority:.utility) { try? LocalTranscript.list() }.value
            guard !Task.isCancelled else { return }
            failed = result == nil
            entries = result ?? []
        }
    }
}

struct SavedChat: View {
    let chat: Conversation
    let entry: LocalTranscript
    let canChat: Bool
    let close: () -> Void
    @State private var text = ""
    @State private var excerpt = ""
    @State private var failure: String?
    @State private var replacing = false

    var body: some View {
        VStack(alignment:.leading,spacing:14) {
            HStack {
                Label("Saved chat",systemImage:"clock").font(.headline)
                Text(entry.modified.formatted(date:.abbreviated,time:.shortened)).foregroundStyle(.secondary)
                Spacer()
                Button("Back") { close() }.keyboardShortcut(.cancelAction)
            }
            Text("Edit the copy below to choose what goes into a new draft. The original stays on this Mac.")
                .foregroundStyle(.secondary)
            TextEditor(text:$excerpt).font(.body).scrollContentBackground(.hidden)
                .padding(12).background(.white.opacity(0.055),in:RoundedRectangle(cornerRadius:12))
            Text("Editable copy · \(excerpt.count) / 6,000 characters").font(.caption).foregroundStyle(.secondary)
            if let failure { Text(failure) }
            if chat.approval != nil {
                Text("Return to the current chat to review a requested action.").font(.callout)
            } else if !canChat || !chat.canImportHistory {
                Text("Choose a model, finish any running task and clear your draft before continuing.").font(.callout)
            } else if excerpt.count > 6000 {
                HStack {
                    Text("Shorten this copy to 6,000 characters or fewer.").font(.callout)
                    Button("Keep last 6,000") { excerpt = String(excerpt.suffix(6000)) }
                }
            }
            HStack {
                DeleteChatButton(chat:chat,id:entry.id,current:false,title:LocalTranscript.title(from:text),
                                 compact:false,deleted:close)
                Spacer()
                Button("Export original…") {
                    do { try exportChat(text) } catch { failure = error.localizedDescription }
                }.disabled(text.isEmpty)
                Button("Continue in new chat") {
                    if !chat.lines.isEmpty { replacing = true }
                    else if chat.importHistory(excerpt) { close() }
                }.disabled(!canChat || !chat.canImportHistory || excerpt.count > 6000 ||
                           excerpt.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty)
            }
        }.padding(24)
        .task(id:entry.id) {
            let item = entry
            do {
                let content = try await Task.detached(priority:.userInitiated) { try item.read() }.value
                guard !Task.isCancelled else { return }
                text = content
                excerpt = content
            } catch { failure = "Couldn’t read this saved chat." }
        }
        .alert("Replace the open chat?",isPresented:$replacing) {
            Button("Start new chat") { if chat.importHistory(excerpt,replacingCurrent:true) { close() } }
            Button("Cancel",role:.cancel) {}
        } message: { Text("Unsaved messages in the current chat will be lost. The reviewed excerpt will appear in a new draft.") }
    }
}
