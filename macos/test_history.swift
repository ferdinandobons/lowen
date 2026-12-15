import Foundation

// Use a disposable home. Refuse to write to the user's real Application Support.
@main struct HistoryTest {
    @MainActor static func main() throws {
        let fm = FileManager.default
        let support = try fm.url(for:.applicationSupportDirectory, in:.userDomainMask,
                                 appropriateFor:nil, create:false).resolvingSymlinksInPath()
        guard let home = ProcessInfo.processInfo.environment["CFFIXED_USER_HOME"],
              URL(fileURLWithPath:home).lastPathComponent.hasPrefix("lowen-history."),
              support.path == URL(fileURLWithPath:home).resolvingSymlinksInPath()
                .appendingPathComponent("Library/Application Support").path else {
            fatalError("Run with CFFIXED_USER_HOME set to an isolated lowen-history.* directory")
        }
        let folder = support.appendingPathComponent("Lowen/Chats")
        let chat = Conversation()
        let initial = try LocalTranscript.list()
        precondition(initial.isEmpty && !chat.saveHistory && !fm.fileExists(atPath:folder.path))
        let currentID = chat.archiveID
        let first = UUID()
        let text = "## You\n\n  🔎 一番目 \n\n## Lowen\n\nAnswer"
        try LocalTranscript.save(text,id:first)
        let entry = try LocalTranscript.list().first!
        let title = try entry.title()
        let restored = try entry.read()
        precondition(title == "🔎 一番目" && restored == text)
        try LocalTranscript.save(text + "\n\nmore",id:first)
        let second = UUID()
        try LocalTranscript.save("## You\n\nSecond",id:second)
        let symlinkID = UUID()
        let link = folder.appendingPathComponent(symlinkID.uuidString + ".md")
        try fm.createSymbolicLink(at:link,withDestinationURL:folder.appendingPathComponent(first.uuidString + ".md"))
        let saved = try LocalTranscript.list()
        precondition(saved.count == 2 && saved[0].modified >= saved[1].modified)
        precondition(LocalTranscript.title(from:"Previous conversation for reference only.") == "Continued chat")
        precondition(LocalTranscript.title(from:String(repeating:"Q",count:10000)).count == 80)
        func mustFail(_ action: () throws -> Void) {
            do { try action(); fatalError("Unexpected deletion") } catch { }
        }
        mustFail { try chat.deleteChat(symlinkID,current:false) }
        let dirID = UUID()
        let directory = folder.appendingPathComponent(dirID.uuidString + ".md")
        try fm.createDirectory(at:directory,withIntermediateDirectories:false)
        mustFail { try chat.deleteChat(dirID,current:false) }
        precondition(fm.fileExists(atPath:directory.path) && fm.fileExists(atPath:link.path))
        chat.lines = [ChatLine(kind:"user",text:"A question")]
        chat.draft = "Unsent"
        chat.busy = true
        mustFail { try chat.deleteChat(currentID,current:true) }
        chat.busy = false
        mustFail { try chat.deleteChat(first,current:true) }
        mustFail { try chat.deleteChat(currentID,current:false) }
        try chat.deleteChat(first,current:false)
        let remaining = try LocalTranscript.list()
        precondition(remaining.map(\.id) == [second] && chat.archiveID == currentID && chat.archiveRevision == 1)
        precondition(chat.lines.last?.text == "A question" && chat.draft == "Unsent")
        try chat.deleteChat(currentID,current:true)
        precondition(chat.lines.isEmpty && chat.draft == "Unsent" && chat.archiveID != currentID)
        let protected = try LocalTranscript.list()
        precondition(protected.map(\.id) == [second])
        print("PASS: optional storage, Unicode, bounded titles, update, list, symlink exclusion and deletion")
    }
}
