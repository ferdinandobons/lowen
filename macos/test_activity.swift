import Foundation

// Drive the actual app pipe with a fake worker. No model or network required.
@main struct ActivityTest {
    @MainActor static func main() async throws {
        let worker = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let script = """
        #!/bin/sh
        test "$LOWEN_COMMANDS" = 1 || exit 1
        case " $* " in *" --web --files --search-provider parallel "*) ;; *) exit 2 ;; esac
        echo '{"type":"memory","cache":{"used":0,"limit":880000000,"state":"waiting for sample"}}'
        echo '{"type":"ready"}'
        read -r line || exit 1
        case "$line" in *Test*) ;; *) exit 5 ;; esac
        echo '{"type":"tool","text":"Search · parallel · coffee"}'
        echo '{"type":"activity","text":"Searching the web"}'
        echo '{"type":"memory","cache":{"used":870000000,"limit":880000000,"state":"monitoring"}}'
        sleep 0.4
        echo '{"type":"activity","text":""}'
        echo '{"type":"sources","text":"16 links screened","sources":[{"title":"Coffee","url":"https://example.org/coffee"}]}'
        echo '{"type":"approval","operation":"run_command","id":"one","text":"pwd"}'
        echo '{"type":"memory","cache":{"used":880000000,"limit":1005000000,"state":"resized"}}'
        read -r line || exit 1
        echo '{"type":"thinking","text":"note"}'
        echo '{"type":"answer","text":"Do"}'
        sleep 0.4
        echo '{"type":"answer","text":"ne"}'
        echo '{"type":"done"}'
        read -r line
        echo '{"type":"error","text":"No answer could be generated."}'
        echo '{"type":"done"}'
        read -r line
        echo '{"type":"answer","text":"Retry complete"}'
        echo '{"type":"done"}'
        read -r line
        echo '{"type":"done"}'
        read -r line
        echo '{"type":"answer","text":"Saved"}'
        echo '{"type":"done"}'
        read -r line
        case "$line" in *new*) ;; *) exit 4 ;; esac
        echo '{"type":"done"}'
        read -r line
        echo '{"type":"answer","text":"Still working"}'
        read -r line
        """
        try script.write(to:worker,atomically:true,encoding:.utf8)
        try FileManager.default.setAttributes([.posixPermissions:0o700],ofItemAtPath:worker.path)
        let chat = Conversation()
        precondition(!chat.saveHistory)
        defer { chat.stop() }
        func waitFor(_ predicate: () -> Bool) async throws {
            for _ in 0..<200 {
                if predicate() { return }
                try await Task.sleep(nanoseconds:20_000_000)
            }
            fatalError("Activity timeout")
        }
        let attachment = Conversation()
        let file = worker.appendingPathExtension("TXT")
        try "Fresh text".write(to:file, atomically:true, encoding:.utf8)
        precondition(DocumentText.isTextOnly([file]))
        precondition(!DocumentText.isTextOnly([file, worker.appendingPathExtension("pdf")]))
        attachment.draft = "Existing draft"
        attachment.importText(from:[file, file])
        precondition(attachment.readingAttachment && !attachment.canSend)
        attachment.cancelAttachment()
        precondition(attachment.canSend && attachment.draft == "Existing draft")
        attachment.importText(from:[file])
        try await waitFor { !attachment.readingAttachment }
        precondition(attachment.draft == "Existing draft\n\nDocument text:\nFresh text")
        precondition(CacheSample(used:0,limit:880000000,state:"waiting for sample").status == "Starting")
        // A failed launch restores the first prompt without overwriting later typing.
        for followUp in ["", "Next question"] {
            let failed = Conversation()
            failed.draft = "Initial prompt"
            failed.send(web:true,files:true,commands:false,python:worker)
            precondition(failed.busy && failed.draft.isEmpty)
            failed.draft = followUp
            try await waitFor { !failed.running }
            precondition(failed.issue != nil && failed.draft == (followUp.isEmpty ? "Initial prompt" : followUp))
            precondition(followUp.isEmpty ? failed.lines.isEmpty : failed.lines.first?.text == "Initial prompt")
        }
        chat.draft = "Test"
        chat.send(web:true,files:true,commands:true,python:worker)
        precondition(chat.busy && chat.draft.isEmpty && chat.canEditDraft)
        chat.draft = "Try"
        precondition(!chat.canSend && !chat.canStartTurn)
        chat.send(web:true,files:true,commands:true)
        try await waitFor { chat.status == "Searching the web…" && chat.cache?.active == true }
        precondition(chat.draft == "Try" && chat.canEditDraft && !chat.canSend)
        precondition(chat.currentTitle == "Test" && !chat.canImportHistory)
        precondition(chat.lines.last?.text == "Search · parallel · coffee")
        try await waitFor { chat.approval?.requestsCommand == true && chat.cache?.limit == 1005000000 }
        precondition(chat.lines.last?.sources.first?.url == "https://example.org/coffee")
        precondition(chat.lines.last?.text == "16 links screened")
        precondition(chat.busy && !chat.importHistory("replace",replacingCurrent:true))
        precondition(chat.canEditDraft && !chat.canSend)
        chat.decide(false)
        try await waitFor { chat.lines.last?.text == "Do" }
        chat.draft += " again"
        precondition(chat.canEditDraft && !chat.canSend)
        chat.send(web:true,files:true,commands:true)
        try await waitFor { !chat.busy }
        precondition(chat.lines.last?.text == "Done" && chat.status.isEmpty)
        precondition(chat.transcript() == "## You\n\nTest\n\n## Lowen\n\nDone")
        precondition(chat.draft == "Try again" && chat.canSend)
        chat.send(web:true,files:true,commands:true)
        precondition(chat.busy && chat.draft.isEmpty)
        chat.draft = "What happened?"
        try await waitFor { !chat.busy }
        precondition(chat.lines.last?.kind == "error" && chat.issue == nil)
        precondition(chat.draft == "What happened?" && chat.canSend)
        chat.send(web:true,files:true,commands:true)
        try await waitFor { !chat.busy }
        precondition(chat.lines.last?.text == "Retry complete")
        precondition(chat.lines.contains { $0.kind == "error" } && !chat.transcript().contains("No answer"))
        let currentID = chat.archiveID
        let previous = "## You\n\nPreviously discussed\n\n## Lowen\n\nAnswer"
        chat.draft = "Unsent"
        precondition(!chat.importHistory(previous,replacingCurrent:true) && chat.draft == "Unsent")
        chat.draft = ""
        precondition(!chat.importHistory(previous))
        precondition(!chat.importHistory(String(repeating:"A",count:6001),replacingCurrent:true))
        precondition(chat.archiveID == currentID && !chat.lines.isEmpty)
        precondition(chat.importHistory(previous,replacingCurrent:true))
        try await waitFor { !chat.busy }
        precondition(chat.archiveID != currentID && chat.currentTitle == nil && chat.lines.isEmpty)
        precondition(chat.draft.contains("> Previously discussed") && chat.draft.hasSuffix("My follow-up question: "))
        precondition(chat.running)
        guard let home = ProcessInfo.processInfo.environment["CFFIXED_USER_HOME"],
              URL(fileURLWithPath:home).lastPathComponent.hasPrefix("lowen-history.") else {
            fatalError("Use an isolated history directory")
        }
        chat.saveHistory = true
        chat.draft = "Save me"
        chat.send(web:true,files:true,commands:true)
        chat.draft = "Unsent draft"
        try await waitFor { !chat.busy }
        let saved = try LocalTranscript.list()
        precondition(saved.map(\.id) == [chat.archiveID] && chat.hasSavedCopy)
        let contents = try saved[0].read()
        precondition(contents.contains("Save me") && !contents.contains("Unsent draft"))
        try chat.deleteChat(chat.archiveID,current:true)
        try await waitFor { !chat.busy }
        let remaining = try LocalTranscript.list()
        precondition(chat.running && remaining.isEmpty && !chat.hasSavedCopy && chat.lines.isEmpty)
        precondition(chat.draft == "Unsent draft" && chat.currentTitle == nil)
        chat.send(web:true,files:true,commands:true)
        try await waitFor { chat.lines.last?.text == "Still working" }
        chat.draft = "Next 🧠\n第二行"
        chat.stop()
        try await waitFor { !chat.running }
        precondition(chat.cache == nil && !chat.canSend)
        chat.reset()
        precondition(chat.draft == "Next 🧠\n第二行" && chat.canSend)
        print("PASS: tools, live cache, approval, transcript, draft during loading and streaming, stop and continuation")
    }
}
