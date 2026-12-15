import Foundation

// Use a disposable home and tiny metadata fixtures. No weights or downloads.
@main struct ModelLocationTest {
    static func main() throws {
        let env = ProcessInfo.processInfo.environment
        let root = URL(fileURLWithPath:env["CFFIXED_USER_HOME"]!, isDirectory:true)
        func sameFolder(_ a: URL, _ b: URL) -> Bool {
            a.deletingLastPathComponent().resolvingSymlinksInPath().path ==
                b.deletingLastPathComponent().resolvingSymlinksInPath().path &&
                a.lastPathComponent == b.lastPathComponent
        }
        let standard = root.appendingPathComponent(ModelLocation.model, isDirectory:true)
        precondition(sameFolder(ModelLocation.standard, standard))
        let prefs = UserDefaults.standard
        precondition(!ModelLocation.current.found)
        func makeFolder(_ url: URL) throws {
            try FileManager.default.createDirectory(at:url, withIntermediateDirectories:true)
            for name in ["config.json","tokenizer.json","weights","table"] {
                try Data().write(to:url.appendingPathComponent(name))
            }
            try #"{"gguf":"weights","ngram_gguf":"table"}"#.write(
                to:url.appendingPathComponent("gsq.json"), atomically:true, encoding:.utf8)
        }
        try makeFolder(standard)
        let initial = ModelLocation.current
        precondition(initial.found && initial.displayName == "Qwen4-35B-A3B")
        let chosen = root.appendingPathComponent("Selected model", isDirectory:true)
        prefs.set(chosen.path, forKey:ModelLocation.selection)
        let missing = ModelLocation.current
        precondition(!missing.found && sameFolder(missing.directory, chosen))
        try makeFolder(chosen)
        let ready = ModelLocation.current
        precondition(ready.found && ready.displayName == "Selected model")
        try #"{"gguf":"weights","ngram_gguf":"not-here"}"#.write(
            to:chosen.appendingPathComponent("gsq.json"), atomically:true, encoding:.utf8)
        precondition(!ModelLocation.current.found)
        prefs.removeObject(forKey:ModelLocation.selection)
        let restored = ModelLocation.current
        precondition(sameFolder(restored.directory, standard) && restored.found)
        print("PASS: missing, selected and default model folders, metadata changes and missing n-gram file")
    }
}
