import Foundation

@main
struct UpdateTests {
    static func main() throws {
        let version = "0.10.0"
        let url = "https://github.com/ferdinandobons/lowen/releases/download/v0.10.0/Lowen.dmg"
        let fixture = """
        {"tag_name":"v0.10.0","draft":false,"prerelease":false,
          "assets":[{"name":"Lowen.dmg","browser_download_url":"\(url)","size":148780955}]}
        """
        func parse(_ raw: String, _ current: String = "0.9.9") throws -> MacRelease? {
            try MacRelease.parse(Data(raw.utf8), current: current)
        }
        let release = try parse(fixture)
        precondition(release?.version == version && release?.asset?.absoluteString == url)
        for current in [version, "1.0.0", "0.10.1"] {
            let stale = try parse(fixture, current)
            precondition(stale == nil)
        }
        for (old, new) in [("false", "true"), ("v0.10.0", "v0.10.0-beta"), ("v0.10.0", "v0.10.00"),
                           ("https://", "http://"), ("github.com", "example.org"), ("148780955", "0"),
                           ("148780955", "500000001"), ("releases/download/v0.10.0", "releases/download/v0.9.1")] {
            do {
                _ = try parse(fixture.replacingOccurrences(of: old, with: new))
                fatalError("Accepted invalid release")
            } catch ReleaseError.metadata {}
        }
        let sourceOnly = try parse(fixture.replacingOccurrences(of: "Lowen.dmg", with: "source.zip"))
        precondition(sourceOnly != nil && sourceOnly?.asset == nil)
        if CommandLine.arguments.count == 3 {
            let package = URL(fileURLWithPath: CommandLine.arguments[1])
            let app = package.appendingPathComponent("image/Lowen.app")
            try MacRelease.verify(package.appendingPathComponent("Lowen.dmg"), image: true)
            let valid = MacRelease(version: CommandLine.arguments[2], asset: nil, size: 0)
            try valid.verifyApp(app)
            do {
                try MacRelease.verify(app, image: true)
                fatalError("Accepted wrong bundle identifier")
            } catch ReleaseError.verification {}
            do {
                try MacRelease(version: "999.0.0", asset: nil, size: 0).verifyApp(app)
                fatalError("Accepted wrong version")
            } catch ReleaseError.verification {}
        }
        print("Update checks passed")
    }
}
