// Run against the generated assets and again against the signed, mounted app.
import AppKit

let resources = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
for scale in [1, 2] {
    let path = resources.appendingPathComponent(scale == 1 ? "LowenMenu.png" : "LowenMenu@2x.png")
    guard let icon = NSImage(contentsOf: path),
          let bitmap = NSBitmapImageRep(data: try Data(contentsOf: path)) else {
        fatalError("Missing or unreadable Lowen menu bar image")
    }
    precondition(!icon.isTemplate && icon.size == NSSize(width:18, height:18))
    precondition(bitmap.pixelsWide == 18 * scale && bitmap.pixelsHigh == 18 * scale)
    precondition(bitmap.hasAlpha && bitmap.samplesPerPixel == 4 && bitmap.bitsPerSample == 8)
    func pixel(_ x: Int, _ y: Int) -> [Int] {
        var channels = [Int](repeating: 0, count: 4)
        bitmap.getPixel(&channels, atX:x * scale, y:y * scale)
        return channels
    }
    // Sample inside the blue tile and the upper gray layer, away from antialiased edges.
    let tile = pixel(13, 2), layer = pixel(8, 7)
    precondition(pixel(0, 0)[3] == 0 && pixel(17, 0)[3] == 0)
    precondition(tile[3] == 255 && tile[2] - tile[0] > 80 && tile[1] > tile[0])
    precondition(layer[3] == 255 && layer[0] > 160 && abs(layer[2] - layer[0]) < 22)
    print("PASS: Lowen menu bar logo at \(scale)x, 18 pt, full color with transparent corners")
}
