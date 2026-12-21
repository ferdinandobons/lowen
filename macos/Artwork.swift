// Build-time AppKit artwork. Finder supplies the two real, draggable items.
import AppKit

let output = URL(fileURLWithPath: CommandLine.arguments[1])
func color(_ hex: Int, _ alpha: CGFloat = 1) -> NSColor {
    NSColor(srgbRed: CGFloat(hex >> 16) / 255, green: CGFloat(hex >> 8 & 255) / 255,
            blue: CGFloat(hex & 255) / 255, alpha: alpha)
}

func bitmap(_ file: String, _ w: Int, _ h: Int, _ scale: Int, draw: () -> Void) throws {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: w * scale, pixelsHigh: h * scale,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    let ctx = NSGraphicsContext(bitmapImageRep: rep)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = ctx
    ctx.cgContext.scaleBy(x: CGFloat(scale), y: CGFloat(scale))
    draw()
    NSGraphicsContext.restoreGraphicsState()
    try rep.representation(using: .png, properties: [:])!.write(to: output.appendingPathComponent(file))
}

let brand = URL(fileURLWithPath: "../docs/brand/lowen", isDirectory: true)
let source = brand.appendingPathComponent("mark.svg")
let mark = NSImage(contentsOf: source)!
func icon(_ size: Int) {
    let edge = CGFloat(size)
    let pad = edge * 100 / 1024
    mark.draw(in: NSRect(x:0,y:0,width:edge,height:edge).insetBy(dx:pad,dy:pad))
}

if CommandLine.arguments.contains("--brand") {
    for size in [16, 32, 180, 144] {
        let path = size == 144 ? "../../../lowen/mark.png" : "icon-\(size).png"
        try bitmap(path,size,size,1) {
            mark.draw(in:NSRect(x:0,y:0,width:size,height:size))
        }
    }
    for size in [16, 32] {
        try Data(contentsOf: output.appendingPathComponent("icon-\(size).png"))
            .write(to: output.appendingPathComponent("icon-dark-\(size).png"))
    }
    let svg = try String(contentsOf:source, encoding:.utf8)
    let art = svg[svg.range(of:"<rect")!.lowerBound..<svg.range(of:"</svg>")!.lowerBound]
    let name = "Lowen"
    let font = NSFont.systemFont(ofSize:100,weight:.bold)
    let width = Int(ceil(name.size(withAttributes:[.font:font]).width))
    for (mode, ink) in [("dark","#f5f7fa"), ("light","#202225")] {
        let wordmark = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 \(width+200) 152" role="img" aria-label="\(name)">
          <g transform="translate(4 4) scale(.5625)">\(art)</g>
          <text x="176" y="111" font-family="-apple-system, Helvetica Neue, Arial, sans-serif" font-weight="700" font-size="100" textLength="\(width)" lengthAdjust="spacingAndGlyphs" fill="\(ink)">\(name)</text>
        </svg>
        """
        try wordmark.write(to:output.appendingPathComponent("lowen-\(mode).svg"),atomically:true,encoding:.utf8)
    }
    try bitmap("social_preview.png",1280,640,1) {
        color(0x121417).setFill()
        NSRect(x:0,y:0,width:1280,height:640).fill()
        mark.draw(in:NSRect(x:88,y:160,width:320,height:320))
        let titleSize = min(136, 72000 / CGFloat(width))
        name.draw(at:CGPoint(x:464,y:322),withAttributes:[.font:NSFont.systemFont(ofSize:titleSize,weight:.bold),.foregroundColor:NSColor.white])
        "Local inference for Apple Silicon".draw(at:CGPoint(x:468,y:253),withAttributes:[.font:NSFont.systemFont(ofSize:44,weight:.medium),.foregroundColor:color(0x94d4ff)])
        "Built for Macs with limited memory".draw(at:CGPoint(x:468,y:198),withAttributes:[.font:NSFont.systemFont(ofSize:36),.foregroundColor:color(0xc2c6cb)])
    }
    exit(0)
}

// Use the full brand mark. The Dock icon's outer margin would shrink it in the menu bar.
for scale in [1,2] {
    try bitmap(scale == 1 ? "LowenMenu.png" : "LowenMenu@2x.png",18,18,scale) {
        mark.draw(in:NSRect(x:0,y:0,width:18,height:18))
    }
}
if CommandLine.arguments.contains("--menu-bar") { exit(0) }

func background(preview: Bool) {
    let rect = NSRect(x:0,y:0,width:660,height:386)
    NSGradient(colors:[color(0x191919), color(0x252525), color(0x202020)])!.draw(in:rect, angle:90)
    for i in 0..<32 {
        let k = CGFloat(i)
        let curve = NSBezierPath()
        curve.move(to: NSPoint(x:-12,y:94 - k*3.4))
        curve.curve(to: NSPoint(x:681,y:38+k*2.7), controlPoint1:NSPoint(x:205,y:-75+k*2),
                    controlPoint2:NSPoint(x:405,y:127-k*5.4))
        color(0xaaaaaa,0.14).setStroke()
        curve.lineWidth = 0.9
        curve.stroke()
    }
    func label(_ text:String, _ x:CGFloat, _ y:CGFloat, _ size:CGFloat, _ weight:NSFont.Weight, _ ink:Int) {
        let attrs: [NSAttributedString.Key:Any] = [.font:NSFont.systemFont(ofSize:size,weight:weight),.foregroundColor:color(ink)]
        text.draw(at:CGPoint(x:x-text.size(withAttributes:attrs).width/2,y:y),withAttributes:attrs)
    }
    label("Lowen",330,300,32,.bold,0xffffff)
    label("Drag Lowen to Applications to install.",330,269,16,.regular,0xcccccc)
    let arrow = NSBezierPath()
    arrow.move(to: CGPoint(x: 255, y: 180))
    arrow.curve(to: CGPoint(x: 345, y: 193),
                controlPoint1: CGPoint(x: 283, y: 149), controlPoint2: CGPoint(x: 335, y: 163))
    arrow.curve(to: CGPoint(x: 315, y: 193),
                controlPoint1: CGPoint(x: 356, y: 226), controlPoint2: CGPoint(x: 304, y: 226))
    arrow.curve(to: CGPoint(x: 405, y: 180),
                controlPoint1: CGPoint(x: 325, y: 163), controlPoint2: CGPoint(x: 377, y: 149))
    arrow.move(to: CGPoint(x: 383, y: 181))
    arrow.line(to: CGPoint(x: 405, y: 180))
    arrow.line(to: CGPoint(x: 402, y: 158))
    arrow.lineCapStyle = .round
    arrow.lineJoinStyle = .round
    arrow.lineWidth = 4.5
    color(0xeeeeee).setStroke()
    arrow.stroke()
    // Finder draws the names itself. #757575 keeps both black and white above 4.5:1.
    for (x,name) in [(158,"Lowen"),(502,"Applications")] {
        let caption = NSRect(x:x-80,y:86,width:160,height:34)
        color(0x757575).setFill()
        NSBezierPath(roundedRect:caption,xRadius:10,yRadius:10).fill()
        if preview {
            let image = x == 158 ? NSImage(contentsOf: output.appendingPathComponent("AppIcon.iconset/icon_128x128@2x.png"))! :
                NSImage(contentsOfFile:"/System/Library/CoreServices/CoreTypes.bundle/Contents/Resources/ApplicationsFolderIcon.icns") ?? NSWorkspace.shared.icon(forFile:"/Applications")
            image.draw(in:NSRect(x:x-56,y:123,width:112,height:112))
            label(name,CGFloat(x),94,14,.medium,0x000000)
        }
    }
}

for size in [16,32,128,256,512] {
    for scale in [1,2] {
        let name = "AppIcon.iconset/icon_\(size)x\(size)" + (scale == 2 ? "@2x" : "") + ".png"
        try bitmap(name,size,size,scale) { icon(size) }
    }
}
for scale in [1,2] {
    try bitmap(scale == 1 ? "install.png" : "install@2x.png",660,386,scale) { background(preview:false) }
}
try bitmap("layout.png",660,386,1) { background(preview:true) }
