import SwiftUI

// What the API returns at GET /classes
struct LandCoverClass: Decodable, Identifiable {
    let id: Int
    let code: String
    let nameEn: String
    let nameDe: String
    let nameSq: String
    let colorHex: String

    var color: Color {
        Color(hex: colorHex) ?? .gray
    }
}

extension Color {
    // Builds a colour from a string like "#4C9A3C"
    init?(hex: String) {
        var cleaned = hex.trimmingCharacters(in: .whitespaces)
        if cleaned.hasPrefix("#") {
            cleaned.removeFirst()
        }
        guard cleaned.count == 6, let value = UInt32(cleaned, radix: 16) else {
            return nil
        }
        self.init(
            red: Double((value >> 16) & 0xFF) / 255,
            green: Double((value >> 8) & 0xFF) / 255,
            blue: Double(value & 0xFF) / 255
        )
    }
}
