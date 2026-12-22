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
    
    // The API sends the name in all three languages. This picks the one
    // that matches the language the app is shown in.
    func name(for locale: Locale) -> String {
        switch locale.language.languageCode?.identifier {
        case "de": return nameDe
        case "sq": return nameSq
        default: return nameEn
        }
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
