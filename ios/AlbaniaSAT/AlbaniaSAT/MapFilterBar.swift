import SwiftUI

struct MapFilterBar: View {
    let years: [Int]
    let classes: [LandCoverClass]
    let countPerClass: [Int: Int]

    @Binding var selectedYear: Int?
    @Binding var selectedClassId: Int?

    let onYearTap: (Int) -> Void

    @Environment(\.locale) private var locale

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if years.count > 1 {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(years, id: \.self) { year in
                            chip(
                                title: Text(verbatim: String(year)),
                                color: .primary,
                                isOn: year == selectedYear
                            ) {
                                onYearTap(year)
                            }
                        }
                    }
                    .padding(.horizontal, 16)
                }
            }

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    chip(title: Text("All"), color: .primary, isOn: selectedClassId == nil) {
                        selectedClassId = nil
                    }

                    ForEach(classes) { landCoverClass in
                        let name = landCoverClass.name(for: locale)
                        let count = countPerClass[landCoverClass.id] ?? 0

                        chip(
                            title: Text(verbatim: "\(name) \(count)"),
                            color: landCoverClass.color,
                            isOn: selectedClassId == landCoverClass.id
                        ) {
                            // Tapping the same class again shows all patches
                            if selectedClassId == landCoverClass.id {
                                selectedClassId = nil
                            } else {
                                selectedClassId = landCoverClass.id
                            }
                        }
                    }
                }
                .padding(.horizontal, 16)
            }
        }
    }

    private func chip(
        title: Text,
        color: Color,
        isOn: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Circle()
                    .fill(color)
                    .frame(width: 8, height: 8)
                title
                    .font(.caption)
                    .fontWeight(isOn ? .semibold : .regular)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(
                Capsule().fill(isOn ? color.opacity(0.25) : Color(.systemBackground).opacity(0.9))
            )
            .overlay(
                Capsule().stroke(isOn ? color : Color.clear, lineWidth: 1.5)
            )
        }
        .buttonStyle(.plain)
    }
}
