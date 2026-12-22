import SwiftUI

struct RegionSheetView: View {
    let name: String
    let patches: [Patch]
    let classes: [Int: LandCoverClass]

    @Environment(\.locale) private var locale

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                header
                confidenceCard
                classList
                footnote
            }
            .padding(20)
        }
        .presentationDetents([.medium, .large])
    }

    // MARK: - Pieces

    private var header: some View {
        VStack(alignment: .leading, spacing: 6) {
            sectionTitle("Selected region")
            Text(name)
                .font(.system(size: 40, weight: .light))
            subtitle
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
    }

    private var confidenceCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            sectionTitle("Model confidence on the sample patches")
            averageConfidenceText
                .font(.system(size: 40, weight: .light))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(20)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 14))
    }

    private var classList: some View {
        VStack(alignment: .leading, spacing: 16) {
            sectionTitle("Sample patches by class")

            ForEach(countsByClass, id: \.name) { item in
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 10) {
                        RoundedRectangle(cornerRadius: 3)
                            .fill(item.color)
                            .frame(width: 12, height: 12)
                        Text(item.name)
                        Spacer()
                        Text(verbatim: String(item.count))
                            .foregroundStyle(.secondary)
                    }

                    GeometryReader { geometry in
                        ZStack(alignment: .leading) {
                            Capsule()
                                .fill(Color(.secondarySystemBackground))
                            Capsule()
                                .fill(item.color)
                                .frame(width: max(geometry.size.width * item.share, 2))
                        }
                    }
                    .frame(height: 6)
                }
            }
        }
    }

    private var footnote: some View {
        Text("The dataset has about the same number of patches for every class, so these numbers do not show the real land cover of the region.")
            .font(.footnote)
            .foregroundStyle(.secondary)
    }

    private func sectionTitle(_ text: LocalizedStringKey) -> some View {
        Text(text)
            .textCase(.uppercase)
            .font(.caption)
            .tracking(1.5)
            .foregroundStyle(.secondary)
    }

    // MARK: - Values

    private var subtitle: Text {
        guard let year = patches.first?.year else {
            return Text("\(patches.count) patches")
        }
        return Text("\(String(year)) · \(patches.count) patches")
    }

    private var averageConfidenceText: Text {
        let values = patches.compactMap(\.confidence)
        guard !values.isEmpty else { return Text("unknown") }
        let average = values.reduce(0, +) / Double(values.count)
        return Text(verbatim: String(format: "%.0f%%", average * 100))
    }

    // Every class with its number of patches, biggest first
    private var countsByClass: [(name: String, color: Color, count: Int, share: Double)] {
        var counts: [Int: Int] = [:]
        for patch in patches {
            guard let classId = patch.classId else { continue }
            counts[classId, default: 0] += 1
        }

        let total = max(patches.count, 1)

        return counts
            .compactMap { classId, count -> (name: String, color: Color, count: Int, share: Double)? in
                guard let landCoverClass = classes[classId] else { return nil }
                return (
                    landCoverClass.name(for: locale),
                    landCoverClass.color,
                    count,
                    Double(count) / Double(total)
                )
            }
            .sorted { $0.count > $1.count }
    }
}
