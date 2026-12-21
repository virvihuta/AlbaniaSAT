import SwiftUI

struct RegionSheetView: View {
    let name: String
    let patches: [Patch]
    let classes: [Int: LandCoverClass]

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
            Text(subtitle)
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
    }

    private var confidenceCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            sectionTitle("Model confidence on the sample patches")
            Text(averageConfidenceText)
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
                        Text("\(item.count)")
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

    private func sectionTitle(_ text: String) -> some View {
        Text(text.uppercased())
            .font(.caption)
            .tracking(1.5)
            .foregroundStyle(.secondary)
    }

    // MARK: - Values

    private var subtitle: String {
        let year = patches.first?.year
        let yearText = year.map { "\($0) · " } ?? ""
        return yearText + "\(patches.count) patches"
    }

    private var averageConfidenceText: String {
        let values = patches.compactMap(\.confidence)
        guard !values.isEmpty else { return "unknown" }
        let average = values.reduce(0, +) / Double(values.count)
        return String(format: "%.0f%%", average * 100)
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
                    landCoverClass.nameEn,
                    landCoverClass.color,
                    count,
                    Double(count) / Double(total)
                )
            }
            .sorted { $0.count > $1.count }
    }
}
