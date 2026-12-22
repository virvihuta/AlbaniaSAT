import SwiftUI

struct PatchDetailView: View {
    let patch: Patch
    let classes: [Int: LandCoverClass]
    let classesByCode: [String: LandCoverClass]
    let service: PatchService

    @Environment(\.locale) private var locale
    @State private var detail: PatchDetail?
    @State private var failed = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                // String(...) keeps the numbers plain, otherwise 2021 shows as 2,021
                sectionTitle("Patch \(String(patch.id)) · \(String(patch.year))")
                satelliteImage
                Text(verbatim: "Sentinel-2 · 64 × 64 px · 640 × 640 m")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                rows
                matchLine

                if let probabilities = sortedProbabilities {
                    sectionTitle("Probability per class")
                    VStack(spacing: 12) {
                        ForEach(probabilities, id: \.name) { item in
                            probabilityRow(item)
                        }
                    }
                }
            }
            .padding(20)
        }
        .presentationDetents([.large])
        .task {
            do {
                detail = try await service.loadDetail(id: patch.id)
            } catch {
                failed = true
            }
        }
    }

    // MARK: - Pieces

    // LocalizedStringKey instead of String, so the title gets translated.
    // textCase makes it upper case after the translation, not before.
    private func sectionTitle(_ text: LocalizedStringKey) -> some View {
        Text(text)
            .textCase(.uppercase)
            .font(.caption)
            .tracking(1.5)
            .foregroundStyle(.secondary)
    }

    private var satelliteImage: some View {
        Group {
            if let imageUrl = patch.imageUrl, let url = URL(string: imageUrl) {
                AsyncImage(url: url) { phase in
                    switch phase {
                    case .success(let image):
                        image.resizable().interpolation(.none).scaledToFit()
                    case .failure:
                        placeholder(Text("Image could not be loaded"))
                    default:
                        placeholder(ProgressView())
                    }
                }
            } else {
                placeholder(Text("No image"))
            }
        }
        .frame(maxWidth: .infinity)
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private func placeholder(_ content: some View) -> some View {
        ZStack {
            Color(.secondarySystemBackground)
            content.font(.footnote).foregroundStyle(.secondary)
        }
        .aspectRatio(1, contentMode: .fit)
    }

    private var rows: some View {
        VStack(spacing: 0) {
            Divider()
            row("Model prediction", value: className(predicted), color: predicted?.color)
            Divider()
            row("Model confidence", value: percentText(patch.confidence))
            Divider()
            row("Model version", value: Text(verbatim: detail?.modelVersion ?? "..."))
            Divider()
            row("Reference label", value: className(reference), color: reference?.color)
            Divider()
        }
    }

    private func row(_ title: LocalizedStringKey, value: Text, color: Color? = nil) -> some View {
        HStack(spacing: 8) {
            Text(title)
                .foregroundStyle(.secondary)
            Spacer()
            if let color {
                Circle().fill(color).frame(width: 10, height: 10)
            }
            value
                .fontWeight(.semibold)
                .multilineTextAlignment(.trailing)
        }
        .font(.subheadline)
        .padding(.vertical, 12)
    }

    @ViewBuilder
    private var matchLine: some View {
        if let isCorrect {
            Group {
                if isCorrect {
                    Text("The prediction matches the reference label.")
                } else {
                    Text("The prediction does not match the reference label.")
                }
            }
            .font(.subheadline)
            .foregroundStyle(isCorrect ? .green : .red)
        } else if failed {
            Text("The details could not be loaded.")
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
    }

    private func probabilityRow(_ item: (name: String, color: Color, value: Double)) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Circle().fill(item.color).frame(width: 10, height: 10)
                Text(item.name)
                Spacer()
                percentText(item.value)
                    .foregroundStyle(.secondary)
            }
            .font(.subheadline)

            GeometryReader { geometry in
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(Color(.secondarySystemBackground))
                    Capsule()
                        .fill(item.color)
                        .frame(width: max(geometry.size.width * item.value, 2))
                }
            }
            .frame(height: 6)
        }
    }

    // MARK: - Values

    private var predicted: LandCoverClass? {
        patch.classId.flatMap { classes[$0] }
    }

    private var reference: LandCoverClass? {
        patch.referenceClassId.flatMap { classes[$0] }
    }

    private var isCorrect: Bool? {
        guard let a = patch.classId, let b = patch.referenceClassId else { return nil }
        return a == b
    }

    // Biggest probability first, like on the website
    private var sortedProbabilities: [(name: String, color: Color, value: Double)]? {
        guard let probabilities = detail?.probabilities else { return nil }

        return probabilities
            .compactMap { code, value -> (name: String, color: Color, value: Double)? in
                guard let landCoverClass = classesByCode[code] else { return nil }
                return (landCoverClass.name(for: locale), landCoverClass.color, value)
            }
            .sorted { $0.value > $1.value }
    }

    // The class name comes from the API, so it is not translated again
    private func className(_ landCoverClass: LandCoverClass?) -> Text {
        guard let landCoverClass else { return Text("unknown") }
        return Text(verbatim: landCoverClass.name(for: locale))
    }

    private func percentText(_ value: Double?) -> Text {
        guard let value else { return Text("unknown") }
        let percent = value * 100
        if percent < 1 { return Text(verbatim: "<1%") }
        return Text(verbatim: String(format: "%.0f%%", percent))
    }
}
