import SwiftUI
import MapKit

struct RegionMapView: View {
    @StateObject private var service = RegionService()
    @StateObject private var patchService = PatchService()
    @State private var selectedRegionId: Int?

    private let wholeCountry = MKCoordinateRegion(
        center: CLLocationCoordinate2D(latitude: 41.15, longitude: 20.2),
        span: MKCoordinateSpan(latitudeDelta: 3.4, longitudeDelta: 2.4)
    )
    @State private var camera: MapCameraPosition = .automatic

    private let borderColor = Color(red: 0.90, green: 0.02, blue: 0.08)

    private var selectedName: String? {
        service.shapes.first { $0.regionId == selectedRegionId }?.name
    }

    var body: some View {
        MapReader { proxy in
            Map(position: $camera) {
                ForEach(service.shapes) { shape in
                    let isSelected = shape.regionId == selectedRegionId

                    MapPolygon(coordinates: shape.coordinates)
                        .foregroundStyle(borderColor.opacity(isSelected ? 0.10 : 0.12))
                        .stroke(borderColor, lineWidth: isSelected ? 3 : 1.5)
                }

                ForEach(patchService.patches) { patch in
                    MapCircle(center: patch.coordinate, radius: 320)
                        .foregroundStyle(color(for: patch).opacity(0.75))
                }
            }
            .onTapGesture { screenPoint in
                guard let tapped = proxy.convert(screenPoint, from: .local) else { return }
                select(at: tapped)
            }
        }
        .overlay(alignment: .top) {
            if service.isLoading || patchService.isLoading {
                banner(ProgressView("Loading"))
            } else if let errorText = service.errorText ?? patchService.errorText {
                banner(Text(errorText).font(.footnote))
            }
        }
        .overlay(alignment: .bottom) {
            if let name = selectedName {
                regionCard(name: name)
            }
        }
        .task {
            camera = .region(wholeCountry)
            await patchService.loadSetup()
            await service.load()
        }
    }

    private func color(for patch: Patch) -> Color {
        guard let classId = patch.classId else { return .gray }
        return patchService.classes[classId]?.color ?? .gray
    }

    private func select(at point: CLLocationCoordinate2D) {
        let hit = service.shapes.first { $0.contains(point) }

        withAnimation {
            if let hit {
                selectedRegionId = hit.regionId
                camera = .region(hit.boundingRegion)
            } else {
                selectedRegionId = nil
                camera = .region(wholeCountry)
                patchService.clear()
            }
        }

        if let hit {
            Task { await patchService.loadPatches(regionId: hit.regionId) }
        }
    }

    private func banner(_ content: some View) -> some View {
        content
            .padding(10)
            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 10))
            .padding(.top, 12)
    }

    private func regionCard(name: String) -> some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(name)
                    .font(.headline)
                Text("\(patchService.patches.count) patches")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Button {
                withAnimation {
                    selectedRegionId = nil
                    camera = .region(wholeCountry)
                    patchService.clear()
                }
            } label: {
                Image(systemName: "xmark.circle.fill")
                    .font(.title2)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(16)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14))
        .padding(.horizontal, 16)
        .padding(.bottom, 20)
    }
}

#Preview {
    RegionMapView()
}
