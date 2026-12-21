import SwiftUI
import MapKit

// Which sheet is open. Only one sheet can be open at a time.
enum MapSheet: Identifiable {
    case region
    case patch(Patch)

    var id: String {
        switch self {
        case .region: return "region"
        case .patch(let patch): return "patch-\(patch.id)"
        }
    }
}

struct RegionMapView: View {
    @StateObject private var service = RegionService()
    @StateObject private var patchService = PatchService()
    @State private var selectedRegionId: Int?
    @State private var selectedClassId: Int?
    @State private var sheet: MapSheet?

    private let wholeCountry = MKCoordinateRegion(
        center: CLLocationCoordinate2D(latitude: 41.15, longitude: 20.2),
        span: MKCoordinateSpan(latitudeDelta: 3.4, longitudeDelta: 2.4)
    )
    @State private var camera: MapCameraPosition = .automatic

    private let borderColor = Color(red: 0.90, green: 0.02, blue: 0.08)

    // How close the tap has to be to a patch, in metres
    private let patchTapDistance: CLLocationDistance = 500

    private var selectedName: String? {
        service.shapes.first { $0.regionId == selectedRegionId }?.name
    }

    // Only the patches of the chosen class. Without a class: all of them.
    private var visiblePatches: [Patch] {
        guard let selectedClassId else { return patchService.patches }
        return patchService.patches.filter { $0.classId == selectedClassId }
    }

    // How many patches every class has, for the numbers on the chips
    private var countPerClass: [Int: Int] {
        var counts: [Int: Int] = [:]
        for patch in patchService.patches {
            guard let classId = patch.classId else { continue }
            counts[classId, default: 0] += 1
        }
        return counts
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

                ForEach(visiblePatches) { patch in
                    MapCircle(center: patch.coordinate, radius: 320)
                        .foregroundStyle(color(for: patch).opacity(0.75))
                }
            }
            .onTapGesture { screenPoint in
                guard let tapped = proxy.convert(screenPoint, from: .local) else { return }
                handleTap(at: tapped)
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
                VStack(spacing: 10) {
                    MapFilterBar(
                        years: patchService.years,
                        classes: patchService.sortedClasses,
                        countPerClass: countPerClass,
                        selectedYear: $patchService.year,
                        selectedClassId: $selectedClassId,
                        onYearTap: { year in
                            Task {
                                await patchService.selectYear(year, regionId: selectedRegionId)
                            }
                        }
                    )

                    regionCard(name: name)
                }
            }
        }
        .sheet(item: $sheet) { which in
            switch which {
            case .region:
                if let selectedName {
                    RegionSheetView(
                        name: selectedName,
                        patches: patchService.patches,
                        classes: patchService.classes
                    )
                }
            case .patch(let patch):
                PatchDetailView(
                    patch: patch,
                    classes: patchService.classes,
                    classesByCode: patchService.classesByCode,
                    service: patchService
                )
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

    // A visible patch close to the tap wins. Otherwise the tap selects a region.
    private func handleTap(at point: CLLocationCoordinate2D) {
        if let patch = nearestPatch(to: point) {
            sheet = .patch(patch)
            return
        }
        select(at: point)
    }

    private func nearestPatch(to point: CLLocationCoordinate2D) -> Patch? {
        let tap = CLLocation(latitude: point.latitude, longitude: point.longitude)

        let closest = visiblePatches.min { first, second in
            distance(from: tap, to: first) < distance(from: tap, to: second)
        }

        guard let closest, distance(from: tap, to: closest) <= patchTapDistance else {
            return nil
        }
        return closest
    }

    private func distance(from location: CLLocation, to patch: Patch) -> CLLocationDistance {
        CLLocation(
            latitude: patch.coordinate.latitude,
            longitude: patch.coordinate.longitude
        ).distance(from: location)
    }

    private func select(at point: CLLocationCoordinate2D) {
        let hit = service.shapes.first { $0.contains(point) }

        withAnimation {
            selectedClassId = nil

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
            Button {
                sheet = .region
            } label: {
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(name)
                            .font(.headline)
                        Text("\(visiblePatches.count) patches")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Image(systemName: "chevron.up")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .buttonStyle(.plain)

            Spacer()

            Button {
                withAnimation {
                    selectedRegionId = nil
                    selectedClassId = nil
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
