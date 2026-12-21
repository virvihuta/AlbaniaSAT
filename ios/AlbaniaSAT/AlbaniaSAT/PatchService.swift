import Foundation
import Combine

@MainActor
final class PatchService: ObservableObject {
    @Published var classes: [Int: LandCoverClass] = [:]
    @Published var patches: [Patch] = []
    @Published var years: [Int] = []
    @Published var year: Int?
    @Published var isLoading = false
    @Published var errorText: String?

    // The same classes, but found by their code, for the probabilities
    var classesByCode: [String: LandCoverClass] {
        Dictionary(uniqueKeysWithValues: classes.values.map { ($0.code, $0) })
    }

    // The classes sorted by id, for the legend
    var sortedClasses: [LandCoverClass] {
        classes.values.sorted { $0.id < $1.id }
    }

    private let base = "https://albaniasat-api.onrender.com"

    private let decoder: JSONDecoder = {
        let decoder = JSONDecoder()
        // Turns predicted_class_id into predictedClassId
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }()

    // No snake case strategy here, PatchDetail writes its keys out by hand
    private let plainDecoder = JSONDecoder()

    // Loads the seven classes and the list of years. Runs once at start.
    func loadSetup() async {
        guard classes.isEmpty else { return }

        do {
            let classList: [LandCoverClass] = try await get("/classes")
            classes = Dictionary(uniqueKeysWithValues: classList.map { ($0.id, $0) })

            years = try await get("/patches/years")
            years.sort()
            year = years.max()
        } catch {
            errorText = error.localizedDescription
        }
    }

    // Loads the patches of one region for the chosen year
    func loadPatches(regionId: Int) async {
        guard let year else { return }

        isLoading = true
        errorText = nil
        patches = []

        do {
            let collection: PatchCollection = try await get(
                "/patches/geojson?year=\(year)&region_id=\(regionId)"
            )
            patches = collection.features.compactMap { $0.toPatch() }
        } catch {
            errorText = error.localizedDescription
        }

        isLoading = false
    }

    // Changes the year and loads the patches of that year again
    func selectYear(_ newYear: Int, regionId: Int?) async {
        guard newYear != year else { return }
        year = newYear

        if let regionId {
            await loadPatches(regionId: regionId)
        } else {
            patches = []
        }
    }

    // Loads one patch with all seven probabilities
    func loadDetail(id: Int) async throws -> PatchDetail {
        var request = URLRequest(url: URL(string: base + "/patches/\(id)")!)
        request.timeoutInterval = 90
        let (data, _) = try await URLSession.shared.data(for: request)
        return try plainDecoder.decode(PatchDetail.self, from: data)
    }

    func clear() {
        patches = []
    }

    private func get<T: Decodable>(_ path: String) async throws -> T {
        var request = URLRequest(url: URL(string: base + path)!)
        request.timeoutInterval = 90
        let (data, _) = try await URLSession.shared.data(for: request)
        return try decoder.decode(T.self, from: data)
    }
}
