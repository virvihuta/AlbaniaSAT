import Foundation
import Combine

@MainActor
final class PatchService: ObservableObject {
    @Published var classes: [Int: LandCoverClass] = [:]
    @Published var patches: [Patch] = []
    @Published var isLoading = false
    @Published var errorText: String?

    private let base = "https://albaniasat-api.onrender.com"
    private var year: Int?

    private let decoder: JSONDecoder = {
        let decoder = JSONDecoder()
        // Turns predicted_class_id into predictedClassId
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }()

    // Loads the seven classes and the newest year. Runs once at start.
    func loadSetup() async {
        guard classes.isEmpty else { return }

        do {
            let classList: [LandCoverClass] = try await get("/classes")
            classes = Dictionary(uniqueKeysWithValues: classList.map { ($0.id, $0) })

            let years: [Int] = try await get("/patches/years")
            year = years.max()
        } catch {
            errorText = error.localizedDescription
        }
    }

    // Loads the patches of one region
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
