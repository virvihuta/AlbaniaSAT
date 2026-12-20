import Foundation
import Combine

@MainActor
final class RegionService: ObservableObject {
    @Published var shapes: [RegionShape] = []
    @Published var isLoading = false
    @Published var errorText: String?

    private let url = URL(string: "https://albaniasat-api.onrender.com/regions/geojson")!

    func load() async {
        guard shapes.isEmpty else { return }

        isLoading = true
        errorText = nil

        do {
            var request = URLRequest(url: url)
            // The free server sleeps, so the first call can take almost a minute
            request.timeoutInterval = 90

            let (data, _) = try await URLSession.shared.data(for: request)
            let collection = try JSONDecoder().decode(RegionCollection.self, from: data)
            shapes = collection.features.flatMap { $0.toShapes() }
        } catch {
            errorText = error.localizedDescription
        }

        isLoading = false
    }
}
