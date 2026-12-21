import Foundation
import CoreLocation

// What the API returns at GET /patches/geojson
struct PatchCollection: Decodable {
    let features: [PatchFeature]
}

struct PatchFeature: Decodable {
    let geometry: PointGeometry
    let properties: PatchProperties
}

struct PointGeometry: Decodable {
    // [longitude, latitude]
    let coordinates: [Double]
}

struct PatchProperties: Decodable {
    let id: Int
    let year: Int
    // Can be empty when a patch has no prediction yet
    let predictedClassId: Int?
    let confidence: Double?
    let referenceClassId: Int?
    let imageUrl: String?
}

// One patch we can draw on the map
struct Patch: Identifiable {
    let id: Int
    let coordinate: CLLocationCoordinate2D
    let year: Int
    let classId: Int?
    let confidence: Double?
    let referenceClassId: Int?
    let imageUrl: String?
}

extension PatchFeature {
    func toPatch() -> Patch? {
        guard geometry.coordinates.count == 2 else { return nil }
        return Patch(
            id: properties.id,
            coordinate: CLLocationCoordinate2D(
                latitude: geometry.coordinates[1],
                longitude: geometry.coordinates[0]
            ),
            year: properties.year,
            classId: properties.predictedClassId,
            confidence: properties.confidence,
            referenceClassId: properties.referenceClassId,
            imageUrl: properties.imageUrl
        )
    }
}
