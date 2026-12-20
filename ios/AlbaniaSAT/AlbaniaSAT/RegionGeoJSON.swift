import Foundation
import CoreLocation

// What the API returns at GET /regions/geojson
struct RegionCollection: Decodable {
    let features: [RegionFeature]
}

struct RegionFeature: Decodable {
    let geometry: RegionGeometry
    let properties: RegionProperties
}

struct RegionProperties: Decodable {
    let id: Int
    let name: String
    let code: String
}

struct RegionGeometry: Decodable {
    // MultiPolygon: polygons -> rings -> points -> [lon, lat]
    let coordinates: [[[[Double]]]]
}

// One shape we can draw on the map.
// A region can have more than one shape, for example Vlorë with the island Sazan.
struct RegionShape: Identifiable {
    let id: String
    let name: String
    let code: String
    let coordinates: [CLLocationCoordinate2D]
}

extension RegionFeature {
    // Only the outer ring of every polygon. Holes are ignored for now.
    func toShapes() -> [RegionShape] {
        geometry.coordinates.enumerated().compactMap { index, polygon in
            guard let outerRing = polygon.first else { return nil }

            let points = outerRing.compactMap { pair -> CLLocationCoordinate2D? in
                guard pair.count == 2 else { return nil }
                // GeoJSON order is [longitude, latitude]
                return CLLocationCoordinate2D(latitude: pair[1], longitude: pair[0])
            }
            guard points.count >= 3 else { return nil }

            return RegionShape(
                id: "\(properties.id)-\(index)",
                name: properties.name,
                code: properties.code,
                coordinates: points
            )
        }
    }
}
