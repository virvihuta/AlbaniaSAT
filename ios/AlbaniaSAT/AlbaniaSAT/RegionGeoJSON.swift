import Foundation
import MapKit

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
    let regionId: Int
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
                regionId: properties.id,
                name: properties.name,
                code: properties.code,
                coordinates: points
            )
        }
    }
}

extension RegionShape {
    // Ray casting: counts how often a line to the right crosses the border.
    // An odd number means the point is inside.
    func contains(_ point: CLLocationCoordinate2D) -> Bool {
        var inside = false
        var previous = coordinates.count - 1

        for current in coordinates.indices {
            let a = coordinates[current]
            let b = coordinates[previous]

            if (a.latitude > point.latitude) != (b.latitude > point.latitude) {
                let slope = (b.longitude - a.longitude) / (b.latitude - a.latitude)
                let crossing = a.longitude + slope * (point.latitude - a.latitude)
                if point.longitude < crossing {
                    inside.toggle()
                }
            }
            previous = current
        }
        return inside
    }

    // The smallest map section that shows the whole shape, with a little air around it.
    var boundingRegion: MKCoordinateRegion {
        let latitudes = coordinates.map(\.latitude)
        let longitudes = coordinates.map(\.longitude)

        guard let minLat = latitudes.min(), let maxLat = latitudes.max(),
              let minLon = longitudes.min(), let maxLon = longitudes.max() else {
            return MKCoordinateRegion()
        }

        return MKCoordinateRegion(
            center: CLLocationCoordinate2D(
                latitude: (minLat + maxLat) / 2,
                longitude: (minLon + maxLon) / 2
            ),
            span: MKCoordinateSpan(
                latitudeDelta: max((maxLat - minLat) * 1.4, 0.1),
                longitudeDelta: max((maxLon - minLon) * 1.4, 0.1)
            )
        )
    }
}
