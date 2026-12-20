import SwiftUI
import MapKit

struct RegionMapView: View {
    @StateObject private var service = RegionService()

    // Albania, so the whole country is visible at the start
    @State private var camera: MapCameraPosition = .region(
        MKCoordinateRegion(
            center: CLLocationCoordinate2D(latitude: 41.15, longitude: 20.2),
            span: MKCoordinateSpan(latitudeDelta: 3.4, longitudeDelta: 2.4)
        )
    )

    private let borderColor = Color(red: 0.90, green: 0.02, blue: 0.08)

    var body: some View {
        Map(position: $camera) {
            ForEach(service.shapes) { shape in
                MapPolygon(coordinates: shape.coordinates)
                    .foregroundStyle(borderColor.opacity(0.15))
                    .stroke(borderColor, lineWidth: 1.5)
            }
        }
        .overlay(alignment: .top) {
            if service.isLoading {
                ProgressView("Loading regions")
                    .padding(10)
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 10))
                    .padding(.top, 12)
            } else if let errorText = service.errorText {
                Text(errorText)
                    .font(.footnote)
                    .padding(10)
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 10))
                    .padding(.top, 12)
            }
        }
        .task {
            await service.load()
        }
    }
}

#Preview {
    RegionMapView()
}
