import Foundation

// What the API returns at GET /patches/{id}
struct PatchDetail: Decodable {
    let id: Int
    let year: Int
    let referenceClassId: Int?
    let predictedClassId: Int?
    let confidence: Double?
    // Keys are class codes, for example "broadleaf_forest"
    let probabilities: [String: Double]?
    let modelVersion: String?
    let imageUrl: String?

    // Written out by hand, because convertFromSnakeCase would also rename
    // the keys inside probabilities and then they no longer match the classes
    enum CodingKeys: String, CodingKey {
        case id
        case year
        case referenceClassId = "reference_class_id"
        case predictedClassId = "predicted_class_id"
        case confidence
        case probabilities
        case modelVersion = "model_version"
        case imageUrl = "image_url"
    }
}
