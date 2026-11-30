import SwiftUI

// One article with the full text, opened from the Stories tab
struct ArticleScreen: View {
    // The article from the list: title, author and so on are shown right away
    let article: Article

    // The full article with the text, loaded from GET /articles/{slug}
    @State private var fullArticle: Article?
    @State private var failed = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {

                ArticleCover()
                    .frame(height: 220)

                VStack(alignment: .leading, spacing: 18) {
                    if let categoryName = article.categoryName {
                        Text(categoryName)
                            .font(.montserrat(12))
                            .tracking(2)
                            .textCase(.uppercase)
                            .foregroundStyle(.secondary)
                    }

                    Text(article.title)
                        .font(.montserratLight(34))

                    if let summary = article.summary {
                        Text(summary)
                            .font(.montserrat(18))
                            .foregroundStyle(.secondary)
                    }

                    AuthorRow(article: article)

                    Divider()

                    // The text: loading circle, error or the paragraphs
                    if let fullArticle {
                        ForEach(fullArticle.paragraphs, id: \.self) { paragraph in
                            Text(paragraph)
                                .font(.montserrat(17))
                                .lineSpacing(6)
                        }
                    } else if failed {
                        VStack(alignment: .leading, spacing: 12) {
                            Text("The story didn't load")
                                .font(.montserratBold(18))
                            Text("Check your connection and try again.")
                                .font(.montserrat(15))
                                .foregroundStyle(.secondary)
                            Button {
                                Task { await load() }
                            } label: {
                                Text("Try again")
                                    .font(.montserratBold(16))
                                    .padding(.horizontal, 24)
                                    .padding(.vertical, 12)
                                    .background(Color.brandRed)
                                    .foregroundStyle(.white)
                                    .clipShape(Capsule())
                            }
                        }
                    } else {
                        ProgressView()
                            .tint(Color.brandRed)
                            .frame(maxWidth: .infinity)
                            .padding(.top, 20)
                    }
                }
                .padding(20)
            }
        }
        .navigationBarTitleDisplayMode(.inline)
        // Load the full text when the page opens
        .task {
            await load()
        }
    }

    // Gets the article with the text from the API
    func load() async {
        failed = false
        do {
            fullArticle = try await APIClient.get("/articles/\(article.slug)", as: Article.self)
        } catch {
            failed = true
        }
    }
}

// Red circle with initials, then the author's name and the date
struct AuthorRow: View {
    let article: Article

    var body: some View {
        HStack(spacing: 12) {
            Text(article.initials)
                .font(.montserratBold(13))
                .foregroundStyle(Color.brandRed)
                .frame(width: 40, height: 40)
                .background(Color.brandRed.opacity(0.1))
                .clipShape(Circle())
            VStack(alignment: .leading, spacing: 2) {
                Text(article.authorName)
                    .font(.montserratBold(14))
                if let date = article.date {
                    Text(date, format: .dateTime.day().month(.abbreviated).year())
                        .font(.montserrat(13))
                        .foregroundStyle(.secondary)
                }
            }
        }
    }
}
