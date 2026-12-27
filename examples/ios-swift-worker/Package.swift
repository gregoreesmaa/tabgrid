// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "TabGridIOSWorker",
    platforms: [
        .iOS(.v17),
        .macOS(.v14)
    ],
    products: [
        .library(
            name: "TabGridIOSWorker",
            targets: ["TabGridIOSWorker"]
        )
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift.git", from: "0.18.0")
    ],
    targets: [
        .target(
            name: "TabGridIOSWorker",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift")
            ]
        )
    ]
)
