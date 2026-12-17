// swift-tools-version: 6.4
import PackageDescription

let package = Package(
    name: "Yuwp",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "yuwp-asr", targets: ["yuwp_asr"]),
        .executable(name: "yuwp-tts", targets: ["yuwp_tts"]),
        .executable(name: "yuwp-music", targets: ["yuwp_music"]),
    ],
    dependencies: [
        // 0.33.0 vendors mlx v0.32.4. mlx-swift-lm 3.33.0 requires mlx-swift 0.33.x.
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.33.0"),
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", from: "3.33.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.4.0"),
        .package(url: "https://github.com/sparkle-project/Sparkle", from: "2.10.1"),
        // YuwpKit's CohereKit: the Cohere Transcribe 2 Metal 4 engine shared with Oppi. Pinned to
        // one tag; bump `exact:` and re-run the proof (README → Development).
        .package(url: "https://github.com/duh17/yuwp-kit", exact: "0.6.0"),
    ],
    targets: [
        .executableTarget(
            name: "Yuwp",
            dependencies: [
                .product(name: "Sparkle", package: "Sparkle"),
                .product(name: "DictationCore", package: "yuwp-kit"),
                .product(name: "DictationAudio", package: "yuwp-kit"),
                .product(name: "DictationRemote", package: "yuwp-kit"),
                "ASRIPC",
                "YuwpVocabulary",
                "YuwpModelCatalog",
            ],
            path: "Sources",
            exclude: ["NativeASR", "NativeTTS", "FishRealtime", "NativeMusic", "yuwp-music", "YuwpHTTPServerSupport", "YuwpRealtimeSupport", "ASRServerSupport", "ASRIPC", "asr-test", "tts-test", "yuwp-tts", "asr-bench", "vad-bench", "asr-stream-test", "yuwp-asr", "align-test", "asr-stitch-debug", "NemotronTranscribe", "CohereASR", "YuwpVocabulary", "YuwpModelCatalog"]
        ),
        .target(
            name: "YuwpModelCatalog",
            path: "Sources/YuwpModelCatalog"
        ),
        .target(
            name: "YuwpHTTPServerSupport",
            path: "Sources/YuwpHTTPServerSupport"
        ),
        .target(
            name: "YuwpVocabulary",
            path: "Sources/YuwpVocabulary"
        ),
        .target(
            name: "YuwpRealtimeSupport",
            dependencies: ["NativeASR"],
            path: "Sources/YuwpRealtimeSupport"
        ),
        .target(
            name: "NativeASR",
            dependencies: [
                "YuwpVocabulary",
                "YuwpModelCatalog",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "Transformers", package: "swift-transformers"),
            ],
            path: "Sources/NativeASR",
            resources: [
                .copy("Resources/silero_vad.mlmodelc"),
                .copy("Resources/smart_turn_v3_2.mlmodelc"),
            ]
        ),
        .target(
            name: "NemotronTranscribe",
            dependencies: [
                "NativeASR",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "Transformers", package: "swift-transformers"),
            ],
            path: "Sources/NemotronTranscribe"
        ),
        .target(
            name: "CohereASR",
            dependencies: [
                "NativeASR",
                "YuwpModelCatalog",
                .product(name: "CohereKit", package: "yuwp-kit"),
            ],
            path: "Sources/CohereASR"
        ),
        .target(
            name: "NativeTTS",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Transformers", package: "swift-transformers"),
            ],
            path: "Sources/NativeTTS"
        ),
        .target(
            name: "FishRealtime",
            dependencies: [
                "NativeTTS",
                "NativeASR",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "Transformers", package: "swift-transformers"),
            ],
            path: "Sources/FishRealtime"
        ),
        .target(
            name: "NativeMusic",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "Sources/NativeMusic"
        ),
        .executableTarget(
            name: "yuwp_music",
            dependencies: [
                "NativeMusic",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            path: "Sources/yuwp-music"
        ),
        .executableTarget(
            name: "asr-test",
            dependencies: ["NativeASR"],
            path: "Sources/asr-test"
        ),
        .executableTarget(
            name: "tts-test",
            dependencies: [
                "NativeTTS",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            path: "Sources/tts-test"
        ),
        .executableTarget(
            name: "yuwp_tts",
            dependencies: [
                "NativeTTS",
                "FishRealtime",
                .product(name: "MLX", package: "mlx-swift"),
                "YuwpHTTPServerSupport",
                "YuwpRealtimeSupport",
            ],
            path: "Sources/yuwp-tts"
        ),
        .executableTarget(
            name: "asr-bench",
            dependencies: ["NativeASR"],
            path: "Sources/asr-bench"
        ),
        .executableTarget(
            name: "vad-bench",
            dependencies: ["NativeASR"],
            path: "Sources/vad-bench"
        ),
        .executableTarget(
            name: "asr-stream-test",
            dependencies: ["NativeASR", "ASRServerSupport"],
            path: "Sources/asr-stream-test"
        ),
        .target(
            name: "ASRIPC",
            path: "Sources/ASRIPC"
        ),
        .target(
            name: "ASRServerSupport",
            dependencies: ["NativeASR", "NemotronTranscribe", "CohereASR", "ASRIPC", "YuwpVocabulary", "YuwpModelCatalog", "YuwpRealtimeSupport", .product(name: "DictationCore", package: "yuwp-kit")],
            path: "Sources/ASRServerSupport"
        ),
        .executableTarget(
            name: "yuwp_asr",
            dependencies: ["NativeASR", "ASRServerSupport", "YuwpVocabulary"],
            path: "Sources/yuwp-asr"
        ),
        .executableTarget(
            name: "align-test",
            dependencies: ["NativeASR"],
            path: "Sources/align-test"
        ),
        .executableTarget(
            name: "asr-stitch-debug",
            dependencies: ["NativeASR"],
            path: "Sources/asr-stitch-debug"
        ),
        .testTarget(
            name: "YuwpTests",
            dependencies: ["Yuwp", "NativeASR", "NemotronTranscribe", "CohereASR", "NativeTTS", "FishRealtime", "NativeMusic", "ASRServerSupport", "ASRIPC", "YuwpHTTPServerSupport", "YuwpRealtimeSupport", "yuwp_tts", "YuwpVocabulary", "YuwpModelCatalog", .product(name: "CohereKit", package: "yuwp-kit"), .product(name: "DictationAudio", package: "yuwp-kit"), .product(name: "DictationCore", package: "yuwp-kit"), .product(name: "DictationRemote", package: "yuwp-kit"), .product(name: "DictationTesting", package: "yuwp-kit")],
            path: "Tests",
            exclude: ["fixtures"]
        ),
    ]
)
