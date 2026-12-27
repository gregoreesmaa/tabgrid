# TabGrid Native iOS / iPadOS Worker (`mlx-swift` + CoreML)

A self-contained Swift 5.9+ / SwiftUI companion worker scaffold for iPadOS 17+ and iOS 17+ devices (keeping core TabGrid 100% pure TypeScript/Node/SolidJS).

## Why Native Swift on iPad Pro (M1 / M4)?

- **Bypasses Safari's ~1 GB `GPUProcess` cap:** With the `com.apple.developer.kernel.increased-memory-limit` entitlement, an 8-16 GB iPad Pro exposes ~5-12 GB of unified RAM directly to MLX Metal and CoreML ANE workloads.
- **Direct Metal + ANE access:** Runs `ml-explore/mlx-swift` (`MLX`, `MLXRandom`) and `CoreML` (`MLModelConfiguration.computeUnits = .all`) instead of WebGPU/WASM fallbacks.
- **True always-awake mode:** Uses `UIApplication.shared.isIdleTimerDisabled = true` while active, avoiding browser Screen Wake Lock drops or background tab throttling.

## Files

- `Package.swift` - SwiftPM manifest targeting iOS 17+ / macOS 14+ with `ml-explore/mlx-swift`.
- `Sources/TabGridIOSWorker/TabGridClient.swift` - Native `URLSession` client for `/api/workers/register`, `/api/workers/:id/heartbeat`, `/api/workers/:id/claim`, `/api/tasks/:id/complete`, `/api/tasks/:id/fail`, `/api/workers/:id/offline`, and `/api/events` (SSE), with `Authorization: Bearer` and `CF-Access-Client-Id` / `CF-Access-Client-Secret` headers.
- `Sources/TabGridIOSWorker/MlxExecutor.swift` - `TabGridTaskExecutor` protocol, `MlxMatmulBenchmark` (FP16/FP32 Metal TFLOPS probe), and `CoreMlOnnxStub` (ANE + Metal headroom demo).
- `Sources/TabGridIOSWorker/ContentView.swift` - OLED `#000000` SwiftUI status screen, server URL input (`https://tabgrid.eesmaa.eu`), Start/Stop toggle, and live telemetry counters.

## Xcode Setup (macOS)

1. Open **Xcode** on macOS and create a new **iOS App** target (Deployment Target: **iOS 17.0+**).
2. Add this folder as a local Swift Package: **File > Add Package Dependencies... > Add Local...** and select `examples/ios-swift-worker`.
3. Link the `TabGridIOSWorker` library to your App target and render `TabGridIOSWorker.ContentView()` as your root view:
   ```swift
   import SwiftUI
   import TabGridIOSWorker

   @main
   struct TabGridWorkerApp: App {
       var body: some Scene {
           WindowGroup { ContentView() }
       }
   }
   ```
4. Select your App target > **Signing & Capabilities** > **+ Capability** > **Increased Memory Limit** (adds `com.apple.developer.kernel.increased-memory-limit` to your `.entitlements` file).
5. Connect your iPad/iPhone via USB or Wi-Fi debugging and press **Run** (`Cmd+R`).

## Apple Signing Notes

- **Free Apple ID (Personal Team):** Allows free sideloading from Xcode for testing, but provisioning profiles expire every **7 days** (requiring a quick re-run from Xcode) and restrict certain paid entitlements such as **Increased Memory Limit** on some Xcode/iOS combinations.
- **Paid Apple Developer Account ($99/yr):** Grants **1-year** signing certificates, full `com.apple.developer.kernel.increased-memory-limit` entitlement support on iPadOS, and Ad-Hoc / TestFlight distribution without weekly re-signing.

## Protocol & Capability Notes

- `TabGridClient` advertises `nativeGpuBackends: ["mlx", "metal", "coreml-ane"]`, `npu: true`, `npuBackend: "coreml-ane"`, unified RAM from `ProcessInfo.processInfo.physicalMemory`, and live `UIDevice.current.batteryLevel` (guarded to `[0.0, 1.0]`).
- If connected to an older coordinator whose `validateCapabilities` schema rejects `"coreml-ane"` inside `nativeGpuBackends`, `TabGridClient.registerWorker` automatically falls back to `["mlx", "metal"]` while retaining `npuBackend: "coreml-ane"` and the `"coreml-ane"` tag.
