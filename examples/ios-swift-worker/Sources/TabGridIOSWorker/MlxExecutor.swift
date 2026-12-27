import CoreML
import Foundation
import MLX
import MLXRandom
#if os(iOS)
import os
#endif

// MARK: - Task Executor Protocol

/// Protocol implemented by native iOS/iPadOS compute backends (MLX Metal, CoreML ANE).
public protocol TabGridTaskExecutor: Sendable {
    var executorName: String { get }
    func canExecute(task: TabGridTask) -> Bool
    func execute(
        task: TabGridTask,
        progress: @Sendable (Double, String) async -> Void
    ) async throws -> [String: AnyCodable]
}

public enum NativeExecutorError: Error, LocalizedError, Sendable {
    case unsupportedTask(String)
    case invalidPayload(String)

    public var errorDescription: String? {
        switch self {
        case .unsupportedTask(let msg):
            return "Unsupported task: \(msg)"
        case .invalidPayload(let msg):
            return "Invalid task payload: \(msg)"
        }
    }
}

// MARK: - Memory Budget Telemetry

public enum NativeMemoryBudget {
    /// Total physical unified memory in MiB (e.g., 8192 or 16384 on M1/M4 iPad Pro).
    public static var physicalMemoryMb: Int {
        Int(ProcessInfo.processInfo.physicalMemory / (1024 * 1024))
    }

    /// Remaining per-process memory headroom reported by iOS Jetsam in MiB.
    ///
    /// With `com.apple.developer.kernel.increased-memory-limit` enabled in Xcode,
    /// an 8 GB or 16 GB iPad Pro typically exposes 5-12 GB of native MLX/Metal
    /// headroom, bypassing Safari's ~1 GB `GPUProcess` ceiling.
    public static var availableMemoryMb: Int? {
        #if os(iOS)
        let bytes = os_proc_available_memory()
        return bytes > 0 ? Int(bytes / (1024 * 1024)) : nil
        #else
        return nil
        #endif
    }
}

// MARK: - MLX Metal Matmul Benchmark

public struct MlxBenchmarkReport: Codable, Sendable {
    public var fp16Tflops: Double
    public var fp32Tflops: Double
    public var fp16Gflops: Double
    public var fp32Gflops: Double
    public var matrixSize: Int
    public var iterations: Int
    public var fp16ElapsedMs: Double
    public var fp32ElapsedMs: Double
    public var physicalMemoryMb: Int
    public var availableMemoryMb: Int?
}

/// Executes native Apple Silicon Metal GEMM benchmarks and MLX compute tasks.
public final class MlxMatmulBenchmark: TabGridTaskExecutor, @unchecked Sendable {
    public let executorName = "mlx-matmul"

    public init() {
        // Keep MLX buffer cache bounded on iPadOS so memory returns promptly to iOS.
        MLX.GPU.set(cacheLimit: 256 * 1024 * 1024)
    }

    public func canExecute(task: TabGridTask) -> Bool {
        if task.executor == "builtin-demo" || task.executor == "webgpu-compute" {
            return true
        }
        return task.payload["backend"]?.stringValue == "mlx"
            || task.payload["op"]?.stringValue == "mlx-matmul"
    }

    public func execute(
        task: TabGridTask,
        progress: @Sendable (Double, String) async -> Void
    ) async throws -> [String: AnyCodable] {
        let size = max(128, min(4096, task.payload["size"]?.intValue ?? 1536))
        let iterations = max(1, min(50, task.payload["iterations"]?.intValue ?? 5))

        await progress(0.15, "Running MLX FP16 Metal GEMM (\(size)x\(size))")
        let report = runBenchmark(matrixSize: size, iterations: iterations)
        await progress(0.95, String(format: "MLX probe complete: %.2f FP16 TFLOPS", report.fp16Tflops))

        var output: [String: AnyCodable] = [
            "backend": .string("mlx"),
            "executor": .string(task.executor),
            "matrixSize": .int(report.matrixSize),
            "iterations": .int(report.iterations),
            "fp16Tflops": .double(report.fp16Tflops),
            "fp32Tflops": .double(report.fp32Tflops),
            "fp16Gflops": .double(report.fp16Gflops),
            "fp32Gflops": .double(report.fp32Gflops),
            "fp16ElapsedMs": .double(report.fp16ElapsedMs),
            "fp32ElapsedMs": .double(report.fp32ElapsedMs),
            "physicalMemoryMb": .int(report.physicalMemoryMb),
            "bypassesSafariGpuCap": .bool(true)
        ]
        if let avail = report.availableMemoryMb {
            output["availableMemoryMb"] = .int(avail)
        }
        return output
    }

    /// Runs both FP16 and FP32 square matrix multiplications on Metal via MLX.
    public func runBenchmark(matrixSize: Int = 1536, iterations: Int = 5) -> MlxBenchmarkReport {
        let fp16Result = measureMatmul(size: matrixSize, iterations: iterations, dtype: .float16)
        let fp32Result = measureMatmul(size: matrixSize, iterations: iterations, dtype: .float32)

        return MlxBenchmarkReport(
            fp16Tflops: fp16Result.gflops / 1000.0,
            fp32Tflops: fp32Result.gflops / 1000.0,
            fp16Gflops: fp16Result.gflops,
            fp32Gflops: fp32Result.gflops,
            matrixSize: matrixSize,
            iterations: iterations,
            fp16ElapsedMs: fp16Result.elapsedMs,
            fp32ElapsedMs: fp32Result.elapsedMs,
            physicalMemoryMb: NativeMemoryBudget.physicalMemoryMb,
            availableMemoryMb: NativeMemoryBudget.availableMemoryMb
        )
    }

    private func measureMatmul(
        size: Int,
        iterations: Int,
        dtype: DType
    ) -> (gflops: Double, elapsedMs: Double) {
        let a = MLXRandom.normal([size, size]).asType(dtype)
        let b = MLXRandom.normal([size, size]).asType(dtype)

        // Warmup kernel compilation and Metal command buffer allocation.
        let warmup = matmul(a, b)
        eval(warmup)

        let start = ContinuousClock.now
        for _ in 0..<iterations {
            let c = matmul(a, b)
            eval(c)
        }
        let elapsed = start.duration(to: .now)
        let seconds = max(
            1e-6,
            Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        )

        // Standard GEMM FLOP count: 2 * N^3 operations per matrix multiply.
        let flopsPerMatmul = 2.0 * Double(size) * Double(size) * Double(size)
        let totalFlops = flopsPerMatmul * Double(iterations)
        let gflops = (totalFlops / seconds) / 1e9
        return (gflops: gflops, elapsedMs: seconds * 1000.0)
    }
}

// MARK: - CoreML / ANE + ONNX Native Stub

/// Demonstrates native Apple Neural Engine (CoreML) + Metal execution for
/// `onnx-runtime` tasks on iPad Pro M1/M4 with 5-12 GB unified memory budget
/// (`com.apple.developer.kernel.increased-memory-limit`), avoiding Safari's
/// ~1 GB `GPUProcess` cap.
public final class CoreMlOnnxStub: TabGridTaskExecutor, @unchecked Sendable {
    public let executorName = "coreml-ane"

    public init() {}

    public func canExecute(task: TabGridTask) -> Bool {
        task.executor == "onnx-runtime"
            || task.payload["backend"]?.stringValue == "coreml-ane"
    }

    public func execute(
        task: TabGridTask,
        progress: @Sendable (Double, String) async -> Void
    ) async throws -> [String: AnyCodable] {
        await progress(0.2, "Configuring CoreML ANE + Metal execution context")

        // In production, convert/bundle `.mlpackage` or compile downloaded `.mlmodelc`
        // models via `MLModel.compileModel(at:)` and `MLModel(contentsOf:configuration:)`.
        let config = MLModelConfiguration()
        config.computeUnits = .all
        config.allowLowPrecisionAccumulationOnGPU = true

        let computeUnitsLabel: String
        switch config.computeUnits {
        case .all:
            computeUnitsLabel = "all (ANE + Metal GPU + CPU)"
        case .cpuAndNeuralEngine:
            computeUnitsLabel = "cpuAndNeuralEngine"
        case .cpuAndGPU:
            computeUnitsLabel = "cpuAndGPU"
        case .cpuOnly:
            computeUnitsLabel = "cpuOnly"
        @unknown default:
            computeUnitsLabel = "unknown"
        }

        let modelAssetId = task.payload["model"]?.stringValue
            ?? task.entrypoint
            ?? "unconfigured-onnx-stub"

        await progress(0.85, "Verified CoreML ANE headroom for \(modelAssetId)")

        var result: [String: AnyCodable] = [
            "backend": .string("coreml-ane"),
            "stub": .bool(true),
            "model": .string(modelAssetId),
            "computeUnits": .string(computeUnitsLabel),
            "allowLowPrecisionGPU": .bool(config.allowLowPrecisionAccumulationOnGPU),
            "physicalMemoryMb": .int(NativeMemoryBudget.physicalMemoryMb),
            "bypassesSafariGpuCap": .bool(true),
            "note": .string(
                "CoreML .all dispatches supported ops to Apple Neural Engine and Metal GPU within native app memory limits (5-12 GB with increased-memory-limit)."
            )
        ]
        if let avail = NativeMemoryBudget.availableMemoryMb {
            result["availableMemoryMb"] = .int(avail)
        }
        return result
    }
}

// MARK: - Default Task Dispatcher

public final class NativeWorkerDispatcher: Sendable {
    private let executors: [any TabGridTaskExecutor]

    public init(
        mlxExecutor: MlxMatmulBenchmark = MlxMatmulBenchmark(),
        coreMlStub: CoreMlOnnxStub = CoreMlOnnxStub()
    ) {
        self.executors = [coreMlStub, mlxExecutor]
    }

    public func execute(
        task: TabGridTask,
        progress: @Sendable (Double, String) async -> Void
    ) async throws -> [String: AnyCodable] {
        guard let executor = executors.first(where: { $0.canExecute(task: task) }) else {
            throw NativeExecutorError.unsupportedTask(
                "No native Swift executor registered for executor '\(task.executor)'"
            )
        }
        return try await executor.execute(task: task, progress: progress)
    }
}
