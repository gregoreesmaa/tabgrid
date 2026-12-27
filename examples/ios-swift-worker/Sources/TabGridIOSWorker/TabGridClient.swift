import Foundation
import Metal
#if canImport(UIKit)
import UIKit
#endif

// MARK: - Auth & Configuration

public struct TabGridAuthConfig: Sendable, Equatable {
    public var serverURL: URL
    public var bearerToken: String?
    public var cfAccessClientId: String?
    public var cfAccessClientSecret: String?

    public init(
        serverURL: URL,
        bearerToken: String? = nil,
        cfAccessClientId: String? = nil,
        cfAccessClientSecret: String? = nil
    ) {
        self.serverURL = serverURL
        self.bearerToken = bearerToken?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.cfAccessClientId = cfAccessClientId?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.cfAccessClientSecret = cfAccessClientSecret?.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

// MARK: - AnyCodable JSON Helper

public enum AnyCodable: Codable, Sendable, Equatable {
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([AnyCodable])
    case object([String: AnyCodable])

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Int.self) {
            self = .int(value)
        } else if let value = try? container.decode(Double.self) {
            self = .double(value)
        } else if let value = try? container.decode(String.self) {
            self = .string(value)
        } else if let value = try? container.decode([AnyCodable].self) {
            self = .array(value)
        } else if let value = try? container.decode([String: AnyCodable].self) {
            self = .object(value)
        } else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Unsupported JSON value"
            )
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .null:
            try container.encodeNil()
        case .bool(let value):
            try container.encode(value)
        case .int(let value):
            try container.encode(value)
        case .double(let value):
            try container.encode(value)
        case .string(let value):
            try container.encode(value)
        case .array(let value):
            try container.encode(value)
        case .object(let value):
            try container.encode(value)
        }
    }

    public var stringValue: String? {
        if case .string(let v) = self { return v }
        return nil
    }

    public var intValue: Int? {
        switch self {
        case .int(let v): return v
        case .double(let v): return Int(v)
        default: return nil
        }
    }

    public var doubleValue: Double? {
        switch self {
        case .double(let v): return v
        case .int(let v): return Double(v)
        default: return nil
        }
    }

    public var boolValue: Bool? {
        if case .bool(let v) = self { return v }
        return nil
    }
}

// MARK: - Wire Protocol Models

public struct DeviceCapabilitiesPayload: Codable, Sendable {
    public var webgpu: Bool
    public var shaderF16: Bool
    public var maxBufferSize: Int64
    public var wasmSimd: Bool
    public var cores: Int
    public var memoryGb: Double
    public var opfs: Bool
    public var wakeLock: Bool
    public var platform: String
    public var gpuVendor: String
    public var gpuRenderer: String
    public var npu: Bool?
    public var npuBackend: String?
    public var cpuGflops: Double?
    public var gpuGflops: Double?
    public var nativeGpuBackends: [String]?
    public var mlFrameworks: [String]?
    public var unifiedMemoryMb: Int?
    public var workerVersion: String?
    public var tags: [String]

    public static func detectNative(
        gpuGflops: Double? = nil,
        nativeGpuBackends: [String] = ["mlx", "metal", "coreml-ane"]
    ) -> DeviceCapabilitiesPayload {
        let processInfo = ProcessInfo.processInfo
        let physicalBytes = processInfo.physicalMemory
        let memoryGb = Double(physicalBytes) / 1_073_741_824.0
        let unifiedMemoryMb = Int(physicalBytes / (1024 * 1024))
        let cores = max(1, processInfo.processorCount)

        let mtlDevice = MTLCreateSystemDefaultDevice()
        let maxBufferSize = Int64(mtlDevice?.maxBufferLength ?? 0)
        let rawRenderer = mtlDevice?.name ?? "apple-gpu"
        let normalizedRenderer = rawRenderer
            .lowercased()
            .replacingOccurrences(of: " ", with: "-")

        let supportsF16 = mtlDevice?.supportsFamily(.apple6) ?? true

        #if os(iOS)
        let platform = "ios"
        let wakeLockSupported = true
        #elseif os(macOS)
        let platform = "macos"
        let wakeLockSupported = false
        #else
        let platform = "apple"
        let wakeLockSupported = false
        #endif

        return DeviceCapabilitiesPayload(
            webgpu: false,
            shaderF16: supportsF16,
            maxBufferSize: maxBufferSize,
            wasmSimd: false,
            cores: cores,
            memoryGb: (memoryGb * 100).rounded() / 100,
            opfs: false,
            wakeLock: wakeLockSupported,
            platform: platform,
            gpuVendor: "apple",
            gpuRenderer: normalizedRenderer,
            npu: true,
            npuBackend: "coreml-ane",
            cpuGflops: nil,
            gpuGflops: gpuGflops,
            nativeGpuBackends: nativeGpuBackends,
            mlFrameworks: ["mlx", "onnxruntime"],
            unifiedMemoryMb: unifiedMemoryMb,
            workerVersion: "swift-ios-0.1.0",
            tags: ["ios-swift", "mlx", "metal", "coreml-ane"]
        )
    }
}

public struct RegisterWorkerRequest: Codable, Sendable {
    public var id: String?
    public var name: String?
    public var userAgent: String?
    public var capabilities: DeviceCapabilitiesPayload

    public init(
        id: String? = nil,
        name: String? = nil,
        userAgent: String? = nil,
        capabilities: DeviceCapabilitiesPayload
    ) {
        self.id = id
        self.name = name
        self.userAgent = userAgent
        self.capabilities = capabilities
    }
}

public struct WorkerRecord: Codable, Sendable {
    public var id: String
    public var name: String
    public var status: String
    public var activeTaskId: String?
    public var tasksCompleted: Int?
    public var tasksFailed: Int?
}

public struct LiveGpuVitalsPayload: Codable, Sendable {
    public var backend: String
    public var name: String?
    public var unifiedMemoryMb: Int?
    public var memoryPressure: String?

    public init(
        backend: String,
        name: String? = nil,
        unifiedMemoryMb: Int? = nil,
        memoryPressure: String? = nil
    ) {
        self.backend = backend
        self.name = name
        self.unifiedMemoryMb = unifiedMemoryMb
        self.memoryPressure = memoryPressure
    }
}

public struct RunnerTelemetryPayload: Codable, Sendable {
    public var sampledAt: Int64
    public var activeLanes: Int
    public var maxLanes: Int
    public var tasksPerMin: Double
    public var avgTaskMs: Double
    public var networkRttMs: Double?
    public var connectionState: String
    public var batteryLevel: Double?
    public var batteryCharging: Bool?
    public var gpu: LiveGpuVitalsPayload?

    public init(
        sampledAt: Int64 = Int64(Date().timeIntervalSince1970 * 1000),
        activeLanes: Int,
        maxLanes: Int,
        tasksPerMin: Double,
        avgTaskMs: Double,
        networkRttMs: Double? = nil,
        connectionState: String = "connected",
        batteryLevel: Double? = nil,
        batteryCharging: Bool? = nil,
        gpu: LiveGpuVitalsPayload? = nil
    ) {
        self.sampledAt = sampledAt
        self.activeLanes = activeLanes
        self.maxLanes = maxLanes
        self.tasksPerMin = tasksPerMin
        self.avgTaskMs = avgTaskMs
        self.networkRttMs = networkRttMs
        self.connectionState = connectionState
        if let batteryLevel, batteryLevel >= 0.0, batteryLevel <= 1.0 {
            self.batteryLevel = batteryLevel
        } else {
            self.batteryLevel = nil
        }
        self.batteryCharging = batteryCharging
        self.gpu = gpu
    }
}

public struct HeartbeatRequest: Codable, Sendable {
    public var leaseToken: String?
    public var progress: Double?
    public var progressMessage: String?
    public var capabilities: DeviceCapabilitiesPayload?
    public var telemetry: RunnerTelemetryPayload?

    public init(
        leaseToken: String? = nil,
        progress: Double? = nil,
        progressMessage: String? = nil,
        capabilities: DeviceCapabilitiesPayload? = nil,
        telemetry: RunnerTelemetryPayload? = nil
    ) {
        self.leaseToken = leaseToken
        self.progress = progress
        self.progressMessage = progressMessage
        self.capabilities = capabilities
        self.telemetry = telemetry
    }
}

public struct HeartbeatResponse: Codable, Sendable {
    public var ok: Bool
    public var worker: WorkerRecord
    public var leaseExpiresAt: Int64?
}

public struct ClaimTaskRequest: Codable, Sendable {
    public var allowConcurrent: Bool?
    public var allowGpu: Bool?
    public var preferredTaskId: String?

    public init(
        allowConcurrent: Bool? = nil,
        allowGpu: Bool? = true,
        preferredTaskId: String? = nil
    ) {
        self.allowConcurrent = allowConcurrent
        self.allowGpu = allowGpu
        self.preferredTaskId = preferredTaskId
    }
}

public struct TabGridTask: Codable, Sendable {
    public var id: String
    public var jobId: String
    public var key: String?
    public var executor: String
    public var entrypoint: String?
    public var payload: [String: AnyCodable]
    public var timeoutMs: Int?
}

public struct LeaseGrant: Codable, Sendable {
    public var task: TabGridTask
    public var leaseToken: String
    public var leaseExpiresAt: Int64
    public var heartbeatIntervalMs: Int?
}

private struct ClaimResponseEnvelope: Codable, Sendable {
    var lease: LeaseGrant?
}

public struct TaskCompleteRequest: Codable, Sendable {
    public var taskId: String
    public var workerId: String
    public var leaseToken: String
    public var result: [String: AnyCodable]
    public var durationMs: Int?
}

public struct TaskFailRequest: Codable, Sendable {
    public var taskId: String
    public var workerId: String
    public var leaseToken: String
    public var error: String
    public var retryable: Bool
    public var durationMs: Int?
}

public struct TabGridSSEEvent: Sendable {
    public var type: String
    public var data: String
}

public enum TabGridClientError: Error, LocalizedError, Sendable {
    case invalidURL(String)
    case httpError(statusCode: Int, message: String)
    case invalidResponse

    public var errorDescription: String? {
        switch self {
        case .invalidURL(let url):
            return "Invalid TabGrid URL: \(url)"
        case .httpError(let statusCode, let message):
            return "TabGrid HTTP \(statusCode): \(message)"
        case .invalidResponse:
            return "Unexpected response from TabGrid coordinator"
        }
    }
}

private struct ApiErrorEnvelope: Codable {
    var error: String?
}

// MARK: - Native URLSession Client

/// Native URLSession client for the TabGrid HTTP/SSE worker wire protocol.
///
/// Protocol endpoints used:
/// - `POST /api/workers/register`
/// - `POST /api/workers/:id/heartbeat`
/// - `POST /api/workers/:id/claim` (TabGrid's worker-scoped task claim route)
/// - `POST /api/tasks/:id/complete`
/// - `POST /api/tasks/:id/fail`
/// - `POST /api/workers/:id/offline`
/// - `GET  /api/events` (SSE stream)
public final class TabGridClient: @unchecked Sendable {
    private let config: TabGridAuthConfig
    private let session: URLSession
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()

    public init(config: TabGridAuthConfig, session: URLSession? = nil) {
        self.config = config
        if let session {
            self.session = session
        } else {
            let urlConfig = URLSessionConfiguration.default
            urlConfig.timeoutIntervalForRequest = 30
            urlConfig.timeoutIntervalForResource = 300
            self.session = URLSession(configuration: urlConfig)
        }
    }

    /// Registers this Apple Silicon device as a native TabGrid worker.
    ///
    /// Advertises `nativeGpuBackends: ["mlx", "metal", "coreml-ane"]` by default.
    /// If an older coordinator's strict schema only accepts `["mlx", "metal"]` in
    /// `nativeGpuBackends`, retries once with `["mlx", "metal"]` while keeping
    /// `npu: true` and `npuBackend: "coreml-ane"`.
    public func registerWorker(
        id: String? = nil,
        name: String? = nil,
        capabilities: DeviceCapabilitiesPayload
    ) async throws -> WorkerRecord {
        let requestPayload = RegisterWorkerRequest(
            id: id,
            name: name,
            userAgent: Self.defaultUserAgent(),
            capabilities: capabilities
        )

        do {
            return try await sendJSON(
                method: "POST",
                path: "/api/workers/register",
                body: requestPayload
            )
        } catch let TabGridClientError.httpError(statusCode, message)
            where statusCode == 400 && message.contains("nativeGpuBackends") {
            var compatibleCaps = capabilities
            compatibleCaps.nativeGpuBackends = (capabilities.nativeGpuBackends ?? [])
                .filter { $0 != "coreml-ane" }
            if compatibleCaps.nativeGpuBackends?.isEmpty ?? true {
                compatibleCaps.nativeGpuBackends = ["mlx", "metal"]
            }
            let fallbackPayload = RegisterWorkerRequest(
                id: id,
                name: name,
                userAgent: Self.defaultUserAgent(),
                capabilities: compatibleCaps
            )
            return try await sendJSON(
                method: "POST",
                path: "/api/workers/register",
                body: fallbackPayload
            )
        }
    }

    /// Sends a heartbeat with optional active lease renewal and live telemetry.
    public func heartbeat(
        workerId: String,
        request: HeartbeatRequest
    ) async throws -> (response: HeartbeatResponse, rttMs: Double) {
        let start = ContinuousClock.now
        let encodedId = Self.escapePathSegment(workerId)
        let response: HeartbeatResponse = try await sendJSON(
            method: "POST",
            path: "/api/workers/\(encodedId)/heartbeat",
            body: request
        )
        let elapsed = start.duration(to: .now)
        let rttMs = Double(elapsed.components.seconds) * 1000.0
            + Double(elapsed.components.attoseconds) / 1e15
        return (response, max(0, rttMs))
    }

    /// Claims the next eligible task for this worker, returning `nil` on HTTP 204.
    public func claimTask(
        workerId: String,
        options: ClaimTaskRequest = ClaimTaskRequest()
    ) async throws -> LeaseGrant? {
        let encodedId = Self.escapePathSegment(workerId)
        let request = try buildRequest(
            method: "POST",
            path: "/api/workers/\(encodedId)/claim",
            body: options
        )
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw TabGridClientError.invalidResponse
        }
        if http.statusCode == 204 {
            return nil
        }
        try validateHTTPStatus(http, data: data)
        if data.isEmpty {
            return nil
        }
        let envelope = try decoder.decode(ClaimResponseEnvelope.self, from: data)
        return envelope.lease
    }

    /// Submits a completed task result to `/api/tasks/:id/complete`.
    public func completeTask(
        taskId: String,
        workerId: String,
        leaseToken: String,
        result: [String: AnyCodable],
        durationMs: Int? = nil
    ) async throws {
        let encodedTaskId = Self.escapePathSegment(taskId)
        let payload = TaskCompleteRequest(
            taskId: taskId,
            workerId: workerId,
            leaseToken: leaseToken,
            result: result,
            durationMs: durationMs
        )
        let request = try buildRequest(
            method: "POST",
            path: "/api/tasks/\(encodedTaskId)/complete",
            body: payload
        )
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw TabGridClientError.invalidResponse
        }
        try validateHTTPStatus(http, data: data)
    }

    /// Reports a failed task execution to `/api/tasks/:id/fail`.
    public func failTask(
        taskId: String,
        workerId: String,
        leaseToken: String,
        error: String,
        retryable: Bool = true,
        durationMs: Int? = nil
    ) async throws {
        let encodedTaskId = Self.escapePathSegment(taskId)
        let payload = TaskFailRequest(
            taskId: taskId,
            workerId: workerId,
            leaseToken: leaseToken,
            error: error,
            retryable: retryable,
            durationMs: durationMs
        )
        let request = try buildRequest(
            method: "POST",
            path: "/api/tasks/\(encodedTaskId)/fail",
            body: payload
        )
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw TabGridClientError.invalidResponse
        }
        try validateHTTPStatus(http, data: data)
    }

    /// Marks the worker offline cleanly and releases any active leases.
    public func setOffline(workerId: String) async throws {
        let encodedId = Self.escapePathSegment(workerId)
        let emptyBody: [String: String] = [:]
        let request = try buildRequest(
            method: "POST",
            path: "/api/workers/\(encodedId)/offline",
            body: emptyBody
        )
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw TabGridClientError.invalidResponse
        }
        try validateHTTPStatus(http, data: data)
    }

    /// Connects to `GET /api/events` (SSE) using native `URLSession.bytes(for:)`.
    public func streamEvents() -> AsyncThrowingStream<TabGridSSEEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    var request = try buildRequest(method: "GET", path: "/api/events", body: Optional<String>.none)
                    request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
                    request.timeoutInterval = 3600

                    let (bytes, response) = try await session.bytes(for: request)
                    guard let http = response as? HTTPURLResponse else {
                        throw TabGridClientError.invalidResponse
                    }
                    guard (200..<300).contains(http.statusCode) else {
                        throw TabGridClientError.httpError(
                            statusCode: http.statusCode,
                            message: "SSE connection rejected"
                        )
                    }

                    var currentEvent = "message"
                    var dataLines: [String] = []

                    for try await line in bytes.lines {
                        try Task.checkCancellation()
                        if line.isEmpty {
                            if !dataLines.isEmpty {
                                let event = TabGridSSEEvent(
                                    type: currentEvent,
                                    data: dataLines.joined(separator: "\n")
                                )
                                continuation.yield(event)
                            }
                            currentEvent = "message"
                            dataLines.removeAll(keepingCapacity: true)
                            continue
                        }
                        if line.hasPrefix(":") {
                            continue
                        }
                        if line.hasPrefix("event:") {
                            currentEvent = String(line.dropFirst(6))
                                .trimmingCharacters(in: .whitespaces)
                        } else if line.hasPrefix("data:") {
                            let value = String(line.dropFirst(5))
                            dataLines.append(value.hasPrefix(" ") ? String(value.dropFirst()) : value)
                        }
                    }
                    continuation.finish()
                } catch is CancellationError {
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }

            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }

    // MARK: - Device Telemetry Helpers

    public static func currentBatteryInfo() -> (level: Double?, charging: Bool?) {
        #if os(iOS)
        let device = UIDevice.current
        if !device.isBatteryMonitoringEnabled {
            device.isBatteryMonitoringEnabled = true
        }
        let rawLevel = Double(device.batteryLevel)
        let validLevel: Double? = (rawLevel >= 0.0 && rawLevel <= 1.0) ? rawLevel : nil
        let charging: Bool?
        switch device.batteryState {
        case .charging, .full:
            charging = true
        case .unplugged:
            charging = false
        case .unknown:
            charging = nil
        @unknown default:
            charging = nil
        }
        return (validLevel, charging)
        #else
        return (nil, nil)
        #endif
    }

    public static func defaultDeviceName() -> String {
        #if os(iOS)
        return UIDevice.current.name
        #else
        return Host.current().localizedName ?? ProcessInfo.processInfo.hostName
        #endif
    }

    // MARK: - Private Request Helpers

    private func sendJSON<RequestBody: Encodable, ResponseBody: Decodable>(
        method: String,
        path: String,
        body: RequestBody
    ) async throws -> ResponseBody {
        let request = try buildRequest(method: method, path: path, body: body)
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw TabGridClientError.invalidResponse
        }
        try validateHTTPStatus(http, data: data)
        return try decoder.decode(ResponseBody.self, from: data)
    }

    private func buildRequest<Body: Encodable>(
        method: String,
        path: String,
        body: Body?
    ) throws -> URLRequest {
        guard let url = URL(string: path, relativeTo: config.serverURL)?.absoluteURL else {
            throw TabGridClientError.invalidURL(path)
        }
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.setValue("application/json; charset=utf-8", forHTTPHeaderField: "Accept")

        if let token = config.bearerToken, !token.isEmpty {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        if let clientId = config.cfAccessClientId, !clientId.isEmpty {
            request.setValue(clientId, forHTTPHeaderField: "CF-Access-Client-Id")
        }
        if let clientSecret = config.cfAccessClientSecret, !clientSecret.isEmpty {
            request.setValue(clientSecret, forHTTPHeaderField: "CF-Access-Client-Secret")
        }

        if let body {
            request.setValue("application/json; charset=utf-8", forHTTPHeaderField: "Content-Type")
            request.httpBody = try encoder.encode(body)
        }
        return request
    }

    private func validateHTTPStatus(_ response: HTTPURLResponse, data: Data) throws {
        guard (200..<300).contains(response.statusCode) else {
            let envelope = try? decoder.decode(ApiErrorEnvelope.self, from: data)
            let message = envelope?.error
                ?? String(data: data, encoding: .utf8)
                ?? HTTPURLResponse.localizedString(forStatusCode: response.statusCode)
            throw TabGridClientError.httpError(statusCode: response.statusCode, message: message)
        }
    }

    private static func escapePathSegment(_ segment: String) -> String {
        segment.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? segment
    }

    private static func defaultUserAgent() -> String {
        #if os(iOS)
        return "TabGridIOSWorker/0.1.0 (iOS \(ProcessInfo.processInfo.operatingSystemVersionString))"
        #else
        return "TabGridIOSWorker/0.1.0 (macOS \(ProcessInfo.processInfo.operatingSystemVersionString))"
        #endif
    }
}
