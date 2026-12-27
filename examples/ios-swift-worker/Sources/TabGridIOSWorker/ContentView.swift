import SwiftUI
#if canImport(UIKit)
import UIKit
#endif

// MARK: - Worker Runtime Coordinator

@MainActor
public final class TabGridWorkerViewModel: ObservableObject {
    @Published public var serverURLString: String = "https://tabgrid.eesmaa.eu"
    @Published public var workerName: String = TabGridClient.defaultDeviceName()
    @Published public var bearerToken: String = ""
    @Published public var cfAccessClientId: String = ""
    @Published public var cfAccessClientSecret: String = ""

    @Published public private(set) var isRunning: Bool = false
    @Published public private(set) var connectionState: String = "disconnected"
    @Published public private(set) var workerId: String?
    @Published public private(set) var activeTaskLabel: String = "Idle"
    @Published public private(set) var completedCount: Int = 0
    @Published public private(set) var failedCount: Int = 0
    @Published public private(set) var fp16Tflops: Double = 0
    @Published public private(set) var fp32Tflops: Double = 0
    @Published public private(set) var physicalMemoryGb: Double = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
    @Published public private(set) var availableMemoryMb: Int? = NativeMemoryBudget.availableMemoryMb
    @Published public private(set) var batteryPercent: Int?
    @Published public private(set) var lastRttMs: Double?
    @Published public private(set) var logs: [String] = []

    private let benchmark = MlxMatmulBenchmark()
    private let dispatcher: NativeWorkerDispatcher

    private var runTask: Task<Void, Never>?
    private var sseTask: Task<Void, Never>?
    private var activeClient: TabGridClient?

    private var activeLeaseToken: String?
    private var activeTaskProgress: Double?
    private var activeTaskMessage: String?
    private var totalTaskDurationMs: Double = 0
    private var startedAt: Date?

    public init() {
        self.dispatcher = NativeWorkerDispatcher(
            mlxExecutor: benchmark,
            coreMlStub: CoreMlOnnxStub()
        )
        refreshLocalVitals()
    }

    public func toggleWorker() {
        if isRunning {
            stopWorker()
        } else {
            startWorker()
        }
    }

    public func runManualBenchmark() {
        Task {
            appendLog("Running MLX Metal benchmark (1536x1536)...")
            let report = await Task.detached(priority: .userInitiated) { [benchmark] in
                benchmark.runBenchmark(matrixSize: 1536, iterations: 5)
            }.value
            self.fp16Tflops = report.fp16Tflops
            self.fp32Tflops = report.fp32Tflops
            self.availableMemoryMb = report.availableMemoryMb
            appendLog(
                String(
                    format: "MLX Metal: %.2f TFLOPS (FP16), %.2f TFLOPS (FP32)",
                    report.fp16Tflops,
                    report.fp32Tflops
                )
            )
        }
    }

    public func startWorker() {
        guard !isRunning else { return }

        guard let url = URL(string: serverURLString.trimmingCharacters(in: .whitespacesAndNewlines)),
              url.scheme == "http" || url.scheme == "https" else {
            appendLog("Invalid server URL. Expected http:// or https://")
            return
        }

        let auth = TabGridAuthConfig(
            serverURL: url,
            bearerToken: bearerToken.isEmpty ? nil : bearerToken,
            cfAccessClientId: cfAccessClientId.isEmpty ? nil : cfAccessClientId,
            cfAccessClientSecret: cfAccessClientSecret.isEmpty ? nil : cfAccessClientSecret
        )
        let client = TabGridClient(config: auth)
        self.activeClient = client
        self.isRunning = true
        self.connectionState = "reconnecting"
        self.startedAt = Date()
        self.activeTaskLabel = "Probing MLX Metal..."

        #if os(iOS)
        // Native iOS/iPadOS wake lock without Safari screen-dimming workarounds.
        UIApplication.shared.isIdleTimerDisabled = true
        UIDevice.current.isBatteryMonitoringEnabled = true
        #endif

        appendLog("Starting native worker for \(url.absoluteString)")

        runTask = Task { [weak self] in
            await self?.workerLifecycle(client: client)
        }
    }

    public func stopWorker() {
        guard isRunning else { return }
        isRunning = false
        connectionState = "disconnected"
        activeTaskLabel = "Stopped"

        runTask?.cancel()
        runTask = nil
        sseTask?.cancel()
        sseTask = nil

        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = false
        #endif

        let idToOffline = workerId
        let client = activeClient
        activeClient = nil
        activeLeaseToken = nil

        if let idToOffline, let client {
            Task.detached {
                try? await client.setOffline(workerId: idToOffline)
            }
        }
        appendLog("Worker stopped")
    }

    // MARK: - Worker Lifecycle Loops

    private func workerLifecycle(client: TabGridClient) async {
        // 1. Startup MLX GPU probe so coordinator routing sees true Metal GFLOPS.
        let probe = await Task.detached(priority: .userInitiated) { [benchmark] in
            benchmark.runBenchmark(matrixSize: 1024, iterations: 3)
        }.value
        self.fp16Tflops = probe.fp16Tflops
        self.fp32Tflops = probe.fp32Tflops
        self.availableMemoryMb = probe.availableMemoryMb

        // 2. Register worker with TabGrid coordinator.
        let caps = DeviceCapabilitiesPayload.detectNative(
            gpuGflops: (probe.fp16Gflops * 10).rounded() / 10
        )

        do {
            let record = try await client.registerWorker(
                id: workerId,
                name: workerName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    ? TabGridClient.defaultDeviceName()
                    : workerName,
                capabilities: caps
            )
            self.workerId = record.id
            self.connectionState = "connected"
            self.activeTaskLabel = "Idle"
            appendLog("Registered worker \(record.id) (\(caps.gpuRenderer))")
        } catch {
            appendLog("Registration failed: \(error.localizedDescription)")
            stopWorker()
            return
        }

        guard let registeredId = self.workerId else { return }

        // 3. Background SSE listener for remote reload / event stream visibility.
        sseTask = Task { [weak self] in
            await self?.runSSELoop(client: client)
        }

        // 4. Periodic heartbeat + sequential claim loop.
        let heartbeatTask = Task { [weak self] in
            while !Task.isCancelled {
                await self?.sendHeartbeat(client: client, workerId: registeredId)
                try? await Task.sleep(for: .seconds(12))
            }
        }
        defer { heartbeatTask.cancel() }

        while !Task.isCancelled && isRunning {
            do {
                if let lease = try await client.claimTask(
                    workerId: registeredId,
                    options: ClaimTaskRequest(allowConcurrent: false, allowGpu: true)
                ) {
                    await executeLease(lease, client: client, workerId: registeredId)
                } else {
                    activeTaskLabel = "Idle (polling)"
                    try await Task.sleep(for: .seconds(2))
                }
            } catch is CancellationError {
                break
            } catch {
                connectionState = "reconnecting"
                appendLog("Claim error: \(error.localizedDescription)")
                try? await Task.sleep(for: .seconds(4))
            }
        }
    }

    private func executeLease(_ lease: LeaseGrant, client: TabGridClient, workerId: String) async {
        let task = lease.task
        activeLeaseToken = lease.leaseToken
        activeTaskProgress = 0.05
        activeTaskMessage = "Running \(task.executor)"
        activeTaskLabel = task.key ?? task.id
        appendLog("Claimed task \(task.id) [\(task.executor)]")

        let start = ContinuousClock.now
        do {
            let result = try await dispatcher.execute(task: task) { [weak self] progress, message in
                await MainActor.run {
                    self?.activeTaskProgress = progress
                    self?.activeTaskMessage = message
                }
            }
            let elapsed = start.duration(to: .now)
            let durationMs = Int(
                Double(elapsed.components.seconds) * 1000.0
                    + Double(elapsed.components.attoseconds) / 1e15
            )
            try await client.completeTask(
                taskId: task.id,
                workerId: workerId,
                leaseToken: lease.leaseToken,
                result: result,
                durationMs: max(0, durationMs)
            )
            completedCount += 1
            totalTaskDurationMs += Double(max(0, durationMs))
            appendLog("Completed \(task.id) in \(durationMs) ms")
        } catch {
            let elapsed = start.duration(to: .now)
            let durationMs = Int(
                Double(elapsed.components.seconds) * 1000.0
                    + Double(elapsed.components.attoseconds) / 1e15
            )
            failedCount += 1
            appendLog("Failed \(task.id): \(error.localizedDescription)")
            try? await client.failTask(
                taskId: task.id,
                workerId: workerId,
                leaseToken: lease.leaseToken,
                error: error.localizedDescription,
                retryable: true,
                durationMs: max(0, durationMs)
            )
        }

        activeLeaseToken = nil
        activeTaskProgress = nil
        activeTaskMessage = nil
        activeTaskLabel = "Idle"
        refreshLocalVitals()
    }

    private func sendHeartbeat(client: TabGridClient, workerId: String) async {
        refreshLocalVitals()
        let battery = TabGridClient.currentBatteryInfo()
        let elapsedMin = max(1.0 / 60.0, (Date().timeIntervalSince(startedAt ?? Date())) / 60.0)
        let totalDone = completedCount + failedCount
        let avgMs = completedCount > 0 ? totalTaskDurationMs / Double(completedCount) : 0

        let telemetry = RunnerTelemetryPayload(
            activeLanes: activeLeaseToken == nil ? 0 : 1,
            maxLanes: 1,
            tasksPerMin: Double(totalDone) / elapsedMin,
            avgTaskMs: avgMs,
            networkRttMs: lastRttMs,
            connectionState: connectionState,
            batteryLevel: battery.level,
            batteryCharging: battery.charging,
            gpu: LiveGpuVitalsPayload(
                backend: "mlx",
                name: DeviceCapabilitiesPayload.detectNative().gpuRenderer,
                unifiedMemoryMb: NativeMemoryBudget.physicalMemoryMb,
                memoryPressure: availableMemoryMb.map { "\($0) MiB free" }
            )
        )

        do {
            let (_, rttMs) = try await client.heartbeat(
                workerId: workerId,
                request: HeartbeatRequest(
                    leaseToken: activeLeaseToken,
                    progress: activeTaskProgress,
                    progressMessage: activeTaskMessage,
                    telemetry: telemetry
                )
            )
            self.lastRttMs = rttMs
            self.connectionState = "connected"
        } catch {
            self.connectionState = "reconnecting"
        }
    }

    private func runSSELoop(client: TabGridClient) async {
        while !Task.isCancelled && isRunning {
            do {
                for try await event in client.streamEvents() {
                    if Task.isCancelled || !isRunning { break }
                    if event.type == "worker.reload" {
                        appendLog("SSE: remote reload requested")
                    }
                }
            } catch is CancellationError {
                break
            } catch {
                try? await Task.sleep(for: .seconds(5))
            }
        }
    }

    private func refreshLocalVitals() {
        availableMemoryMb = NativeMemoryBudget.availableMemoryMb
        let battery = TabGridClient.currentBatteryInfo()
        if let level = battery.level {
            batteryPercent = Int((level * 100).rounded())
        }
    }

    private func appendLog(_ line: String) {
        let formatter = DateFormatter()
        formatter.dateFormat = "HH:mm:ss"
        let stamped = "[\(formatter.string(from: Date()))] \(line)"
        logs.insert(stamped, at: 0)
        if logs.count > 40 {
            logs.removeLast(logs.count - 40)
        }
    }
}

// MARK: - OLED Dark SwiftUI View

public struct ContentView: View {
    @StateObject private var model = TabGridWorkerViewModel()
    @State private var showAuthFields = false

    public init() {}

    public var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    headerSection
                    connectionSection
                    controlsSection
                    telemetryGrid
                    logSection
                }
                .padding(16)
            }
            .background(Color.black.ignoresSafeArea())
            .navigationTitle("TabGrid Worker")
            #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
            #endif
        }
        .preferredColorScheme(.dark)
    }

    private var headerSection: some View {
        HStack(spacing: 12) {
            Circle()
                .fill(statusColor)
                .frame(width: 12, height: 12)
            VStack(alignment: .leading, spacing: 2) {
                Text(model.isRunning ? "Native Worker Active" : "Native Worker Standby")
                    .font(.headline)
                    .foregroundStyle(.white)
                Text("MLX + Metal + CoreML ANE | Wake Lock \(model.isRunning ? "ON" : "OFF")")
                    .font(.caption)
                    .foregroundStyle(.gray)
            }
            Spacer()
            if let workerId = model.workerId {
                Text(workerId)
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
        }
        .padding(14)
        .background(Color(white: 0.06))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var connectionSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("COORDINATOR")
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.gray)

            TextField("Server URL", text: $model.serverURLString)
                .textFieldStyle(.plain)
                #if os(iOS)
                .keyboardType(.URL)
                .textInputAutocapitalization(.never)
                #endif
                .autocorrectionDisabled()
                .padding(10)
                .background(Color(white: 0.08))
                .clipShape(RoundedRectangle(cornerRadius: 8))
                .disabled(model.isRunning)

            TextField("Device Name", text: $model.workerName)
                .textFieldStyle(.plain)
                .autocorrectionDisabled()
                .padding(10)
                .background(Color(white: 0.08))
                .clipShape(RoundedRectangle(cornerRadius: 8))
                .disabled(model.isRunning)

            DisclosureGroup("Auth & Cloudflare Access (Optional)", isExpanded: $showAuthFields) {
                VStack(spacing: 8) {
                    SecureField("Bearer Token", text: $model.bearerToken)
                        .textFieldStyle(.plain)
                        .padding(10)
                        .background(Color(white: 0.08))
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                    TextField("CF-Access-Client-Id", text: $model.cfAccessClientId)
                        .textFieldStyle(.plain)
                        .autocorrectionDisabled()
                        .padding(10)
                        .background(Color(white: 0.08))
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                    SecureField("CF-Access-Client-Secret", text: $model.cfAccessClientSecret)
                        .textFieldStyle(.plain)
                        .padding(10)
                        .background(Color(white: 0.08))
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                }
                .padding(.top, 6)
                .disabled(model.isRunning)
            }
            .tint(.gray)
            .font(.footnote)
        }
        .padding(14)
        .background(Color(white: 0.05))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var controlsSection: some View {
        HStack(spacing: 12) {
            Button(action: model.toggleWorker) {
                HStack {
                    Image(systemName: model.isRunning ? "stop.fill" : "play.fill")
                    Text(model.isRunning ? "Stop Worker" : "Start Worker")
                        .fontWeight(.semibold)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 12)
                .background(model.isRunning ? Color.red.opacity(0.85) : Color.green.opacity(0.85))
                .foregroundStyle(.white)
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }

            Button(action: model.runManualBenchmark) {
                HStack {
                    Image(systemName: "cpu")
                    Text("Probe MLX")
                }
                .padding(.vertical, 12)
                .padding(.horizontal, 14)
                .background(Color(white: 0.12))
                .foregroundStyle(.white)
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }
        }
    }

    private var telemetryGrid: some View {
        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
            metricTile(title: "Completed", value: "\(model.completedCount)", accent: .green)
            metricTile(title: "Failed", value: "\(model.failedCount)", accent: model.failedCount > 0 ? .orange : .gray)
            metricTile(
                title: "MLX FP16",
                value: model.fp16Tflops > 0 ? String(format: "%.2f TFLOPS", model.fp16Tflops) : "Pending",
                accent: .cyan
            )
            metricTile(
                title: "MLX FP32",
                value: model.fp32Tflops > 0 ? String(format: "%.2f TFLOPS", model.fp32Tflops) : "Pending",
                accent: .blue
            )
            metricTile(
                title: "Unified RAM",
                value: model.availableMemoryMb.map {
                    String(format: "%.1f / %.0f GB", Double($0) / 1024.0, model.physicalMemoryGb)
                } ?? String(format: "%.1f GB", model.physicalMemoryGb),
                accent: .purple
            )
            metricTile(
                title: "Battery / RTT",
                value: "\(model.batteryPercent.map { "\($0)%" } ?? "N/A") | \(model.lastRttMs.map { "\(Int($0)) ms" } ?? "-")",
                accent: .yellow
            )
        }
    }

    private var logSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("ACTIVITY LOG")
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.gray)
                Spacer()
                Text(model.activeTaskLabel)
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
            }

            if model.logs.isEmpty {
                Text("Tap Start Worker to register with TabGrid and claim native Metal/ANE tasks.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(Array(model.logs.enumerated()), id: \.offset) { _, entry in
                    Text(entry)
                        .font(.caption2.monospaced())
                        .foregroundStyle(Color(white: 0.82))
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
        .padding(14)
        .background(Color(white: 0.05))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private func metricTile(title: String, value: String, accent: Color) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title.uppercased())
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.gray)
            Text(value)
                .font(.subheadline.weight(.semibold).monospacedDigit())
                .foregroundStyle(accent)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(Color(white: 0.05))
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }

    private var statusColor: Color {
        switch model.connectionState {
        case "connected":
            return .green
        case "reconnecting":
            return .orange
        default:
            return .gray
        }
    }
}
