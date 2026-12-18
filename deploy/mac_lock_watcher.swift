import Foundation
import AppKit

final class LockSleepWatcher: NSObject {
    private let endpoint = URL(string: "https://your-gateway.example.com/sleep?only_if_idle=1&source=mac-lock")!
    private let keyPath = (NSHomeDirectory() as NSString).appendingPathComponent(".config/qwen4-gateway/api_key")
    private var lastTrigger: Date = .distantPast
    private let lock = NSLock()

    private func log(_ msg: String) {
        let df = ISO8601DateFormatter()
        let line = "[\(df.string(from: Date()))] [ds41-lock-watcher] \(msg)\n"
        if let data = line.data(using: .utf8) {
            FileHandle.standardOutput.write(data)
        }
    }

    func triggerSleep(reason: String, bypassDebounce: Bool = false) -> Bool {
        lock.lock()
        let now = Date()
        if !bypassDebounce && now.timeIntervalSince(lastTrigger) < 15.0 {
            lock.unlock()
            return false
        }
        lastTrigger = now
        lock.unlock()

        guard let rawKey = try? String(contentsOfFile: keyPath, encoding: .utf8) else {
            log("ERROR: missing API key at \(keyPath)")
            return false
        }
        let apiKey = rawKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !apiKey.isEmpty else {
            log("ERROR: empty API key at \(keyPath)")
            return false
        }

        var req = URLRequest(url: endpoint)
        req.httpMethod = "POST"
        req.timeoutInterval = 8.0
        req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")

        let sem = DispatchSemaphore(value: 0)
        var ok = false
        let task = URLSession.shared.dataTask(with: req) { [weak self] data, resp, err in
            defer { sem.signal() }
            if let err = err {
                self?.log("reason=\(reason) error=\(err.localizedDescription)")
                return
            }
            let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
            let body = data.flatMap { String(data: $0, encoding: .utf8) } ?? ""
            self?.log("reason=\(reason) http=\(code) body=\(body.prefix(200))")
            ok = (200..<300).contains(code)
        }
        task.resume()
        _ = sem.wait(timeout: .now() + 9.0)
        return ok
    }

    @objc func onScreenLocked(_ note: Notification) {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            _ = self?.triggerSleep(reason: "screen_locked")
        }
    }

    @objc func onWillSleep(_ note: Notification) {
        // Synchronous on willSleep so macOS waits up to a couple seconds for the fast POST before suspending NIC
        _ = triggerSleep(reason: "system_will_sleep")
    }

    func start() {
        DistributedNotificationCenter.default().addObserver(
            self,
            selector: #selector(onScreenLocked(_:)),
            name: NSNotification.Name("com.apple.screenIsLocked"),
            object: nil
        )
        NSWorkspace.shared.notificationCenter.addObserver(
            self,
            selector: #selector(onWillSleep(_:)),
            name: NSWorkspace.willSleepNotification,
            object: nil
        )
        log("Started (watching com.apple.screenIsLocked + NSWorkspace.willSleepNotification)")
        RunLoop.main.run()
    }
}

let watcher = LockSleepWatcher()
if CommandLine.arguments.contains("--test") {
    let ok = watcher.triggerSleep(reason: "cli_test", bypassDebounce: true)
    exit(ok ? 0 : 1)
}
watcher.start()
