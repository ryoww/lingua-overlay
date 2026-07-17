use std::{
    fmt,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError},
    },
    thread,
    time::Duration,
};

use serde_json::{Value, json};

#[derive(Debug, Clone)]
pub struct WorkerCommand {
    program: PathBuf,
    args: Vec<String>,
    working_directory: PathBuf,
    model_directory: PathBuf,
    cache_directory: PathBuf,
}

impl WorkerCommand {
    pub fn discover(repo_root: &Path, cache_directory: &Path) -> Result<Self, WorkerClientError> {
        if let Some(executable) = std::env::var_os("LINGUA_INFERENCE_WORKER") {
            return Ok(Self {
                program: PathBuf::from(executable),
                args: Vec::new(),
                working_directory: repo_root.into(),
                model_directory: repo_root.join("model"),
                cache_directory: cache_directory.into(),
            });
        }

        #[cfg(windows)]
        let venv_entrypoint = repo_root
            .join("inference-worker")
            .join(".venv")
            .join("Scripts")
            .join("lingua-inference-worker.exe");
        #[cfg(not(windows))]
        let venv_entrypoint = repo_root
            .join("inference-worker")
            .join(".venv")
            .join("bin")
            .join("lingua-inference-worker");

        if venv_entrypoint.is_file() {
            return Ok(Self {
                program: venv_entrypoint,
                args: Vec::new(),
                working_directory: repo_root.into(),
                model_directory: repo_root.join("model"),
                cache_directory: cache_directory.into(),
            });
        }

        if !repo_root
            .join("inference-worker")
            .join("pyproject.toml")
            .is_file()
        {
            return Err(WorkerClientError::Spawn(
                "inference-workerプロジェクトが見つかりません".into(),
            ));
        }
        Ok(Self {
            program: PathBuf::from("uv"),
            args: vec![
                "run".into(),
                "--project".into(),
                repo_root
                    .join("inference-worker")
                    .to_string_lossy()
                    .into_owned(),
                "--no-sync".into(),
                "lingua-inference-worker".into(),
            ],
            working_directory: repo_root.into(),
            model_directory: repo_root.join("model"),
            cache_directory: cache_directory.into(),
        })
    }

    #[cfg(test)]
    fn for_test(program: PathBuf, args: Vec<String>, working_directory: PathBuf) -> Self {
        Self {
            program,
            args,
            model_directory: working_directory.join("model"),
            cache_directory: working_directory.join("cache"),
            working_directory,
        }
    }
}

#[derive(Debug)]
pub enum WorkerClientError {
    Spawn(String),
    Io(String),
    Timeout {
        id: String,
        timeout_ms: u64,
    },
    Exited(String),
    Protocol(String),
    Request {
        id: String,
        code: String,
        message: String,
        details: Option<Value>,
    },
    Cancelled(String),
}

impl WorkerClientError {
    fn can_restart(&self) -> bool {
        matches!(self, Self::Io(_) | Self::Exited(_))
    }
}

impl fmt::Display for WorkerClientError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn(message)
            | Self::Io(message)
            | Self::Exited(message)
            | Self::Protocol(message)
            | Self::Cancelled(message) => formatter.write_str(message),
            Self::Timeout { id, timeout_ms } => {
                write!(
                    formatter,
                    "worker request {id} が{timeout_ms}msでタイムアウトしました"
                )
            }
            Self::Request { code, message, .. } => {
                write!(formatter, "worker error {code}: {message}")
            }
        }
    }
}

struct WorkerProcess {
    child: Arc<Mutex<Child>>,
    stdin: ChildStdin,
    responses: Receiver<Result<String, String>>,
}

impl WorkerProcess {
    fn spawn(command: &WorkerCommand) -> Result<Self, WorkerClientError> {
        let mut process = Command::new(&command.program);
        process
            .args(&command.args)
            .current_dir(&command.working_directory)
            .env("LINGUA_MODEL_DIR", &command.model_directory)
            .env("LINGUA_CACHE_DIR", &command.cache_directory)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = process.spawn().map_err(|error| {
            WorkerClientError::Spawn(format!(
                "推論workerを起動できませんでした ({}): {error}",
                command.program.display()
            ))
        })?;
        let stdin = child.stdin.take().ok_or_else(|| {
            WorkerClientError::Spawn("推論workerのstdinを取得できませんでした".into())
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            WorkerClientError::Spawn("推論workerのstdoutを取得できませんでした".into())
        })?;
        let stderr = child.stderr.take().ok_or_else(|| {
            WorkerClientError::Spawn("推論workerのstderrを取得できませんでした".into())
        })?;
        let (sender, responses) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if sender
                    .send(line.map_err(|error| error.to_string()))
                    .is_err()
                {
                    break;
                }
            }
        });
        thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                eprintln!("[inference-worker] {line}");
            }
        });
        Ok(Self {
            child: Arc::new(Mutex::new(child)),
            stdin,
            responses,
        })
    }

    fn terminate(&mut self) {
        let mut child = self.child.lock().unwrap();
        let _ = child.kill();
        let _ = child.wait();
    }
}

impl Drop for WorkerProcess {
    fn drop(&mut self) {
        self.terminate();
    }
}

pub struct WorkerClient {
    command: WorkerCommand,
    process: Mutex<Option<WorkerProcess>>,
    active_child: Mutex<Option<Arc<Mutex<Child>>>>,
    next_id: AtomicU64,
    cancellation: AtomicU64,
    timeout: Duration,
}

impl WorkerClient {
    pub fn new(command: WorkerCommand, timeout: Duration) -> Self {
        Self {
            command,
            process: Mutex::new(None),
            active_child: Mutex::new(None),
            next_id: AtomicU64::new(1),
            cancellation: AtomicU64::new(0),
            timeout,
        }
    }

    pub fn ping(&self) -> Result<Value, WorkerClientError> {
        self.request("ping", json!({}))
    }

    pub fn probe(&self) -> Result<Value, WorkerClientError> {
        self.request("probe", json!({}))
    }

    pub fn request(&self, method: &str, params: Value) -> Result<Value, WorkerClientError> {
        let cancellation = self.cancellation.load(Ordering::SeqCst);
        let id = format!("rust-{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let mut process = self.process.lock().unwrap();
        let first = request_once(
            &self.command,
            &mut process,
            &id,
            method,
            params.clone(),
            self.timeout,
            &self.active_child,
        );
        if cancellation != self.cancellation.load(Ordering::SeqCst) {
            return Err(WorkerClientError::Cancelled(
                "worker requestはsession停止によりキャンセルされました".into(),
            ));
        }
        if first.as_ref().is_err_and(WorkerClientError::can_restart) {
            if let Some(mut child) = process.take() {
                child.terminate();
            }
            return request_once(
                &self.command,
                &mut process,
                &id,
                method,
                params,
                self.timeout,
                &self.active_child,
            );
        }
        if matches!(&first, Err(WorkerClientError::Timeout { .. })) {
            if let Some(mut child) = process.take() {
                child.terminate();
            }
        }
        first
    }

    pub fn cancel(&self) {
        self.cancellation.fetch_add(1, Ordering::SeqCst);
        if let Some(child) = self.active_child.lock().unwrap().as_ref() {
            let _ = child.lock().unwrap().kill();
        }
    }
}

impl Drop for WorkerClient {
    fn drop(&mut self) {
        if let Ok(process) = self.process.get_mut() {
            if let Some(mut child) = process.take() {
                child.terminate();
            }
        }
    }
}

fn request_once(
    command: &WorkerCommand,
    process: &mut Option<WorkerProcess>,
    id: &str,
    method: &str,
    params: Value,
    timeout: Duration,
    active_child: &Mutex<Option<Arc<Mutex<Child>>>>,
) -> Result<Value, WorkerClientError> {
    let needs_start = match process.as_mut() {
        Some(process) => process
            .child
            .lock()
            .unwrap()
            .try_wait()
            .map_err(|error| WorkerClientError::Io(error.to_string()))?
            .is_some(),
        None => true,
    };
    if needs_start {
        *process = Some(WorkerProcess::spawn(command)?);
    }
    let process = process.as_mut().unwrap();
    *active_child.lock().unwrap() = Some(process.child.clone());
    let request = json!({ "id": id, "method": method, "params": params });
    serde_json::to_writer(&mut process.stdin, &request)
        .map_err(|error| WorkerClientError::Io(error.to_string()))?;
    process
        .stdin
        .write_all(b"\n")
        .and_then(|_| process.stdin.flush())
        .map_err(|error| WorkerClientError::Io(error.to_string()))?;

    let line = match process.responses.recv_timeout(timeout) {
        Ok(Ok(line)) => line,
        Ok(Err(error)) => return Err(WorkerClientError::Io(error)),
        Err(RecvTimeoutError::Timeout) => {
            return Err(WorkerClientError::Timeout {
                id: id.into(),
                timeout_ms: timeout.as_millis() as u64,
            });
        }
        Err(RecvTimeoutError::Disconnected) => {
            return Err(WorkerClientError::Exited(
                "推論workerが応答前に終了しました".into(),
            ));
        }
    };
    parse_response(&line, id)
}

fn parse_response(line: &str, expected_id: &str) -> Result<Value, WorkerClientError> {
    let response: Value = serde_json::from_str(line).map_err(|error| {
        WorkerClientError::Protocol(format!("worker stdoutにJSON以外が出力されました: {error}"))
    })?;
    let id = response.get("id").and_then(Value::as_str).ok_or_else(|| {
        WorkerClientError::Protocol("worker responseに文字列idがありません".into())
    })?;
    if id != expected_id {
        return Err(WorkerClientError::Protocol(format!(
            "worker response idが一致しません: expected={expected_id}, actual={id}"
        )));
    }
    match response.get("ok").and_then(Value::as_bool) {
        Some(true) => response.get("result").cloned().ok_or_else(|| {
            WorkerClientError::Protocol("worker成功responseにresultがありません".into())
        }),
        Some(false) => {
            let error = response.get("error").cloned().unwrap_or(Value::Null);
            Err(WorkerClientError::Request {
                id: id.into(),
                code: error
                    .get("code")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown_error")
                    .into(),
                message: error
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("worker request failed")
                    .into(),
                details: error.get("details").cloned(),
            })
        }
        None => Err(WorkerClientError::Protocol(
            "worker responseにbool型okがありません".into(),
        )),
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    fn client(timeout_ms: u64) -> WorkerClient {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let script = root.join("tests").join("fixtures").join("fake-worker.ps1");
        WorkerClient::new(
            WorkerCommand::for_test(
                PathBuf::from("powershell.exe"),
                vec![
                    "-NoLogo".into(),
                    "-NoProfile".into(),
                    "-NonInteractive".into(),
                    "-File".into(),
                    script.to_string_lossy().into_owned(),
                ],
                root,
            ),
            Duration::from_millis(timeout_ms),
        )
    }

    #[test]
    fn fake_worker_ping_preserves_request_id() {
        let result = client(2_000).ping().unwrap();
        assert_eq!(result["status"], "ok");
    }

    #[test]
    fn fake_worker_structured_error_is_preserved() {
        let error = client(2_000).request("error", json!({})).unwrap_err();
        let WorkerClientError::Request { code, details, .. } = error else {
            panic!("expected structured worker error")
        };
        assert_eq!(code, "fake_error");
        assert_eq!(details.unwrap()["retryable"], false);
    }

    #[test]
    fn fake_worker_timeout_terminates_child_and_restarts() {
        let client = client(3_000);
        assert!(matches!(
            client.request("slow", json!({})),
            Err(WorkerClientError::Timeout { .. })
        ));
        assert_eq!(client.ping().unwrap()["status"], "ok");
    }

    #[test]
    fn fake_worker_rejects_mismatched_response_id() {
        assert!(matches!(
            client(2_000).request("bad_id", json!({})),
            Err(WorkerClientError::Protocol(_))
        ));
    }

    #[test]
    fn fake_worker_child_exit_is_restarted_on_next_request() {
        let client = client(2_000);
        assert!(client.request("exit", json!({})).is_err());
        assert_eq!(client.ping().unwrap()["status"], "ok");
    }

    #[test]
    fn fake_worker_inflight_request_is_killed_by_cancel() {
        let client = Arc::new(client(2_000));
        let requester = client.clone();
        let started = std::time::Instant::now();
        let request = thread::spawn(move || requester.request("slow", json!({})));
        thread::sleep(Duration::from_millis(100));
        client.cancel();

        assert!(request.join().unwrap().is_err());
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(client.ping().unwrap()["status"], "ok");
    }
}
