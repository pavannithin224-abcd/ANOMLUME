// ANOMLUME desktop — spawns and supervises the bundled Python backend sidecar so the user
// never runs uvicorn by hand. The sidecar (PyInstaller ONEDIR) ships under resources/sidecar/.
use std::process::{Child, Command};
use std::sync::Mutex;
use tauri::{Manager, RunEvent};

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct Backend(Mutex<Option<Child>>);

#[tauri::command]
async fn api_proxy(method: String, path: String, body: Option<String>) -> Result<String, String> {
    let url = format!("http://127.0.0.1:8000{}", path);
    let client = reqwest::Client::new();
    let mut rb = if method.to_uppercase() == "POST" {
        client.post(&url)
    } else {
        client.get(&url)
    };
    if let Some(b) = body {
        rb = rb.header("Content-Type", "application/json").body(b);
    }
    let resp = rb.send().await.map_err(|e| e.to_string())?;
    let status = resp.status();
    let text = resp.text().await.map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(format!("{} {}", status.as_u16(), text));
    }
    Ok(text)
}

fn spawn_backend(app: &tauri::AppHandle) -> Option<Child> {
    let res = app.path().resource_dir().ok()?;
    // Bundled layout: <resources>/sidecar/anomlume-backend.exe  and  <resources>/sidecar/resources/
    let exe = res.join("sidecar").join("anomlume-backend.exe");
    let model_res = res.join("sidecar").join("resources");
    if !exe.exists() {
        eprintln!(
            "[anomlume] sidecar not found at {:?}; backend must be started manually",
            exe
        );
        return None;
    }
    let data = app.path().app_local_data_dir().ok()?;
    let _ = std::fs::create_dir_all(&data);

    let mut cmd = Command::new(&exe);
    cmd.env("ANOMLUME_RESOURCES", &model_res)
        .env("ANOMLUME_DATA", &data)
        .env("ANOMLUME_HOST", "127.0.0.1")
        .env("ANOMLUME_PORT", "8000");
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    match cmd.spawn() {
        Ok(child) => {
            eprintln!("[anomlume] backend sidecar started (pid {})", child.id());
            Some(child)
        }
        Err(e) => {
            eprintln!("[anomlume] failed to spawn backend: {e}");
            None
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_http::init())
        .invoke_handler(tauri::generate_handler![api_proxy])
        .setup(|app| {
            let child = spawn_backend(&app.handle());
            app.manage(Backend(Mutex::new(child)));
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while running tauri application");

    app.run(|app_handle, event| {
        if let RunEvent::ExitRequested { .. } = event {
            if let Some(state) = app_handle.try_state::<Backend>() {
                if let Ok(mut guard) = state.0.lock() {
                    if let Some(mut child) = guard.take() {
                        let _ = child.kill();
                        eprintln!("[anomlume] backend sidecar stopped");
                    }
                }
            }
        }
    });
}
