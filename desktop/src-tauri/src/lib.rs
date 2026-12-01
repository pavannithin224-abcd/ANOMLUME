// Learn more about Tauri commands at https://tauri.app/develop/calling-rust/
#[tauri::command]
fn greet(name: &str) -> String {
    format!("Hello, {}! You've been greeted from Rust!", name)
}

/// Proxy an HTTP call to the local ANOMLUME backend from Rust (reqwest), so the webview never has to
/// deal with CORS/CSP/mixed-content. Only the fixed 127.0.0.1:8000 backend is reachable this way.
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

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_http::init())
        .invoke_handler(tauri::generate_handler![greet, api_proxy])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
