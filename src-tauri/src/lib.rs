mod audio_processing;
mod audio_session;
mod commands;
mod config;
mod domain;
mod engines;
mod hardware;
mod runtime;
mod worker_client;

use commands::{
    AppState, apply_overlay_window, apply_settings, get_app_snapshot, inject_demo_subtitle,
    list_audio_input_devices, list_audio_output_devices, run_benchmark, save_settings,
    set_overlay_state, shutdown, start_session, stop_session, toggle_overlay_lock,
    toggle_overlay_visibility, toggle_session,
};
use hardware::{build_capabilities, detect_hardware};
use tauri::Manager;
use tauri::{
    menu::{Menu, MenuItem},
    tray::TrayIconBuilder,
};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, ShortcutState};

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_window_state::Builder::default().build())
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, shortcut, event| {
                    if event.state != ShortcutState::Pressed {
                        return;
                    }
                    let modifiers = command_or_control() | Modifiers::SHIFT;
                    if shortcut.matches(modifiers, Code::KeyT) {
                        toggle_session(app);
                    } else if shortcut.matches(modifiers, Code::KeyL) {
                        toggle_overlay_lock(app);
                    } else if shortcut.matches(modifiers, Code::KeyH) {
                        toggle_overlay_visibility(app);
                    }
                })
                .build(),
        )
        .setup(|app| {
            let config_dir = app.path().app_config_dir()?;
            let cache_dir = app.path().app_cache_dir()?;
            let hardware = detect_hardware();
            let capabilities = build_capabilities(&hardware);
            app.manage(AppState::new(config_dir, cache_dir, hardware, capabilities));

            let _ = app.global_shortcut().register("CommandOrControl+Shift+T");
            let _ = app.global_shortcut().register("CommandOrControl+Shift+L");
            let _ = app.global_shortcut().register("CommandOrControl+Shift+H");

            let overlay = app.state::<AppState>().runtime.settings().overlay;
            apply_overlay_window(app.handle(), &overlay)
                .map_err(|error| format!("{}: {}", error.code, error.message))?;

            let show_item = MenuItem::with_id(app, "show", "設定を開く", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(app, "quit", "終了", true, None::<&str>)?;
            let tray_menu = Menu::with_items(app, &[&show_item, &quit_item])?;
            let mut tray = TrayIconBuilder::new()
                .menu(&tray_menu)
                .show_menu_on_left_click(true)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => {
                        if let Some(window) = app.get_webview_window("main") {
                            let _ = window.show();
                            let _ = window.set_focus();
                        }
                    }
                    "quit" => {
                        shutdown(app);
                        app.exit(0);
                    }
                    _ => {}
                });
            if let Some(icon) = app.default_window_icon() {
                tray = tray.icon(icon.clone());
            }
            tray.build(app)?;

            if let Some(main_window) = app.get_webview_window("main") {
                let app_handle = app.handle().clone();
                main_window.on_window_event(move |event| {
                    if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                        api.prevent_close();
                        commands::shutdown(&app_handle);
                        app_handle.exit(0);
                    }
                });
            }

            if let Some(overlay_window) = app.get_webview_window("overlay") {
                let app_handle = app.handle().clone();
                overlay_window.on_window_event(move |event| {
                    if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                        api.prevent_close();
                        commands::shutdown(&app_handle);
                        app_handle.exit(0);
                    }
                });
            }

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_app_snapshot,
            list_audio_input_devices,
            list_audio_output_devices,
            save_settings,
            apply_settings,
            start_session,
            stop_session,
            set_overlay_state,
            run_benchmark,
            inject_demo_subtitle,
        ])
        .run(tauri::generate_context!())
        .expect("failed to run Lingua Overlay");
}

#[cfg(target_os = "macos")]
fn command_or_control() -> Modifiers {
    Modifiers::SUPER
}

#[cfg(not(target_os = "macos"))]
fn command_or_control() -> Modifiers {
    Modifiers::CONTROL
}

#[cfg(test)]
mod config_tests {
    #[test]
    fn tauri_config_has_restrictive_csp() {
        let config: serde_json::Value =
            serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let csp = config["app"]["security"]["csp"].as_str().unwrap();
        assert!(csp.contains("default-src 'self'"));
        assert!(!csp.contains("default-src *"));
    }

    #[test]
    fn overlay_capability_is_minimal_and_allows_dragging() {
        let capability: serde_json::Value =
            serde_json::from_str(include_str!("../capabilities/overlay.json")).unwrap();
        let permissions = capability["permissions"].as_array().unwrap();
        assert!(permissions.iter().any(|item| item == "core:event:default"));
        assert!(
            permissions
                .iter()
                .any(|item| item == "core:window:allow-start-dragging")
        );
        assert!(!permissions.iter().any(|item| item == "core:default"));
    }
}
