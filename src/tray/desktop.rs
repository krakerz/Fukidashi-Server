//! Desktop tray (tray-icon) pumped by a winit event loop (dedicated thread on Windows,
//! main thread on macOS).

use std::sync::{Arc, Mutex};

use tracing::warn;
use tray_icon::menu::{CheckMenuItem, Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, TrayIcon, TrayIconBuilder};
#[cfg(windows)]
use tray_icon::{MouseButton, MouseButtonState, TrayIconEvent};
use winit::application::ApplicationHandler;
use winit::event::{StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
#[cfg(target_os = "macos")]
use winit::platform::macos::{ActivationPolicy, EventLoopBuilderExtMacOS};
#[cfg(windows)]
use winit::platform::windows::EventLoopBuilderExtWindows;
use winit::window::WindowId;

use super::{Action, IconSize, REFRESH, Status, TrayContext, perform};

#[derive(Debug)]
enum UserEvent {
    #[cfg(target_os = "macos")]
    Ready(TrayContext),
    Menu(MenuEvent),
    #[cfg(windows)]
    Click,
    Status(Status),
    Shutdown,
}

/// Handle given to the server task on macOS so it can hand off [`TrayContext`] to the
/// main-thread event loop once listening, and stop the loop on shutdown or early failure.
#[cfg(target_os = "macos")]
#[derive(Clone)]
pub struct TraySlot(EventLoopProxy<UserEvent>);

#[cfg(target_os = "macos")]
impl TraySlot {
    /// Delivers the running server's context to the main-thread tray and starts status polling.
    pub fn ready(&self, ctx: TrayContext) {
        let jobs = Arc::clone(&ctx.jobs);
        let settings = Arc::clone(&ctx.settings);
        let shutdown = Arc::clone(&ctx.shutdown);
        let proxy = self.0.clone();
        if proxy.send_event(UserEvent::Ready(ctx)).is_err() {
            return;
        }
        tokio::spawn(async move {
            tokio::select! {
                () = refresh(jobs, settings, proxy.clone()) => {}
                () = shutdown.notified() => {
                    let _ = proxy.send_event(UserEvent::Shutdown);
                }
            }
        });
    }

    /// Asks the main-thread event loop to exit.
    pub fn shutdown(&self) {
        let _ = self.0.send_event(UserEvent::Shutdown);
    }
}

#[cfg(windows)]
pub(super) fn spawn(ctx: TrayContext) {
    let jobs = Arc::clone(&ctx.jobs);
    let settings = Arc::clone(&ctx.settings);
    let shutdown = Arc::clone(&ctx.shutdown);
    let (tx, rx) = tokio::sync::oneshot::channel();
    let spawned = std::thread::Builder::new()
        .name("tray".into())
        .spawn(move || {
            // The event loop, the icon and the menu items are !Send: they live on this thread.
            let event_loop = match EventLoop::<UserEvent>::with_user_event()
                .with_any_thread(true)
                .build()
            {
                Ok(event_loop) => event_loop,
                Err(e) => {
                    warn!(error = %e, "tray unavailable; running without it");
                    return;
                }
            };
            let proxy = event_loop.create_proxy();
            if tx.send(proxy.clone()).is_err() {
                return;
            }
            // The proxy is `Send` but not `Sync`; the handlers must be both.
            let menu_proxy = Mutex::new(proxy.clone());
            let click_proxy = Mutex::new(proxy);
            MenuEvent::set_event_handler(Some(Arc::new(move |e| {
                if let Ok(proxy) = menu_proxy.lock() {
                    let _ = proxy.send_event(UserEvent::Menu(e));
                }
            })));
            TrayIconEvent::set_event_handler(Some(move |e| {
                if let TrayIconEvent::Click {
                    button: MouseButton::Left,
                    button_state: MouseButtonState::Up,
                    ..
                } = e
                    && let Ok(proxy) = click_proxy.lock()
                {
                    let _ = proxy.send_event(UserEvent::Click);
                }
            }));
            let mut app = App::new(Some(ctx));
            if let Err(e) = event_loop.run_app(&mut app) {
                warn!(error = %e, "tray event loop failed");
            }
        });
    if let Err(e) = spawned {
        warn!(error = %e, "tray unavailable; running without it");
        return;
    }
    tokio::spawn(async move {
        let Ok(proxy) = rx.await else {
            return; // the thread gave up and already logged why
        };
        tokio::select! {
            () = refresh(jobs, settings, proxy.clone()) => {}
            () = shutdown.notified() => {
                let _ = proxy.send_event(UserEvent::Shutdown);
            }
        }
    });
}

/// Runs the macOS `NSStatusItem` tray on the main thread while `start_server` runs on `rt`.
/// Falls back to `fallback_serve` when no WindowServer/event loop is available.
///
/// # Errors
/// Returns the server task's error (or join failure).
#[cfg(target_os = "macos")]
pub fn run_main_thread(
    rt: &tokio::runtime::Runtime,
    fallback_serve: impl FnOnce() -> anyhow::Result<()>,
    start_server: impl FnOnce(TraySlot) -> tokio::task::JoinHandle<anyhow::Result<()>>,
) -> anyhow::Result<()> {
    let event_loop = match EventLoop::<UserEvent>::with_user_event()
        .with_activation_policy(ActivationPolicy::Accessory)
        .with_default_menu(false)
        .with_activate_ignoring_other_apps(false)
        .build()
    {
        Ok(event_loop) => event_loop,
        Err(e) => {
            warn!(error = %e, "tray unavailable; running without it");
            return fallback_serve();
        }
    };
    let proxy = event_loop.create_proxy();
    // The proxy is `Send` but not `Sync`; the handler must be both.
    let menu_proxy = Mutex::new(proxy.clone());
    MenuEvent::set_event_handler(Some(Arc::new(move |e| {
        if let Ok(proxy) = menu_proxy.lock() {
            let _ = proxy.send_event(UserEvent::Menu(e));
        }
    })));
    let server_handle = start_server(TraySlot(proxy));
    let mut app = App::new(None);
    if let Err(e) = event_loop.run_app(&mut app) {
        warn!(error = %e, "tray event loop failed");
    }
    rt.block_on(server_handle)?
}

/// Feeds the tray event loop the server state until it exits.
async fn refresh(
    jobs: Arc<crate::jobs::Jobs>,
    settings: Arc<crate::settings::Settings>,
    proxy: EventLoopProxy<UserEvent>,
) {
    let mut ticker = tokio::time::interval(REFRESH);
    loop {
        ticker.tick().await;
        let status = Status::read_async(&jobs, &settings).await;
        if proxy.send_event(UserEvent::Status(status)).is_err() {
            break;
        }
    }
}

/// Menu items and the icon, built once the event loop runs.
struct Ui {
    icon: TrayIcon,
    queue: MenuItem,
    pause: MenuItem,
    autostart: CheckMenuItem,
    update: MenuItem,
    restart: MenuItem,
    ids: Ids,
}

struct Ids {
    settings: MenuId,
    logs: MenuId,
    pause: MenuId,
    autostart: MenuId,
    update: MenuId,
    restart: MenuId,
    quit: MenuId,
}

impl Ids {
    fn action(&self, id: &MenuId, status: Option<&Status>) -> Option<Action> {
        if *id == self.settings {
            Some(Action::OpenSettings)
        } else if *id == self.logs {
            Some(Action::OpenLogs)
        } else if *id == self.pause {
            Some(Action::TogglePause)
        } else if *id == self.autostart {
            Some(Action::ToggleAutostart)
        } else if *id == self.update {
            status.and_then(|s| s.update_item().and_then(|(_, act)| act))
        } else if *id == self.restart {
            Some(Action::Restart)
        } else if *id == self.quit {
            Some(Action::Quit)
        } else {
            None
        }
    }
}

struct App {
    ctx: Option<TrayContext>,
    ui: Option<Ui>,
    shown: Option<Status>,
    event_loop_ready: bool,
}

impl App {
    fn new(ctx: Option<TrayContext>) -> Self {
        Self {
            ctx,
            ui: None,
            shown: None,
            event_loop_ready: false,
        }
    }

    fn try_build_ui(&mut self, event_loop: &ActiveEventLoop) {
        let Some(ctx) = self.ctx.as_ref() else {
            return;
        };
        let status = Status::read(&ctx.jobs, &ctx.settings);
        match Self::build(&status) {
            Ok(ui) => {
                self.ui = Some(ui);
                self.shown = Some(status);
            }
            Err(e) => {
                warn!(error = %e, "tray unavailable; running without it");
                event_loop.exit();
            }
        }
    }

    fn build(status: &Status) -> Result<Ui, Box<dyn std::error::Error>> {
        let queue = MenuItem::new(status.queue_line(), false, None);
        let pause = MenuItem::new(status.pause_label(), true, None);
        let settings = MenuItem::new("Open settings", true, None);
        let logs = MenuItem::new("Open log folder", true, None);
        let autostart = CheckMenuItem::new("Start with system", true, status.autostart, None);
        let (update_label, update_enabled) = status.update_item().map_or_else(
            || ("Updates (source build)".into(), false),
            |(l, a)| (l, a.is_some()),
        );
        let update = MenuItem::new(update_label, update_enabled, None);
        let (restart_label, restart_enabled) = status.restart_item();
        let restart = MenuItem::new(restart_label, restart_enabled, None);
        let quit = MenuItem::new("Quit", true, None);
        let menu = Menu::new();
        menu.append_items(&[
            &MenuItem::new(Status::version_line(), false, None),
            &MenuItem::new(status.device_line(), false, None),
            &queue,
            &PredefinedMenuItem::separator(),
            &settings,
            &logs,
            &pause,
            &autostart,
            &update,
            &PredefinedMenuItem::separator(),
            &restart,
            &quit,
        ])?;
        let icon = TrayIconBuilder::new()
            .with_menu(Box::new(menu))
            .with_menu_on_left_click(cfg!(target_os = "macos"))
            .with_tooltip(status.tooltip())
            .with_icon(icon_of(status)?)
            .build()?;
        let ids = Ids {
            settings: settings.id().clone(),
            logs: logs.id().clone(),
            pause: pause.id().clone(),
            autostart: autostart.id().clone(),
            update: update.id().clone(),
            restart: restart.id().clone(),
            quit: quit.id().clone(),
        };
        Ok(Ui {
            icon,
            queue,
            pause,
            autostart,
            update,
            restart,
            ids,
        })
    }

    fn show(&mut self, status: Status) {
        let Some(ui) = &self.ui else { return };
        if self.shown.as_ref() == Some(&status) {
            return;
        }
        ui.queue.set_text(status.queue_line());
        ui.pause.set_text(status.pause_label());
        ui.autostart.set_checked(status.autostart);
        let (update_label, update_enabled) = status.update_item().map_or_else(
            || ("Updates (source build)".into(), false),
            |(l, a)| (l, a.is_some()),
        );
        ui.update.set_text(update_label);
        ui.update.set_enabled(update_enabled);
        let (restart_label, restart_enabled) = status.restart_item();
        ui.restart.set_text(restart_label);
        ui.restart.set_enabled(restart_enabled);
        if let Err(e) = ui.icon.set_tooltip(Some(status.tooltip())) {
            warn!(error = %e, "cannot update the tray tooltip");
        }
        if self
            .shown
            .as_ref()
            .is_none_or(|s| s.paused != status.paused)
        {
            match icon_of(&status) {
                Ok(icon) => {
                    if let Err(e) = ui.icon.set_icon(Some(icon)) {
                        warn!(error = %e, "cannot update the tray icon");
                    }
                }
                Err(e) => warn!(error = %e, "cannot build the tray icon"),
            }
        }
        self.shown = Some(status);
    }
}

fn icon_of(status: &Status) -> Result<Icon, tray_icon::BadIcon> {
    let img = status.icon(IconSize::Small);
    let (width, height) = img.dimensions();
    Icon::from_rgba(img.as_raw().clone(), width, height)
}

impl ApplicationHandler<UserEvent> for App {
    fn new_events(&mut self, event_loop: &ActiveEventLoop, cause: StartCause) {
        if cause != StartCause::Init {
            return;
        }
        event_loop.set_control_flow(ControlFlow::Wait);
        self.event_loop_ready = true;
        if self.ctx.is_some() && self.ui.is_none() {
            self.try_build_ui(event_loop);
        }
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        self.event_loop_ready = true;
        if self.ctx.is_some() && self.ui.is_none() {
            self.try_build_ui(event_loop);
        }
    }

    fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, _: WindowEvent) {}

    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: UserEvent) {
        match event {
            #[cfg(target_os = "macos")]
            UserEvent::Ready(ctx) => {
                self.ctx = Some(ctx);
                if self.event_loop_ready && self.ui.is_none() {
                    self.try_build_ui(event_loop);
                }
            }
            UserEvent::Menu(e) => {
                let action = self
                    .ui
                    .as_ref()
                    .and_then(|ui| ui.ids.action(&e.id, self.shown.as_ref()));
                if let Some(action) = action
                    && let Some(ctx) = self.ctx.as_ref()
                {
                    perform(ctx, action);
                    let status = Status::read(&ctx.jobs, &ctx.settings);
                    self.show(status);
                }
            }
            #[cfg(windows)]
            UserEvent::Click => {
                if let Some(ctx) = self.ctx.as_ref() {
                    perform(ctx, Action::OpenSettings);
                }
            }
            UserEvent::Status(status) => self.show(status),
            UserEvent::Shutdown => {
                self.ui = None;
                event_loop.exit();
            }
        }
    }
}
