//! StatusNotifierItem tray (ksni, pure D-Bus) running on the server's runtime.

use ksni::menu::{CheckmarkItem, StandardItem};
use ksni::{Icon, MenuItem, ToolTip, Tray, TrayMethods};
use tracing::warn;

use super::{Action, IconSize, REFRESH, Status, TrayContext, perform};

struct FukidashiTray {
    ctx: TrayContext,
    status: Status,
}

impl FukidashiTray {
    fn item(label: String, enabled: bool, action: Option<Action>) -> MenuItem<Self> {
        StandardItem {
            label,
            enabled: enabled && action.is_some(),
            activate: Box::new(move |t: &mut Self| {
                if let Some(action) = action {
                    t.perform(action);
                }
            }),
            ..Default::default()
        }
        .into()
    }

    fn perform(&mut self, action: Action) {
        perform(&self.ctx, action);
        // Show the new state at once; the refresh loop would take up to REFRESH.
        self.status = Status::read(&self.ctx.jobs, &self.ctx.settings);
    }

    fn pixmap(&self, size: IconSize) -> Icon {
        let img = self.status.icon(size);
        let (width, height) = img.dimensions();
        // RGBA -> ARGB32, network byte order
        let data = img
            .pixels()
            .flat_map(|px| {
                let [r, g, b, a] = px.0;
                [a, r, g, b]
            })
            .collect();
        Icon {
            width: i32::try_from(width).expect("icon width fits i32"),
            height: i32::try_from(height).expect("icon height fits i32"),
            data,
        }
    }
}

impl Tray for FukidashiTray {
    fn id(&self) -> String {
        "fukidashi-server".into()
    }

    fn title(&self) -> String {
        "Fukidashi Server".into()
    }

    fn icon_pixmap(&self) -> Vec<Icon> {
        vec![self.pixmap(IconSize::Small), self.pixmap(IconSize::Large)]
    }

    fn tool_tip(&self) -> ToolTip {
        ToolTip {
            title: self.status.tooltip(),
            ..Default::default()
        }
    }

    fn activate(&mut self, _x: i32, _y: i32) {
        self.perform(Action::OpenSettings);
    }

    fn menu(&self) -> Vec<MenuItem<Self>> {
        let s = &self.status;
        let mut items = vec![
            Self::item(Status::version_line(), false, None),
            Self::item(s.device_line(), false, None),
            Self::item(s.queue_line(), false, None),
            MenuItem::Separator,
            Self::item("Open settings".into(), true, Some(Action::OpenSettings)),
            Self::item("Open log folder".into(), true, Some(Action::OpenLogs)),
            Self::item(s.pause_label().into(), true, Some(Action::TogglePause)),
            CheckmarkItem {
                label: "Start with system".into(),
                checked: s.autostart,
                activate: Box::new(|t: &mut Self| t.perform(Action::ToggleAutostart)),
                ..Default::default()
            }
            .into(),
        ];
        if let Some((label, action)) = s.update_item() {
            items.push(Self::item(label, action.is_some(), action));
        }
        items.push(MenuItem::Separator);
        let (restart_label, restart_enabled) = s.restart_item();
        items.push(Self::item(
            restart_label,
            restart_enabled,
            Some(Action::Restart),
        ));
        items.push(Self::item("Quit".into(), true, Some(Action::Quit)));
        items
    }
}

pub(super) async fn run(ctx: TrayContext) {
    let jobs = ctx.jobs.clone();
    let settings = ctx.settings.clone();
    let shutdown = ctx.shutdown.clone();
    let initial = Status::read_async(&jobs, &settings).await;
    let tray = FukidashiTray {
        status: initial.clone(),
        ctx,
    };
    // Assume a host: an autostarted tray waits for the bar to come up.
    let handle = match tray.assume_sni_available(true).spawn().await {
        Ok(handle) => handle,
        Err(e) => {
            warn!(error = %e, "tray unavailable; running without it");
            return;
        }
    };
    let mut ticker = tokio::time::interval(REFRESH);
    let mut last = initial;
    loop {
        tokio::select! {
            _ = ticker.tick() => {
                let status = Status::read_async(&jobs, &settings).await;
                if status != last {
                    if handle.update(|t| t.status = status.clone()).await.is_none() {
                        break;
                    }
                    last = status;
                }
            }
            () = shutdown.notified() => {
                handle.shutdown().await;
                break;
            }
        }
    }
}
