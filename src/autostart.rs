//! "Start with system": XDG autostart entry (Linux), HKCU Run key (Windows), LaunchAgent plist (macOS).

use std::path::Path;

use anyhow::Result;

/// Whether the system starts the server at login.
pub fn is_enabled() -> bool {
    imp::is_enabled()
}

/// Registers `fukidashi-tray` (or `fukidashi-server tray`) to start at login; `config` is passed as `--config`.
///
/// # Errors
/// The entry (or its icon) cannot be written.
pub fn enable(config: Option<&Path>) -> Result<()> {
    imp::enable(config)
}

/// Removes the autostart entry; a missing entry is fine.
///
/// # Errors
/// The entry exists but cannot be removed.
pub fn disable() -> Result<()> {
    imp::disable()
}

/// What the autostart entry runs.
#[cfg(any(target_os = "linux", windows, target_os = "macos"))]
#[derive(Debug, PartialEq, Eq)]
struct Launcher {
    program: std::path::PathBuf,
    /// `program` is `fukidashi-server`, which needs the `tray` subcommand.
    tray_subcommand: bool,
}

#[cfg(any(target_os = "linux", windows, target_os = "macos"))]
impl Launcher {
    /// The `fukidashi-tray` next to the running exe (no console window on Windows); else
    /// `fukidashi-server tray`, e.g. under `cargo run`. An AppImage is started as is.
    fn locate() -> Result<Self> {
        use anyhow::Context;

        let exe = std::env::current_exe().context("locating the running executable")?;
        Ok(Self::pick(
            &exe,
            std::env::var_os("APPIMAGE").map(Into::into),
        ))
    }

    fn pick(exe: &Path, appimage: Option<std::path::PathBuf>) -> Self {
        if let Some(program) = appimage {
            // The mount point changes per run.
            return Self {
                program,
                tray_subcommand: true,
            };
        }
        let sibling = exe.with_file_name(format!("fukidashi-tray{}", std::env::consts::EXE_SUFFIX));
        if sibling.is_file() {
            Self {
                program: sibling,
                tray_subcommand: false,
            }
        } else {
            Self {
                program: exe.to_path_buf(),
                tray_subcommand: true,
            }
        }
    }
}

#[cfg(all(test, any(target_os = "linux", windows, target_os = "macos")))]
mod launcher_tests {
    use super::*;

    #[test]
    fn prefers_the_tray_binary_next_to_the_exe() {
        let dir = tempfile::tempdir().unwrap();
        let tray = dir
            .path()
            .join(format!("fukidashi-tray{}", std::env::consts::EXE_SUFFIX));
        std::fs::write(&tray, b"").unwrap();
        let got = Launcher::pick(&dir.path().join("fukidashi-server"), None);
        assert_eq!(
            got,
            Launcher {
                program: tray,
                tray_subcommand: false
            }
        );
    }

    #[test]
    fn falls_back_to_the_server_subcommand() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("fukidashi-server");
        let got = Launcher::pick(&exe, None);
        assert_eq!(
            got,
            Launcher {
                program: exe,
                tray_subcommand: true
            }
        );
    }

    #[test]
    fn appimage_wins() {
        let dir = tempfile::tempdir().unwrap();
        let image = std::path::PathBuf::from("/x/Fukidashi.AppImage");
        let got = Launcher::pick(&dir.path().join("fukidashi-server"), Some(image.clone()));
        assert_eq!(
            got,
            Launcher {
                program: image,
                tray_subcommand: true
            }
        );
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use std::fs;
    use std::io::ErrorKind;
    use std::path::{Path, PathBuf};

    use anyhow::{Context, Result, anyhow};
    use directories::BaseDirs;

    use super::Launcher;

    const ICON: &[u8] = include_bytes!("../assets/icon-256.png");

    fn entry_path() -> Result<PathBuf> {
        let dirs = BaseDirs::new().ok_or_else(|| anyhow!("no home directory"))?;
        Ok(dirs.config_dir().join("autostart/fukidashi-server.desktop"))
    }

    fn icon_path() -> Result<PathBuf> {
        let dirs = BaseDirs::new().ok_or_else(|| anyhow!("no home directory"))?;
        Ok(dirs
            .data_local_dir()
            .join("icons/hicolor/256x256/apps/fukidashi-server.png"))
    }

    pub(super) fn is_enabled() -> bool {
        entry_path().is_ok_and(|p| p.is_file())
    }

    pub(super) fn enable(config: Option<&Path>) -> Result<()> {
        let launcher = super::Launcher::locate()?;
        write_file(&icon_path()?, ICON)?;
        write_file(&entry_path()?, desktop_entry(&launcher, config).as_bytes())
    }

    pub(super) fn disable() -> Result<()> {
        let path = entry_path()?;
        match fs::remove_file(&path) {
            Err(e) if e.kind() != ErrorKind::NotFound => {
                Err(e).with_context(|| format!("removing {}", path.display()))
            }
            _ => Ok(()),
        }
    }

    fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))
    }

    /// Quotes one `Exec` argument per the Desktop Entry spec (the `\` is escaped twice:
    /// once for the quoting rules, once for the string-value rules).
    fn quote(arg: &str) -> String {
        let mut out = String::from("\"");
        for c in arg.chars() {
            match c {
                '\\' => out.push_str("\\\\\\\\"),
                '"' | '`' | '$' => {
                    out.push('\\');
                    out.push(c);
                }
                '%' => out.push_str("%%"),
                _ => out.push(c),
            }
        }
        out.push('"');
        out
    }

    fn desktop_entry(launcher: &Launcher, config: Option<&Path>) -> String {
        let mut exec = quote(&launcher.program.to_string_lossy());
        if launcher.tray_subcommand {
            exec.push_str(" tray");
        }
        if let Some(config) = config {
            exec.push_str(" --config ");
            exec.push_str(&quote(&config.to_string_lossy()));
        }
        format!(
            "[Desktop Entry]\n\
             Type=Application\n\
             Name=Fukidashi Server\n\
             Comment=Manga OCR server\n\
             Exec={exec}\n\
             Icon=fukidashi-server\n\
             Terminal=false\n\
             X-GNOME-Autostart-enabled=true\n"
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn server(path: &str) -> Launcher {
            Launcher {
                program: PathBuf::from(path),
                tray_subcommand: true,
            }
        }

        #[test]
        fn tray_binary_needs_no_subcommand() {
            let launcher = Launcher {
                program: PathBuf::from("/usr/bin/fukidashi-tray"),
                tray_subcommand: false,
            };
            let entry = desktop_entry(&launcher, None);
            assert!(
                entry.contains("\nExec=\"/usr/bin/fukidashi-tray\"\n"),
                "{entry}"
            );
        }

        #[test]
        fn exec_line_is_quoted() {
            let entry = desktop_entry(&server("/opt/my $app/100%/fukidashi-server"), None);
            assert!(
                entry.contains("\nExec=\"/opt/my \\$app/100%%/fukidashi-server\" tray\n"),
                "{entry}"
            );
        }

        #[test]
        fn exec_line_carries_the_config() {
            let entry = desktop_entry(
                &server("/usr/bin/fukidashi-server"),
                Some(Path::new("/home/me/my config.toml")),
            );
            assert!(
                entry.contains(
                    "\nExec=\"/usr/bin/fukidashi-server\" tray --config \"/home/me/my config.toml\"\n"
                ),
                "{entry}"
            );
        }
    }
}

#[cfg(windows)]
mod imp {
    use std::io::ErrorKind;
    use std::path::Path;

    use anyhow::{Context, Result};
    use winreg::RegKey;
    use winreg::enums::{HKEY_CURRENT_USER, KEY_READ};

    const RUN_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
    const VALUE: &str = "Fukidashi Server";

    pub(super) fn is_enabled() -> bool {
        RegKey::predef(HKEY_CURRENT_USER)
            .open_subkey_with_flags(RUN_KEY, KEY_READ)
            .and_then(|key| key.get_value::<String, _>(VALUE))
            .is_ok()
    }

    pub(super) fn enable(config: Option<&Path>) -> Result<()> {
        let launcher = super::Launcher::locate()?;
        let mut command = format!("\"{}\"", launcher.program.display());
        if launcher.tray_subcommand {
            command.push_str(" tray");
        }
        if let Some(config) = config {
            command.push_str(&format!(" --config \"{}\"", config.display()));
        }
        let (key, _) = RegKey::predef(HKEY_CURRENT_USER)
            .create_subkey(RUN_KEY)
            .context("opening the Run registry key")?;
        key.set_value(VALUE, &command)
            .context("writing the Run registry value")
    }

    pub(super) fn disable() -> Result<()> {
        let (key, _) = RegKey::predef(HKEY_CURRENT_USER)
            .create_subkey(RUN_KEY)
            .context("opening the Run registry key")?;
        match key.delete_value(VALUE) {
            Err(e) if e.kind() != ErrorKind::NotFound => {
                Err(e).context("removing the Run registry value")
            }
            _ => Ok(()),
        }
    }
}

#[cfg(any(target_os = "macos", test))]
fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(c),
        }
    }
    out
}

#[cfg(any(target_os = "macos", test))]
fn render_plist(launcher: &Launcher, config: Option<&Path>) -> Result<String> {
    let program = launcher
        .program
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("the binary path is not valid UTF-8"))?;
    let mut args = vec![xml_escape(program)];
    if launcher.tray_subcommand {
        args.push("tray".to_owned());
    }
    if let Some(config) = config {
        let config = config
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("the config path is not valid UTF-8"))?;
        args.push("--config".to_owned());
        args.push(xml_escape(config));
    }
    let items = args
        .iter()
        .map(|arg| format!("        <string>{arg}</string>"))
        .collect::<Vec<_>>()
        .join("\n");
    Ok(format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n\
         <dict>\n\
         \x20   <key>Label</key>\n\
         \x20   <string>rie_zel.fukidashi-server</string>\n\
         \x20   <key>ProgramArguments</key>\n\
         \x20   <array>\n\
         {items}\n\
         \x20   </array>\n\
         \x20   <key>RunAtLoad</key>\n\
         \x20   <true/>\n\
         \x20   <key>ProcessType</key>\n\
         \x20   <string>Interactive</string>\n\
         </dict>\n\
         </plist>\n"
    ))
}

#[cfg(test)]
mod macos_plist_tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn renders_server_plist_with_escaped_config() {
        let launcher = Launcher {
            program: PathBuf::from("/Applications/Fukidashi Server/fukidashi-server"),
            tray_subcommand: true,
        };
        let plist = render_plist(
            &launcher,
            Some(Path::new("/Users/me/Library/A & B/config.toml")),
        )
        .unwrap();
        assert!(
            plist.contains("<string>rie_zel.fukidashi-server</string>"),
            "{plist}"
        );
        assert!(
            plist.contains(
                "<array>\n        <string>/Applications/Fukidashi Server/fukidashi-server</string>\n        <string>tray</string>\n        <string>--config</string>\n        <string>/Users/me/Library/A &amp; B/config.toml</string>\n    </array>"
            ),
            "{plist}"
        );
        assert!(
            plist.contains("<key>RunAtLoad</key>\n    <true/>"),
            "{plist}"
        );
        assert!(
            plist.contains("<key>ProcessType</key>\n    <string>Interactive</string>"),
            "{plist}"
        );
    }

    #[test]
    fn renders_tray_binary_plist_without_subcommand() {
        let launcher = Launcher {
            program: PathBuf::from("/usr/local/bin/fukidashi-tray"),
            tray_subcommand: false,
        };
        let plist = render_plist(&launcher, None).unwrap();
        assert!(
            plist.contains(
                "<array>\n        <string>/usr/local/bin/fukidashi-tray</string>\n    </array>"
            ),
            "{plist}"
        );
        assert!(!plist.contains("<string>tray</string>"), "{plist}");
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use std::fs;
    use std::io::ErrorKind;
    use std::path::{Path, PathBuf};

    use anyhow::{Context, Result, anyhow};
    use directories::BaseDirs;

    use super::{Launcher, render_plist};

    fn plist_path() -> Result<PathBuf> {
        let dirs = BaseDirs::new().ok_or_else(|| anyhow!("no home directory"))?;
        Ok(dirs
            .home_dir()
            .join("Library/LaunchAgents/rie_zel.fukidashi-server.plist"))
    }

    pub(super) fn is_enabled() -> bool {
        plist_path().is_ok_and(|p| p.is_file())
    }

    pub(super) fn enable(config: Option<&Path>) -> Result<()> {
        let launcher = Launcher::locate()?;
        let path = plist_path()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        let content = render_plist(&launcher, config)?;
        fs::write(&path, content).with_context(|| format!("writing {}", path.display()))
    }

    pub(super) fn disable() -> Result<()> {
        let path = plist_path()?;
        match fs::remove_file(&path) {
            Err(e) if e.kind() != ErrorKind::NotFound => {
                Err(e).with_context(|| format!("removing {}", path.display()))
            }
            _ => Ok(()),
        }
    }
}

#[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
mod imp {
    use std::path::Path;

    use anyhow::Result;

    pub(super) fn is_enabled() -> bool {
        false
    }

    pub(super) fn enable(_config: Option<&Path>) -> Result<()> {
        anyhow::bail!("start with system is not supported on this platform yet")
    }

    pub(super) fn disable() -> Result<()> {
        Ok(())
    }
}
