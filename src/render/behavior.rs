//! Configurable per-role pipeline toggles and per-style typesetting overrides.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::engine::classify::{RegionRole, RegionStyle};
use crate::render::{RenderStyle, fonts};

/// Pipeline actions enabled for one [`RegionRole`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RolePolicy {
    pub translate: bool,
    pub clean: bool,
    pub typeset: bool,
}

impl Default for RolePolicy {
    fn default() -> Self {
        Self {
            translate: true,
            clean: true,
            typeset: true,
        }
    }
}

/// Partial `config.toml` / API override for [`RolePolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RolePolicyOverride {
    pub translate: Option<bool>,
    pub clean: Option<bool>,
    pub typeset: Option<bool>,
}

/// Partial typesetting override for one [`RegionStyle`] or [`RegionRole`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StyleOverride {
    pub font: Option<String>,
    pub font_scale: Option<f32>,
    pub uppercase: Option<bool>,
    pub text_color: Option<[u8; 3]>,
    pub stroke_color: Option<[u8; 3]>,
    pub stroke_width: Option<f32>,
}

impl StyleOverride {
    /// Applies non-`None` fields onto `dst`.
    pub fn apply_to(&self, dst: &mut RenderStyle) {
        if let Some(ref f) = self.font
            && fonts::info(f).is_some()
        {
            dst.font.clone_from(f);
        }
        if let Some(s) = self.font_scale {
            dst.font_scale = (dst.font_scale * s).clamp(0.5, 2.0);
        }
        if let Some(u) = self.uppercase {
            dst.uppercase = u;
        }
        if let Some(c) = self.text_color {
            dst.text_color = Some(c);
        }
        if let Some(c) = self.stroke_color {
            dst.stroke_color = c;
        }
        if let Some(w) = self.stroke_width {
            dst.stroke_width = w.clamp(0.0, 0.3);
        }
    }
}

/// Configurable per-class pipeline and typesetting behavior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RegionBehavior {
    pub roles: BTreeMap<RegionRole, RolePolicy>,
    pub styles: BTreeMap<RegionStyle, StyleOverride>,
    pub role_styles: BTreeMap<RegionRole, StyleOverride>,
}

impl Default for RegionBehavior {
    fn default() -> Self {
        let mut roles = BTreeMap::new();
        for role in RegionRole::ALL {
            let policy = match role {
                RegionRole::Credit => RolePolicy {
                    translate: false,
                    clean: false,
                    typeset: false,
                },
                _ => RolePolicy::default(),
            };
            roles.insert(role, policy);
        }

        // Base style defaults derived from the 100-chapter Suwayomi manga/manhwa survey.
        let mut styles = BTreeMap::new();
        styles.insert(RegionStyle::Regular, StyleOverride::default());
        styles.insert(
            RegionStyle::Shout,
            StyleOverride {
                font_scale: Some(1.15),
                uppercase: Some(true),
                stroke_width: Some(0.09),
                ..StyleOverride::default()
            },
        );
        styles.insert(
            RegionStyle::Thought,
            StyleOverride {
                font: Some("comic-neue".to_owned()),
                font_scale: Some(0.92),
                ..StyleOverride::default()
            },
        );
        styles.insert(
            RegionStyle::Whisper,
            StyleOverride {
                font: Some("comic-neue".to_owned()),
                font_scale: Some(0.80),
                ..StyleOverride::default()
            },
        );
        styles.insert(
            RegionStyle::Narration,
            StyleOverride {
                font: Some("noto-sans".to_owned()),
                font_scale: Some(0.95),
                uppercase: Some(false),
                ..StyleOverride::default()
            },
        );
        styles.insert(
            RegionStyle::Handwritten,
            StyleOverride {
                font: Some("comic-neue".to_owned()),
                font_scale: Some(0.88),
                uppercase: Some(false),
                ..StyleOverride::default()
            },
        );
        styles.insert(
            RegionStyle::BrushSfx,
            StyleOverride {
                font_scale: Some(1.10),
                stroke_width: Some(0.12),
                ..StyleOverride::default()
            },
        );

        let mut role_styles = BTreeMap::new();
        role_styles.insert(
            RegionRole::SystemUi,
            StyleOverride {
                font: Some("noto-sans-bold".to_owned()),
                uppercase: Some(true),
                ..StyleOverride::default()
            },
        );

        Self {
            roles,
            styles,
            role_styles,
        }
    }
}

impl RegionBehavior {
    /// Returns the effective [`RolePolicy`] for `role`, honouring `skip_sfx_inpaint` when
    /// `sfx.clean` was not explicitly overridden to `false`/`true`? No: `skip_sfx_inpaint`
    /// gates unbubbled SFX cleaning when `sfx.clean` is true or as legacy fallback.
    #[must_use]
    pub fn policy_for(&self, role: Option<RegionRole>, skip_sfx_inpaint: bool) -> RolePolicy {
        let Some(role) = role else {
            return RolePolicy::default();
        };
        let mut policy = self.roles.get(&role).copied().unwrap_or_default();
        if role == RegionRole::Sfx && skip_sfx_inpaint {
            policy.clean = false;
        }
        policy
    }

    /// Resolves the effective [`RenderStyle`] for one region by layering role then style overrides
    /// over `base`.
    #[must_use]
    pub fn resolve_style(
        &self,
        base: &RenderStyle,
        role: Option<RegionRole>,
        style: Option<RegionStyle>,
    ) -> RenderStyle {
        let mut resolved = base.clone();
        if let Some(r) = role
            && let Some(ov) = self.role_styles.get(&r)
        {
            ov.apply_to(&mut resolved);
        }
        if let Some(s) = style
            && let Some(ov) = self.styles.get(&s)
        {
            ov.apply_to(&mut resolved);
        }
        resolved
    }

    /// Applies partial `config.toml` overrides onto `self`.
    pub fn apply_overrides(
        &mut self,
        roles: Option<&BTreeMap<RegionRole, RolePolicyOverride>>,
        styles: Option<&BTreeMap<RegionStyle, StyleOverride>>,
        role_styles: Option<&BTreeMap<RegionRole, StyleOverride>>,
    ) {
        if let Some(roles) = roles {
            for (&role, ov) in roles {
                let entry = self.roles.entry(role).or_default();
                if let Some(v) = ov.translate {
                    entry.translate = v;
                }
                if let Some(v) = ov.clean {
                    entry.clean = v;
                }
                if let Some(v) = ov.typeset {
                    entry.typeset = v;
                }
            }
        }
        if let Some(styles) = styles {
            for (&style, ov) in styles {
                self.styles.insert(style, ov.clone());
            }
        }
        if let Some(role_styles) = role_styles {
            for (&role, ov) in role_styles {
                self.role_styles.insert(role, ov.clone());
            }
        }
    }

    /// Stable string hashed into render cache keys.
    #[must_use]
    pub fn cache_key(&self) -> String {
        serde_json::to_string(self).expect("RegionBehavior always serialises")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_credit_policy_disables_all_pipeline_steps() {
        let b = RegionBehavior::default();
        assert_eq!(
            b.policy_for(Some(RegionRole::Credit), false),
            RolePolicy {
                translate: false,
                clean: false,
                typeset: false,
            }
        );
        assert_eq!(
            b.policy_for(Some(RegionRole::Dialogue), true),
            RolePolicy {
                translate: true,
                clean: true,
                typeset: true,
            }
        );
        assert!(!b.policy_for(Some(RegionRole::Sfx), true).clean);
        assert!(b.policy_for(Some(RegionRole::Sfx), false).clean);
    }

    #[test]
    fn resolve_style_layers_role_and_style_overrides() {
        let b = RegionBehavior::default();
        let base = RenderStyle::default();

        let shout = b.resolve_style(&base, Some(RegionRole::Dialogue), Some(RegionStyle::Shout));
        assert!(shout.font_scale > base.font_scale);
        assert!(shout.uppercase);

        let whisper = b.resolve_style(
            &base,
            Some(RegionRole::Dialogue),
            Some(RegionStyle::Whisper),
        );
        assert_eq!(whisper.font, "comic-neue");
        assert!(whisper.font_scale < base.font_scale);

        let sys = b.resolve_style(
            &base,
            Some(RegionRole::SystemUi),
            Some(RegionStyle::Regular),
        );
        assert_eq!(sys.font, "noto-sans-bold");
    }

    #[test]
    fn apply_overrides_updates_specific_role_fields() {
        let mut b = RegionBehavior::default();
        let mut roles = BTreeMap::new();
        roles.insert(
            RegionRole::Sfx,
            RolePolicyOverride {
                translate: Some(false),
                clean: None,
                typeset: Some(false),
            },
        );
        b.apply_overrides(Some(&roles), None, None);
        let p = b.policy_for(Some(RegionRole::Sfx), false);
        assert!(!p.translate);
        assert!(p.clean);
        assert!(!p.typeset);
    }
}
