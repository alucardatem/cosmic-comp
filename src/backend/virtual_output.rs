// SPDX-License-Identifier: GPL-3.0-only

//! Software-only virtual outputs.
//!
//! Prototype gated behind `COSMIC_VIRTUAL_OUTPUT=<width>x<height>@<refresh_hz>`
//! (e.g. `COSMIC_VIRTUAL_OUTPUT=1920x1080@60`). When the variable is unset or
//! invalid, this module does nothing and the backends behave exactly as before.
//!
//! Supported backends: winit (nested/development) and KMS (real session). Both
//! share the same state and render core below; only output ownership, frame
//! scheduling callbacks and renderer acquisition differ per backend.
//!
//! Design notes (see `docs/virtual-output-design.md` in the outer project):
//! - The virtual output owns a plain `smithay::output::Output` with no DRM
//!   connector behind it, mirroring how `WINIT-0` already works.
//! - Frames are rendered offscreen into a persistent `GlesRenderbuffer` with the
//!   same `render::render_output` used by every backend, then discarded. Pending
//!   image-copy-capture (SHM) frames are served from that buffer in the same pass.
//! - Frame timing comes from a single-shot calloop `Timer` armed on demand
//!   (compositor `schedule_render` calls) and re-armed only while the previous
//!   frame produced damage. An idle compositor pays nothing: no busy loop.
//! - No persistence, no UI, no networking. Exactly one virtual output per backend.

use cosmic_comp_config::output::comp::TransientOutputKey;
use std::{
    cell::RefCell,
    sync::Mutex,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result};
use cosmic_comp_config::output::comp::OutputConfig;
use smithay::{
    backend::{
        allocator::{Fourcc, dmabuf::Dmabuf},
        renderer::{
            Bind, Blit, BufferType, ContextId, ExportMem, Frame as _, Offscreen, Renderer,
            RendererSuper, TextureFilter, buffer_dimensions, buffer_type,
            damage::{OutputDamageTracker, RenderOutputResult},
            element::RenderElement,
            gles::{GlesRenderbuffer, GlesTexture},
        },
    },
    desktop::layer_map_for_output,
    output::{Mode, Output, PhysicalProperties, Scale, Subpixel},
    reexports::{
        calloop::{
            LoopHandle, RegistrationToken,
            timer::{TimeoutAction, Timer},
        },
        wayland_protocols::wp::presentation_time::server::wp_presentation_feedback,
    },
    utils::{Physical, Rectangle, Size, Transform},
    wayland::{
        dmabuf::get_dmabuf,
        image_copy_capture::{CaptureFailureReason, Frame as ImageCopyFrame, SessionRef},
        presentation::Refresh,
    },
};
use tracing::{debug, error, info, warn};

use crate::{
    backend::{
        kms::KmsState,
        render,
        render::{
            CursorMode, ScreenFilterStorage,
            element::{AsGlowRenderer, CosmicElement},
        },
        winit::WinitState,
    },
    config::ScreenFilter,
    shell::{CosmicMappedRenderElement, WorkspaceRenderElement},
    state::{BackendData, Common, State},
    utils::prelude::OutputExt,
    wayland::handlers::image_copy_capture::{FrameHolder, SessionHolder, submit_buffer},
};

/// Marker stored in an `Output`'s user data to tell software-only outputs apart from
/// outputs backed by a real connector, without matching on names or make/model.
struct VirtualOutputMarker;

/// Whether this output is a software-only one created by this module.
pub fn is_virtual_output(output: &Output) -> bool {
    output.user_data().get::<VirtualOutputMarker>().is_some()
}

/// Environment variable gating the prototype. Unset/invalid => no virtual output.
pub const VIRTUAL_OUTPUT_ENV: &str = "COSMIC_VIRTUAL_OUTPUT";
/// Prefix for auto-allocated names (`Virtual-1`, `Virtual-2`, ...). Clients may
/// pass their own hint, the way `hyprctl output create headless <name>` does,
/// with the numbered scheme as fallback (wlroots compositors name theirs
/// `HEADLESS-N`).
const VIRTUAL_OUTPUT_PREFIX: &str = "Virtual";

/// Bounds for a requested mode, applied to every path that can ask for one.
pub const MIN_WIDTH: i32 = 320;
pub const MAX_WIDTH: i32 = 7680;
pub const MIN_HEIGHT: i32 = 200;
pub const MAX_HEIGHT: i32 = 4320;
pub const MIN_REFRESH_MHZ: i32 = 30_000;
pub const MAX_REFRESH_MHZ: i32 = 240_000;

/// The hint when it is free, otherwise the first unused `Virtual-N`.
///
/// The name is not cosmetic: `OutputsConfig` keys stored layout profiles by
/// connector name (`cosmic-comp-config/src/output/comp.rs`), so a virtual output
/// only gets its position back when its name is stable across sessions.
fn allocate_name(common: &Common, hint: Option<&str>) -> String {
    // Every head, not `shell.outputs()`: a disabled or mirrored output is dropped
    // from the workspace sets (`LockedBackend::apply_config_for_outputs`), so
    // checking there would hand out a name that another live `Output` already has -
    // and stored configuration is looked up by name.
    let taken = |name: &str| {
        common
            .output_configuration_state
            .outputs()
            .any(|output| output.name() == name)
    };
    if let Some(hint) = hint.filter(|hint| !hint.is_empty() && !taken(hint)) {
        return hint.to_string();
    }
    (1..)
        .map(|n| format!("{VIRTUAL_OUTPUT_PREFIX}-{n}"))
        .find(|name| !taken(name))
        .expect("an unused virtual output name")
}

/// Just right of the rightmost output, or the origin when there is none.
///
/// Only the runtime path needs this. At startup the compositor lays unknown
/// output sets out itself (`Config::read_outputs`) and overrides whatever we
/// pick, but an output created later through the protocol is never part of such
/// a pass, so its position is decided here.
pub(crate) fn position_right_of_existing(common: &Common) -> (i32, i32) {
    common
        .shell
        .read()
        .outputs()
        .map(|output| {
            // `geometry()` is the global rectangle, with scale and transform already
            // applied. Adding a mode's pixel width to a logical location instead
            // leaves a gap the pointer cannot cross on a scaled output, or an
            // overlap under a rotation.
            let geometry = output.geometry();
            (geometry.loc.x + geometry.size.w, geometry.loc.y)
        })
        .max_by_key(|(right, _)| *right)
        .unwrap_or((0, 0))
}

/// The entry owning `output`, if this backend created it.
pub(crate) fn find_virtual_output_mut<'a>(
    virtual_outputs: &'a mut [VirtualOutputState],
    output: &Output,
) -> Option<&'a mut VirtualOutputState> {
    virtual_outputs
        .iter_mut()
        .find(|virt| virt.output == *output)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtualMode {
    pub width: i32,
    pub height: i32,
    pub refresh_mhz: i32,
}

impl VirtualMode {
    /// A mode the compositor is willing to drive, or `None`. Shared by the
    /// environment variable and the protocol so a client cannot ask for something
    /// the env path rejects - a 1000 Hz output means a 1 ms render loop, and a
    /// 16384x16384 one asks for a gigabyte of offscreen buffer.
    pub fn new_checked(width: i32, height: i32, refresh_mhz: i32) -> Option<Self> {
        if !(MIN_WIDTH..=MAX_WIDTH).contains(&width)
            || !(MIN_HEIGHT..=MAX_HEIGHT).contains(&height)
            || !(MIN_REFRESH_MHZ..=MAX_REFRESH_MHZ).contains(&refresh_mhz)
        {
            return None;
        }
        Some(Self {
            width,
            height,
            refresh_mhz,
        })
    }

    pub fn interval(&self) -> Duration {
        Duration::from_secs_f64(1000.0 / self.refresh_mhz as f64)
    }
}

/// Parse `<width>x<height>[@<refresh_hz>]`, e.g. `1920x1080@60`. Refresh defaults to 60 Hz.
pub fn parse_virtual_output_spec(spec: &str) -> Option<VirtualMode> {
    let (dims, refresh_hz): (&str, i32) = match spec.trim().split_once('@') {
        Some((dims, refresh)) => (dims, refresh.trim().parse().ok()?),
        None => (spec.trim(), 60),
    };
    let (width, height) = dims.split_once('x')?;
    let width: i32 = width.trim().parse().ok()?;
    let height: i32 = height.trim().parse().ok()?;
    VirtualMode::new_checked(width, height, refresh_hz.checked_mul(1000)?)
}

/// Read and validate the prototype env var. `Ok(None)` means "feature disabled".
/// Every mode requested through `COSMIC_VIRTUAL_OUTPUT`, comma separated
/// (`1920x1080@60,1280x720`). Mutter takes a repeatable `--virtual-monitor` for
/// the same reason: one virtual output is the common case, but the code path for
/// several has to exist before a protocol can ask for them. Invalid entries are
/// warned about and skipped; an unset variable yields no outputs at all.
fn read_env_specs() -> Vec<VirtualMode> {
    let Ok(value) = std::env::var(VIRTUAL_OUTPUT_ENV) else {
        debug!("No {VIRTUAL_OUTPUT_ENV} set, skipping virtual outputs");
        return Vec::new();
    };
    value
        .split(',')
        .filter(|spec| !spec.trim().is_empty())
        .filter_map(|spec| match parse_virtual_output_spec(spec) {
            Some(mode) => Some(mode),
            None => {
                warn!(
                    "Ignoring invalid {VIRTUAL_OUTPUT_ENV} entry {spec:?}, expected <width>x<height>[@<refresh_hz>]"
                );
                None
            }
        })
        .collect()
}

/// What a client asked for when creating an output (ext-transient-output): who it is
/// (app id), which sink it is for (sink tag), a description and a scale.
#[derive(Debug, Clone, Default)]
pub struct VirtualIdentity {
    pub app_id: Option<String>,
    pub sink_tag: Option<String>,
    pub description: Option<String>,
    pub scale: Option<f64>,
}

/// Configuration key of a transient output (app id + sink tag), kept on the `Output` so
/// stored configuration can be found for it (see `CompOutputInfo`).
struct TransientKey(TransientOutputKey);

/// The app id + sink tag a client gave a transient output, when it gave both.
pub fn transient_key(output: &Output) -> Option<TransientOutputKey> {
    output.user_data().get::<TransientKey>().map(|k| k.0.clone())
}

pub struct VirtualOutputState {
    pub output: Output,
    damage_tracker: OutputDamageTracker,
    /// Own filter storage so night-light-style filters apply to the virtual
    /// output exactly like to physical ones; both backends propagate into it.
    screen_filter: ScreenFilterStorage,
    /// Persistent offscreen target, re-allocated on size/context change.
    /// Same pattern as screencopy `SessionUserData::offscreen`.
    framebuffer: Option<(ContextId<GlesTexture>, GlesRenderbuffer)>,
    timer_token: Option<RegistrationToken>,
    loop_handle: LoopHandle<'static, State>,
    interval: Duration,
}

// Manual `Debug`: `LoopHandle<State>` is not `Debug` because `State` is not.
impl std::fmt::Debug for VirtualOutputState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VirtualOutputState")
            .field("output", &self.output.name())
            .field("interval", &self.interval)
            .field("timer_armed", &self.timer_token.is_some())
            .finish()
    }
}

impl VirtualOutputState {
    /// Build and register a virtual output. Backend-agnostic: `Output` creation,
    /// mode setup, Wayland advertisement and workspace registration are identical
    /// everywhere. Only the position differs per backend (computed by the caller).
    pub fn create(
        common: &mut Common,
        name: String,
        position: (i32, i32),
        spec: VirtualMode,
        ident: Option<&VirtualIdentity>,
    ) -> Result<Self> {
        let ident = ident.cloned().unwrap_or_default();
        let scale = ident.scale.filter(|s| (0.5..=4.0).contains(s)).unwrap_or(1.0);
        let output = Output::new(
            name.clone(),
            PhysicalProperties {
                size: (0, 0).into(),
                subpixel: Subpixel::Unknown,
                make: "COSMIC".to_string(),
                model: ident.description.clone().unwrap_or_else(|| name.clone()),
                serial_number: "software".to_string(),
            },
        );
        let smithay_mode = Mode {
            size: (spec.width, spec.height).into(),
            refresh: spec.refresh_mhz,
        };
        output.add_mode(smithay_mode);
        output.set_preferred(smithay_mode);
        output.change_current_state(
            Some(smithay_mode),
            Some(Transform::Normal),
            Some(Scale::Fractional(scale)),
            Some(position.into()),
        );
        // `OutputConfig::default()` is enabled at scale 1.0, so the output joins
        // workspaces through the normal `apply_config_for_outputs` path.
        output.user_data().insert_if_missing(|| {
            RefCell::new(OutputConfig {
                mode: ((spec.width, spec.height), None),
                position: (position.0 as u32, position.1 as u32),
                scale,
                ..Default::default()
            })
        });

        output.user_data().insert_if_missing(|| VirtualOutputMarker);
        if let (Some(app_id), Some(sink_tag)) = (ident.app_id.clone(), ident.sink_tag.clone()) {
            output
                .user_data()
                .insert_if_missing(|| TransientKey(TransientOutputKey { app_id, sink_tag }));
        }

        let damage_tracker = OutputDamageTracker::from_output(&output);
        info!(
            "Creating virtual output {} ({}x{}@{}Hz at {:?})",
            name,
            spec.width,
            spec.height,
            spec.refresh_mhz / 1000,
            position,
        );

        common
            .output_configuration_state
            .add_heads(std::iter::once(&output));
        // `add_heads` only registers the head: the `wl_output` global is created by
        // `update()`, and without it no client can bind the output at all. The
        // startup path got away with it because unrelated events (config apply,
        // hotplug, winit resize) call `update()` for their own reasons; an output
        // created at runtime has no such event behind it.
        common.output_configuration_state.update();
        common.add_output(&output);
        layer_map_for_output(&output).arrange();

        Ok(Self {
            output,
            damage_tracker,
            screen_filter: ScreenFilterStorage::default(),
            framebuffer: None,
            timer_token: None,
            // `Common` already owns a `'static` handle; cloning it avoids tying
            // our timer to the `&mut EventLoop` borrow of backend init.
            loop_handle: common.event_loop_handle.clone(),
            interval: spec.interval(),
        })
    }

    /// Tear down: stop the frame timer, unadvertise the output and migrate its
    /// workspaces/windows through the normal removal path.
    pub fn destroy(self, common: &mut Common) {
        if let Some(token) = self.timer_token {
            self.loop_handle.remove(token);
        }
        info!("Destroying virtual output {}", self.output.name());
        common
            .output_configuration_state
            .remove_heads(std::iter::once(&self.output));
        // Symmetric to creation: `update()` withdraws the `wl_output` global.
        common.output_configuration_state.update();
        common.remove_output(&self.output);
        // `framebuffer` and `damage_tracker` drop here; no Wayland objects leak
        // because removal above withdraws the `wl_output` global and migrates content.
    }

    pub fn set_screen_filter(&mut self, filter: &ScreenFilter) {
        self.screen_filter.filter = filter.clone();
    }
}

/// What a capture session has not been sent yet.
///
/// The damage of a render belongs to the output, not to the sessions that happen
/// to be waiting for a frame at that moment. A session that has never received a
/// frame, or that had none pending when the screen changed, still needs those
/// pixels: answering it with the render's own damage hands it a success with an
/// untouched buffer. Physical outputs avoid this with a damage tracker per session
/// (`take_screencopy_frames` in the KMS backend); a virtual output already knows
/// the damage of every render, so it only has to remember it per session.
enum PendingCaptureDamage {
    Full,
    Rects(Vec<Rectangle<i32, Physical>>),
}

type CaptureDamageData = Mutex<PendingCaptureDamage>;

/// Past this many rectangles, a session's pending damage collapses to the whole
/// output: the copy is a full-buffer one anyway, so precision buys nothing.
const MAX_PENDING_DAMAGE_RECTS: usize = 32;

/// A new session starts with full damage: it has no pixels yet.
fn pending_capture_damage(session: &SessionRef) -> &CaptureDamageData {
    session
        .user_data()
        .insert_if_missing_threadsafe(|| Mutex::new(PendingCaptureDamage::Full));
    session.user_data().get::<CaptureDamageData>().unwrap()
}

/// Add one render's damage to every capture session of `output`, waiting or not.
///
/// `cursor_mode` is the mode that render used. A session that wants cursors cannot
/// trust the damage of a render drawn without them (a cursor move leaves none), so
/// it falls back to full damage.
fn accumulate_capture_damage(
    output: &Output,
    damage: &[Rectangle<i32, Physical>],
    cursor_mode: CursorMode,
) {
    for session in output.sessions() {
        let mut pending = pending_capture_damage(&session).lock().unwrap();
        let cursor_unknown = session.draw_cursor() && !matches!(cursor_mode, CursorMode::All);
        let overflow = match &mut *pending {
            PendingCaptureDamage::Full => false,
            PendingCaptureDamage::Rects(rects) => {
                rects.extend_from_slice(damage);
                rects.len() > MAX_PENDING_DAMAGE_RECTS
            }
        };
        if cursor_unknown || overflow {
            *pending = PendingCaptureDamage::Full;
        }
    }
}

/// Damage to report for `frame`, emptying its session's pending damage.
/// `None` means the client's buffer is already up to date.
fn take_capture_damage(
    session: &SessionRef,
    frame: &ImageCopyFrame,
    full: Rectangle<i32, Physical>,
    force_full: bool,
) -> Option<Vec<Rectangle<i32, Physical>>> {
    let pending = std::mem::replace(
        &mut *pending_capture_damage(session).lock().unwrap(),
        PendingCaptureDamage::Rects(Vec::new()),
    );
    // Client damage marks parts of its buffer as stale, e.g. a buffer from a pool
    // that last held an older frame. The copy covers the whole buffer anyway.
    if force_full || !frame.damage().is_empty() {
        return Some(vec![full]);
    }
    match pending {
        PendingCaptureDamage::Full => Some(vec![full]),
        PendingCaptureDamage::Rects(rects) if rects.is_empty() => None,
        PendingCaptureDamage::Rects(rects) => Some(rects),
    }
}

/// Render one virtual frame offscreen, serve pending SHM capture frames from it,
/// then discard it. Frame callbacks and presentation feedback still flow, so
/// clients throttle against the virtual refresh rate.
///
/// Returns whether the frame produced damage (caller re-arms the timer on `true`).
/// Generic over the renderer so both backends share this body: Smithay provides
/// blanket `Bind`/`Offscreen`/`ExportMem` impls for `MultiRenderer`, and the
/// element types have blanket `RenderElement` impls.
/// Render the virtual output and hand the result to whoever is capturing it.
///
/// The cursor is a per-session option in `ext-image-copy-capture-v1`, and a
/// software output composites it itself: sessions that ask for cursors and
/// sessions that do not therefore need different renders. The common case (all
/// sessions agreeing, or nobody capturing) costs exactly one pass.
fn render_virtual_frame<R>(
    renderer: &mut R,
    virt: &mut VirtualOutputState,
    common: &mut Common,
) -> Result<bool>
where
    R: AsGlowRenderer + Bind<GlesRenderbuffer> + Bind<Dmabuf> + Blit + ExportMem,
    R::TextureId: Send + Clone + 'static,
    <R as RendererSuper>::Error: Send + Sync + 'static,
    CosmicElement<R>: RenderElement<R>,
    CosmicMappedRenderElement<R>: RenderElement<R>,
    WorkspaceRenderElement<R>: RenderElement<R>,
{
    let (cursor_frames, plain_frames): (Vec<_>, Vec<_>) = virt
        .output
        .take_pending_frames()
        .into_iter()
        .partition(|(session, _)| session.draw_cursor());

    // Paint cursors in the first pass when only cursor-painting clients wait, so
    // the usual single-consumer case never renders twice.
    let cursors_first = plain_frames.is_empty() && !cursor_frames.is_empty();
    let (first_mode, first_frames, second_frames) = if cursors_first {
        (CursorMode::All, cursor_frames, plain_frames)
    } else {
        (CursorMode::None, plain_frames, cursor_frames)
    };

    let had_damage = render_virtual_pass(renderer, virt, common, first_mode, first_frames, true)?;

    if !second_frames.is_empty() {
        let second_mode = if cursors_first {
            CursorMode::None
        } else {
            CursorMode::All
        };
        render_virtual_pass(renderer, virt, common, second_mode, second_frames, false)?;
    }

    Ok(had_damage)
}

/// Render the output once and serve `frames` from that render.
///
/// `primary` marks the pass that owns the output's bookkeeping (frame callbacks,
/// presentation feedback, damage that drives the timer); a second pass for the
/// other cursor preference does none of that and redraws in full.
fn render_virtual_pass<R>(
    renderer: &mut R,
    virt: &mut VirtualOutputState,
    common: &mut Common,
    cursor_mode: CursorMode,
    frames: Vec<(SessionRef, ImageCopyFrame)>,
    primary: bool,
) -> Result<bool>
where
    R: AsGlowRenderer + Bind<GlesRenderbuffer> + Bind<Dmabuf> + Blit + ExportMem,
    R::TextureId: Send + Clone + 'static,
    <R as RendererSuper>::Error: Send + Sync + 'static,
    CosmicElement<R>: RenderElement<R>,
    CosmicMappedRenderElement<R>: RenderElement<R>,
    WorkspaceRenderElement<R>: RenderElement<R>,
{
    let output = virt.output.clone();

    // A disabled output keeps its `Output` object but loses its current mode, so a
    // frame still queued on the timer when the user runs `cosmic-randr disable`
    // would reach the damage tracker and fail with Smithay's `OutputNoMode`. That
    // is not an error: park instead.
    //
    // Pending capture frames cannot simply be left behind, though - a client whose
    // output is disabled mid-capture would wait forever - so they are failed here.
    //
    // Re-arming on enable comes from `schedule_render`, which the KMS arm of
    // `LockedBackend::apply_config_for_outputs` calls; the winit arm does not, so
    // there a re-enabled output waits for the next damage that reaches it.
    if !output.is_enabled() {
        // The frames were taken by the caller, so they are failed here rather
        // than drained from the output: a client capturing an output that gets
        // disabled mid-stream would otherwise wait forever.
        for (_session, frame) in frames {
            frame.fail(CaptureFailureReason::Stopped);
        }
        return Ok(false);
    }

    let mode = output
        .current_mode()
        .context("virtual output has no mode")?;
    let buffer_size = mode.size.to_logical(1).to_buffer(1, Transform::Normal);

    // Reuse one renderbuffer across frames; re-allocate on size/context change
    // (same pattern as screencopy sessions). Buffer age follows the same rule:
    // 0 on (re)allocation (full redraw), otherwise 1, because consecutive
    // renders into our own persistent buffer are exactly one frame apart.
    // A constant age of 0 would report full damage on *every* render and turn
    // the on-demand timer into a 60 Hz busy loop, so never do that.
    let context_id = renderer.glow_renderer().context_id();
    let reallocate = virt
        .framebuffer
        .as_ref()
        .is_none_or(|(id, rb)| *id != context_id || rb.size() != buffer_size);
    if reallocate {
        debug!("(Re)allocating virtual output framebuffer ({buffer_size:?})");
        let rb =
            Offscreen::<GlesRenderbuffer>::create_buffer(renderer, Fourcc::Abgr8888, buffer_size)?;
        virt.framebuffer = Some((context_id, rb));
    }
    let (_, rb) = virt.framebuffer.as_mut().unwrap();
    let mut fb = renderer.bind(rb).context("bind virtual framebuffer")?;

    let result = render::render_output(
        None,
        &mut *renderer,
        &mut fb,
        &mut virt.damage_tracker,
        if reallocate || !primary { 0 } else { 1 },
        &common.shell,
        common.clock.now(),
        &output,
        cursor_mode,
        &mut virt.screen_filter,
        &common.event_loop_handle,
    );
    let RenderOutputResult {
        damage,
        states,
        sync,
    } = result?;
    std::mem::drop(fb);

    // A second pass repeats the same content with the other cursor setting;
    // reporting frame callbacks or presentation feedback twice would lie to
    // clients about how often the output actually turned over. It still serves
    // its own frames below.
    let had_damage = primary && damage.is_some();
    if primary {
        common.send_frames(&output, None);
        common.update_primary_output(&output, &states);
        common.send_dmabuf_feedback(&output, &states, |_| None);
        if had_damage {
            let mut output_presentation_feedback = common
                .shell
                .read()
                .take_presentation_feedback(&output, &states);
            output_presentation_feedback.presented(
                common.clock.now(),
                output
                    .current_mode()
                    .map(|mode| {
                        Refresh::Fixed(Duration::from_secs_f64(1000.0 / mode.refresh as f64))
                    })
                    .unwrap_or(Refresh::Unknown),
                0,
                wp_presentation_feedback::Kind::Vsync,
            );
        }
        accumulate_capture_damage(&output, damage.map_or(&[], |v| v.as_slice()), cursor_mode);
    }
    std::mem::drop(states);

    // Serve pending image-copy-capture frames from the just-rendered offscreen
    // buffer. Both buffer types clients may bring are supported, the same way a
    // physical output supports them:
    //
    // - dmabuf: import the client's buffer and blit into it on the GPU. This is
    //   what every consumer that feeds PipeWire negotiates for - a screencast
    //   portal offers dmabuf formats first - so serving only SHM meant those
    //   clients found no common format and gave up before asking for a frame.
    // - SHM: copy the offscreen buffer out through `copy_framebuffer`.
    //
    // The output has a fixed size, so a mismatched client buffer is failed
    // outright (no constraint tracking needed).
    let transform = output.current_transform();
    let expected_size = mode.size.to_logical(1).to_buffer(1, Transform::Normal);
    let blit_rect = Rectangle::from_size(Size::from((expected_size.w, expected_size.h)));
    let full_damage = Rectangle::from_size(transform.transform_size(mode.size));
    for (session, frame) in frames {
        let buffer = frame.buffer();
        if buffer_dimensions(&buffer) != Some(expected_size) {
            frame.fail(CaptureFailureReason::BufferConstraints);
            continue;
        }

        // A second pass redraws in full, so its frames are full damage too.
        let frame_damage = take_capture_damage(&session, &frame, full_damage, !primary);

        let result = match buffer_type(&buffer) {
            Some(BufferType::Dma) => {
                let Ok(mut dmabuf) = get_dmabuf(&buffer).cloned() else {
                    warn!("Capture buffer claimed to be a dmabuf but is not");
                    frame.fail(CaptureFailureReason::Unknown);
                    continue;
                };
                let mut dst = match renderer.bind(&mut dmabuf) {
                    Ok(dst) => dst,
                    Err(err) => {
                        warn!(?err, "Failed to import a capture dmabuf");
                        frame.fail(CaptureFailureReason::Unknown);
                        continue;
                    }
                };
                let src = renderer.bind(rb).context("bind virtual capture source")?;
                if let Err(err) =
                    renderer.blit(&src, &mut dst, blit_rect, blit_rect, TextureFilter::Linear)
                {
                    warn!(?err, "Virtual output capture blit to dmabuf failed");
                    frame.fail(CaptureFailureReason::Unknown);
                    continue;
                }
                std::mem::drop(src);
                std::mem::drop(dst);
                submit_buffer(
                    frame,
                    &mut *renderer,
                    None,
                    transform,
                    frame_damage.as_deref(),
                    sync.clone(),
                    Vec::new(),
                )
            }
            Some(BufferType::Shm) => {
                // Re-bind our persistent renderbuffer as the copy source. The
                // copy is synchronous (memcpy before return), so no referenced
                // buffers need to be retained.
                let mut src = renderer.bind(rb).context("bind virtual capture source")?;
                submit_buffer(
                    frame,
                    &mut *renderer,
                    Some(&mut src),
                    transform,
                    frame_damage.as_deref(),
                    sync.clone(),
                    Vec::new(),
                )
            }
            other => {
                warn!(
                    ?other,
                    "Unsupported capture buffer type for a virtual output"
                );
                frame.fail(CaptureFailureReason::Unknown);
                continue;
            }
        };

        match result {
            Ok(Some(data)) => data.send_success_when_ready(
                transform,
                &common.event_loop_handle,
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or(Duration::ZERO),
            ),
            Ok(None) => {} // success already sent: this session's buffer is current
            Err(err) => warn!(?err, "Virtual output capture blit failed"),
        }
    }
    std::mem::drop(sync);
    // NOTE: `damage` (Option<&Vec>) is `Copy`, so an explicit drop would be a
    // no-op; NLL ends its borrow here since it is not used below.

    Ok(had_damage)
}

/// Arm a single-shot frame timer for this output if none is pending.
///
/// Every virtual output drives its own frame loop, the way each headless output in
/// wlroots owns its frame timer: there is no page flip to wake the compositor, so
/// the timer is the clock. The callback closes over the `Output` so it can find its
/// own entry again, which is what makes several virtual outputs possible.
pub fn schedule_virtual_output(virt: &mut VirtualOutputState) {
    if virt.timer_token.is_some() {
        return;
    }
    let output = virt.output.clone();
    let token = virt.loop_handle.insert_source(
        Timer::from_duration(virt.interval),
        move |_, _, state: &mut State| {
            // Single-shot source removes itself; clear the token first so the
            // render below may arm the next frame.
            match &mut state.backend {
                BackendData::Winit(winit) => {
                    if let Some(virt) = find_virtual_output_mut(&mut winit.virtual_outputs, &output)
                    {
                        virt.timer_token = None;
                    }
                }
                BackendData::Kms(kms) => {
                    if let Some(virt) = find_virtual_output_mut(&mut kms.virtual_outputs, &output) {
                        virt.timer_token = None;
                    }
                }
                _ => {}
            }

            let result = if matches!(state.backend, BackendData::Winit(_)) {
                state
                    .backend
                    .winit()
                    .render_virtual_output(&mut state.common, &output)
            } else if matches!(state.backend, BackendData::Kms(_)) {
                state
                    .backend
                    .kms()
                    .render_virtual_output(&mut state.common, &output)
            } else {
                Ok(())
            };
            if let Err(err) = result {
                error!(?err, "Failed to render virtual output frame.");
            }
            TimeoutAction::Drop
        },
    );
    match token {
        Ok(token) => virt.timer_token = Some(token),
        Err(err) => warn!(?err, "Failed to arm virtual output frame timer"),
    }
}

impl WinitState {
    /// Create the virtual output requested by `COSMIC_VIRTUAL_OUTPUT`, if any.
    /// Must be called after the winit backend (and its output) is initialized.
    pub fn maybe_create_virtual_output(&mut self, common: &mut Common) -> Result<()> {
        // Position each one right of the previous, starting beside the window.
        let anchor_loc = self.output.current_location();
        let mut x = anchor_loc.x + self.output.current_mode().map(|m| m.size.w).unwrap_or(800);
        for spec in read_env_specs() {
            self.create_virtual_output(common, spec, None, (x, anchor_loc.y), None)?;
            x += spec.width;
        }
        Ok(())
    }

    /// Create one virtual output and start its frame loop. Several may coexist,
    /// each with its own timer. Returns the new `Output` so a caller (today the env
    /// var, tomorrow a protocol request) can refer to it again.
    pub fn create_virtual_output(
        &mut self,
        common: &mut Common,
        spec: VirtualMode,
        name_hint: Option<&str>,
        position: (i32, i32),
        ident: Option<&VirtualIdentity>,
    ) -> Result<Output> {
        let name = allocate_name(common, name_hint);
        let virt = VirtualOutputState::create(common, name, position, spec, ident)?;
        let output = virt.output.clone();
        self.virtual_outputs.push(virt);
        // Kick the first frame; the timer chain sustains itself while damage flows.
        self.schedule_virtual_render(&output);
        Ok(output)
    }

    /// Tear down one virtual output. `false` when this backend does not own it.
    pub fn destroy_virtual_output(&mut self, common: &mut Common, output: &Output) -> bool {
        let Some(index) = self
            .virtual_outputs
            .iter()
            .position(|virt| virt.output == *output)
        else {
            return false;
        };
        self.virtual_outputs.remove(index).destroy(common);
        true
    }

    /// Tear down every virtual output (compositor shutdown).
    pub fn destroy_virtual_outputs(&mut self, common: &mut Common) {
        for virt in std::mem::take(&mut self.virtual_outputs) {
            virt.destroy(common);
        }
    }

    /// Arm a single-shot frame timer for `output` if none is pending. Cheap no-op
    /// for physical outputs and for outputs this backend does not own.
    pub fn schedule_virtual_render(&mut self, output: &Output) {
        if let Some(virt) = find_virtual_output_mut(&mut self.virtual_outputs, output) {
            schedule_virtual_output(virt);
        }
    }

    /// Render one frame of `output` via the winit `GlowRenderer`, then re-arm iff
    /// damaged.
    pub fn render_virtual_output(&mut self, common: &mut Common, output: &Output) -> Result<()> {
        // Disjoint field borrows: renderer from the backend, state from the list.
        let renderer = self.backend.renderer();
        let Some(virt) = find_virtual_output_mut(&mut self.virtual_outputs, output) else {
            return Ok(());
        };
        let result = render_virtual_frame(renderer, virt, common);

        // `WinitState::render_output` queries `buffer_age()` *before* `bind()`
        // (`winit.rs`), which is only correct while the winit EGL window surface
        // is still the current draw surface - upstream relies on the currency
        // left by the previous frame. Rendering a virtual output offscreen makes
        // the context current on a renderbuffer instead, so that query fails with
        // `EGL_BAD_SURFACE`, returns `None` and silently degrades the nested
        // window to a full repaint after every virtual frame.
        //
        // `Bind` is lazy for `GlesRenderer` (the target only calls
        // `make_current_with_surface` when a frame starts), so re-binding alone
        // changes nothing: an empty frame is started and finished instead, which
        // is what makes the window surface current again. Nothing is drawn and
        // nothing is submitted, so the window content is untouched.
        let window_size = self.backend.window_size();
        match self.backend.bind() {
            Ok((renderer, mut fb)) => {
                match renderer.render(&mut fb, window_size, Transform::Normal) {
                    Ok(frame) => {
                        if let Err(err) = frame.finish() {
                            warn!(
                                ?err,
                                "Failed to restore the winit surface after a virtual frame"
                            );
                        }
                    }
                    Err(err) => {
                        warn!(
                            ?err,
                            "Failed to restore the winit surface after a virtual frame"
                        )
                    }
                }
            }
            Err(err) => warn!(
                ?err,
                "Failed to bind the winit surface after a virtual frame"
            ),
        }

        if result? {
            self.schedule_virtual_render(output);
        } else {
            // Parked: DEBUG (not TRACE) because upstream pins tracing
            // `max_level_debug`, which statically compiles out `trace!` call sites.
            debug!("virtual output frame had no damage, timer parked");
        }
        Ok(())
    }
}

impl KmsState {
    /// Create the virtual output requested by `COSMIC_VIRTUAL_OUTPUT`, if any.
    /// Called at the end of KMS backend init.
    pub fn maybe_create_virtual_output(&mut self, common: &mut Common) -> Result<()> {
        // `Config::read_outputs` lays unknown output sets out itself and keeps
        // software outputs right of the physical ones, but at this point it has
        // already run for this session: DRM devices enumerate asynchronously, so a
        // later pass is what picks these up. Until then, place them side by side
        // rather than stacking every one at the origin on top of the panel.
        for spec in read_env_specs() {
            let position = position_right_of_existing(common);
            self.create_virtual_output(common, spec, None, position, None)?;
        }
        Ok(())
    }

    /// Create one virtual output and start its frame loop. See the winit twin.
    pub fn create_virtual_output(
        &mut self,
        common: &mut Common,
        spec: VirtualMode,
        name_hint: Option<&str>,
        position: (i32, i32),
        ident: Option<&VirtualIdentity>,
    ) -> Result<Output> {
        let name = allocate_name(common, name_hint);
        let virt = VirtualOutputState::create(common, name, position, spec, ident)?;
        let output = virt.output.clone();
        self.virtual_outputs.push(virt);
        self.schedule_virtual_render(&output);
        Ok(output)
    }

    /// Tear down one virtual output. `false` when this backend does not own it.
    pub fn destroy_virtual_output(&mut self, common: &mut Common, output: &Output) -> bool {
        let Some(index) = self
            .virtual_outputs
            .iter()
            .position(|virt| virt.output == *output)
        else {
            return false;
        };
        self.virtual_outputs.remove(index).destroy(common);
        true
    }

    /// Tear down every virtual output (compositor shutdown).
    pub fn destroy_virtual_outputs(&mut self, common: &mut Common) {
        for virt in std::mem::take(&mut self.virtual_outputs) {
            virt.destroy(common);
        }
    }

    /// Arm a single-shot frame timer for `output` if none is pending.
    pub fn schedule_virtual_render(&mut self, output: &Output) {
        if let Some(virt) = find_virtual_output_mut(&mut self.virtual_outputs, output) {
            schedule_virtual_output(virt);
        }
    }

    /// Render one frame of `output` (primary GPU, llvmpipe fallback), then re-arm
    /// iff damaged. Skips gracefully when no renderer exists yet (transient: KMS
    /// always grows DRM devices right after init).
    pub fn render_virtual_output(&mut self, common: &mut Common, output: &Output) -> Result<()> {
        if find_virtual_output_mut(&mut self.virtual_outputs, output).is_none() {
            return Ok(());
        }
        // Copy the node out first: the `RwLockReadGuard` temporary would otherwise
        // live until the end of the `if let`, blocking the `&mut self` below.
        let primary_node = *self.primary_node.read().unwrap();
        let had_damage = if let Some(node) = primary_node {
            let mut renderer = self
                .api
                .renderer(&node, &node, Fourcc::Abgr8888)
                .context("virtual output GPU renderer")?;
            // Disjoint borrows: `renderer` owns the `api` borrow, the list the slot.
            let virt = find_virtual_output_mut(&mut self.virtual_outputs, output)
                .context("no such virtual output")?;
            let had_damage = render_virtual_frame(&mut renderer, virt, common)?;
            std::mem::drop(renderer);
            had_damage
        } else if let Some(renderer) = self.software_renderer.as_mut() {
            let virt = find_virtual_output_mut(&mut self.virtual_outputs, output)
                .context("no such virtual output")?;
            render_virtual_frame(renderer, virt, common)?
        } else {
            warn!("No renderer available for virtual output frame, skipping");
            return Ok(());
        };

        if had_damage {
            self.schedule_virtual_render(output);
        } else {
            debug!("virtual output frame had no damage, timer parked");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_full_spec() {
        assert_eq!(
            parse_virtual_output_spec("1920x1080@60"),
            Some(VirtualMode {
                width: 1920,
                height: 1080,
                refresh_mhz: 60_000,
            })
        );
    }

    #[test]
    fn refresh_defaults_to_60() {
        assert_eq!(
            parse_virtual_output_spec("2560x1440"),
            Some(VirtualMode {
                width: 2560,
                height: 1440,
                refresh_mhz: 60_000,
            })
        );
    }

    #[test]
    fn rejects_garbage() {
        for spec in [
            "",
            "foo",
            "1920",
            "1920x",
            "x1080@60",
            "1920x1080@0",
            "1920x1080@1000",
            "0x0",
            "100x100@60",
            "1920x1080@-1",
            "1920x1080x60",
        ] {
            assert_eq!(parse_virtual_output_spec(spec), None, "{spec:?}");
        }
    }

    #[test]
    fn interval_math() {
        let mode = VirtualMode {
            width: 1920,
            height: 1080,
            refresh_mhz: 60_000,
        };
        let secs = mode.interval().as_secs_f64();
        assert!((secs - 1.0 / 60.0).abs() < 1e-9, "{secs}");
    }
}
