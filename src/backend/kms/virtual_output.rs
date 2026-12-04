// SPDX-License-Identifier: GPL-3.0-only

use std::{
    cell::RefCell,
    fmt,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use calloop::{
    LoopHandle, RegistrationToken,
    channel::{Event, Sender, channel},
    timer::{TimeoutAction, Timer},
};
use cosmic_comp_config::output::comp::{AdaptiveSync, OutputConfig, OutputState};
use smithay::{
    backend::{
        allocator::Fourcc,
        drm::{DrmNode, VrrSupport},
        renderer::{
            ContextId, Offscreen, Renderer,
            damage::{OutputDamageTracker, RenderOutputResult},
            element::RenderElement,
            gles::{GlesRenderbuffer, GlesTexture},
        },
        session::Session,
    },
    output::{Mode as OutputMode, Output, PhysicalProperties, Scale, Subpixel},
    reexports::wayland_protocols::wp::presentation_time::server::wp_presentation_feedback,
    utils::{Point, Transform},
    wayland::presentation::Refresh,
};
use smithay::{
    backend::renderer::{buffer_dimensions, damage::Error as DTError},
    utils::Rectangle,
    wayland::{
        dmabuf::get_dmabuf,
        image_copy_capture::CaptureFailureReason,
    },
};
use tracing::{error, info, warn};

use crate::{
    backend::render::{
        self, CursorMode, ScreenFilterStorage,
        element::{AsGlowRenderer, CosmicElement},
    },
    config::{CompOutputConfig, ScreenFilter},
    dbus::virtual_output::VirtualOutputRequest,
    shell::{CosmicMappedRenderElement, WorkspaceRenderElement},
    state::{BackendData, Common, State},
    utils::prelude::{OutputExt, SeatExt},
    wayland::{
        handlers::image_copy_capture::{FrameHolder, PendingImageCopyData, SessionData},
        protocols::output_power::{OutputPowerHandler, OutputPowerState},
    },
};

const DEFAULT_WIDTH: u32 = 1920;
const DEFAULT_HEIGHT: u32 = 1080;
const DEFAULT_REFRESH_MHZ: u32 = 60_000;
const MIN_DIMENSION: u32 = 64;
const MAX_DIMENSION: u32 = 16_384;
const MIN_REFRESH_MHZ: u32 = 1_000;
const MAX_REFRESH_MHZ: u32 = 1_000_000;

const STANDARD_MODES: &[(i32, i32, i32)] = &[
    (1280, 720, 60_000),
    (1920, 1080, 60_000),
    (1920, 1200, 60_000),
    (2560, 1440, 60_000),
    (2560, 1600, 60_000),
    (3840, 2160, 60_000),
];

pub struct VirtualOutput {
    pub output: Output,
    damage_tracker: OutputDamageTracker,
    screen_filter_state: ScreenFilterStorage,
    offscreen: Option<(ContextId<GlesTexture>, GlesRenderbuffer)>,
    loop_handle: LoopHandle<'static, State>,
    render_timer: Option<RegistrationToken>,
    last_render: Option<Instant>,
    dirty: bool,
    frame_seq: usize,
    dpms: bool,
    enabled: bool,
    /// Dmabuf feedback for surfaces shown on this output: "render on the primary GPU".
    /// Without it, clients keep the feedback of the output they were on before, which
    /// on a multi-GPU system (e.g. DisplayLink/evdi next to the iGPU) can point at a
    /// device that cannot allocate their buffers (EGL BAD_ALLOC in cosmic-panel).
    feedback: Option<crate::state::SurfaceDmabufFeedback>,
}

impl fmt::Debug for VirtualOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VirtualOutput")
            .field("output", &self.output.name())
            .field("dpms", &self.dpms)
            .field("enabled", &self.enabled)
            .field("dirty", &self.dirty)
            .finish()
    }
}

impl Drop for VirtualOutput {
    fn drop(&mut self) {
        if let Some(token) = self.render_timer.take() {
            self.loop_handle.remove(token);
        }
    }
}

impl VirtualOutput {
    pub fn new(
        name: String,
        width: u32,
        height: u32,
        refresh_mhz: u32,
        position: (u32, u32),
        screen_filter: ScreenFilter,
        loop_handle: LoopHandle<'static, State>,
    ) -> Result<Self> {
        let (width, height, refresh_mhz) = validate_mode(width, height, refresh_mhz)?;

        let model = format!(
            "Virtual {}x{}@{}Hz",
            width,
            height,
            (refresh_mhz + 500) / 1000
        );
        let output = Output::new(
            name.clone(),
            PhysicalProperties {
                size: (0, 0).into(),
                subpixel: Subpixel::Unknown,
                make: "COSMIC".to_string(),
                model,
                serial_number: name,
            },
        );

        let preferred = OutputMode {
            size: (width as i32, height as i32).into(),
            refresh: refresh_mhz as i32,
        };
        output.add_mode(preferred);
        for &(w, h, r) in STANDARD_MODES {
            let mode = OutputMode {
                size: (w, h).into(),
                refresh: r,
            };
            if mode != preferred {
                output.add_mode(mode);
            }
        }
        output.set_preferred(preferred);
        output.change_current_state(
            Some(preferred),
            Some(Transform::Normal),
            Some(Scale::Fractional(1.0)),
            Some(Point::from((position.0 as i32, position.1 as i32))),
        );

        output.user_data().insert_if_missing(|| {
            RefCell::new(OutputConfig {
                mode: ((width as i32, height as i32), Some(refresh_mhz)),
                position,
                scale: 1.0,
                vrr: AdaptiveSync::Disabled,
                enabled: OutputState::Enabled,
                ..Default::default()
            })
        });
        output.set_adaptive_sync_support(Some(VrrSupport::NotSupported));
        output.set_adaptive_sync(AdaptiveSync::Disabled);

        let damage_tracker = OutputDamageTracker::from_output(&output);
        Ok(Self {
            output,
            damage_tracker,
            screen_filter_state: ScreenFilterStorage {
                filter: screen_filter,
                state: None,
            },
            offscreen: None,
            loop_handle,
            render_timer: None,
            last_render: None,
            dirty: false,
            frame_seq: 0,
            dpms: true,
            enabled: true,
            feedback: None,
        })
    }

    pub fn get_dpms(&self) -> bool {
        self.dpms
    }

    pub fn set_dpms(&mut self, on: bool) {
        if self.dpms == on {
            return;
        }
        self.dpms = on;
        if on {
            self.schedule_render();
        } else {
            self.pause();
        }
    }

    pub fn set_screen_filter(&mut self, filter: ScreenFilter) {
        self.screen_filter_state.filter = filter;
        self.schedule_render();
    }

    pub fn pause(&mut self) {
        if let Some(token) = self.render_timer.take() {
            self.loop_handle.remove(token);
        }
    }

    pub fn resume(&mut self) {
        if self.enabled && self.dpms {
            self.schedule_render();
        }
    }

    pub fn apply_config(&mut self, test_only: bool) -> Result<()> {
        let output_config = CompOutputConfig(self.output.config());
        let mode = output_config.output_mode();
        let enabled = output_config.0.enabled != OutputState::Disabled;
        if mode.size.w < MIN_DIMENSION as i32
            || mode.size.h < MIN_DIMENSION as i32
            || mode.size.w > MAX_DIMENSION as i32
            || mode.size.h > MAX_DIMENSION as i32
        {
            bail!(
                "Invalid virtual output resolution {}x{}",
                mode.size.w,
                mode.size.h
            );
        }
        drop(output_config);

        if test_only {
            return Ok(());
        }

        // Ensure custom modes requested via output_configuration exist on the wl_output.
        if !self.output.modes().contains(&mode) {
            self.output.add_mode(mode);
        }
        self.output.set_adaptive_sync(AdaptiveSync::Disabled);

        let was_enabled = self.enabled;
        self.enabled = enabled;
        if !enabled {
            self.pause();
        } else if !was_enabled || self.offscreen.is_none() {
            self.schedule_render();
        }

        Ok(())
    }

    fn frame_interval(&self) -> Duration {
        let refresh_mhz = self
            .output
            .current_mode()
            .map(|m| m.refresh.max(MIN_REFRESH_MHZ as i32) as f64)
            .unwrap_or(DEFAULT_REFRESH_MHZ as f64);
        Duration::from_secs_f64(1_000.0 / refresh_mhz)
    }

    pub fn schedule_render(&mut self) {
        if !self.enabled || !self.dpms {
            return;
        }
        self.dirty = true;
        if self.render_timer.is_some() {
            return;
        }

        let interval = self.frame_interval();
        let delay = match self.last_render {
            Some(last) => interval.saturating_sub(last.elapsed()),
            None => Duration::ZERO,
        };
        let timer = if delay.is_zero() {
            Timer::immediate()
        } else {
            Timer::from_duration(delay)
        };

        let name = self.output.name();
        match self.loop_handle.insert_source(timer, move |_, _, state| {
            state.render_virtual_output(&name);
            TimeoutAction::Drop
        }) {
            Ok(token) => self.render_timer = Some(token),
            Err(err) => error!(?err, "Failed to schedule virtual output render timer"),
        }
    }

    fn render_with_renderer<R>(
        &mut self,
        gpu: Option<&DrmNode>,
        renderer: &mut R,
        common: &mut Common,
    ) -> Result<()>
    where
        R: AsGlowRenderer,
        R::TextureId: Send + Clone + 'static,
        CosmicElement<R>: RenderElement<R>,
        CosmicMappedRenderElement<R>: RenderElement<R>,
        WorkspaceRenderElement<R>: RenderElement<R>,
    {
        if !self.enabled || !self.dpms {
            return Ok(());
        }

        let Some(mode) = self.output.current_mode() else {
            return Ok(());
        };
        let buffer_size = mode.size.to_logical(1).to_buffer(1, Transform::Normal);
        if buffer_size.w <= 0 || buffer_size.h <= 0 {
            return Ok(());
        }

        let render_source = self
            .output
            .mirroring()
            .unwrap_or_else(|| self.output.clone());

        let ctx_id = renderer.glow_renderer().context_id();
        let mut age = 1usize;
        self.offscreen
            .take_if(|(id, rb)| *id != ctx_id || rb.size() != buffer_size);
        if self.offscreen.is_none() {
            let rb = Offscreen::<GlesRenderbuffer>::create_buffer(
                renderer,
                Fourcc::Abgr8888,
                buffer_size,
            )
            .map_err(|err| anyhow!("Failed to create virtual offscreen buffer: {err:?}"))?;
            self.offscreen = Some((ctx_id, rb));
            age = 0;
        }

        let (_, rb) = self.offscreen.as_mut().unwrap();
        let mut fb = renderer
            .bind(rb)
            .map_err(|err| anyhow!("Failed to bind virtual offscreen buffer: {err:?}"))?;

        let result = match render::render_output(
            gpu,
            renderer,
            &mut fb,
            &mut self.damage_tracker,
            age,
            &common.shell,
            common.clock.now(),
            &render_source,
            CursorMode::All,
            &mut self.screen_filter_state,
            &common.event_loop_handle,
        ) {
            Ok(RenderOutputResult { damage, states, .. }) => {
                drop(fb);
                self.frame_seq = self.frame_seq.wrapping_add(1);
                if render_source == self.output {
                    common.send_frames(&self.output, Some(self.frame_seq));
                    common.update_primary_output(&self.output, &states);
                    let feedback = self.feedback.clone();
                    common.send_dmabuf_feedback(&self.output, &states, |_| feedback.clone());
                    if damage.is_some() {
                        let mut feedback = common
                            .shell
                            .read()
                            .take_presentation_feedback(&self.output, &states);
                        feedback.presented(
                            common.clock.now(),
                            Refresh::Fixed(self.frame_interval()),
                            0,
                            wp_presentation_feedback::Kind::empty(),
                        );
                    }
                }
                Ok(())
            }
            Err(err) => {
                drop(fb);
                self.offscreen = None;
                Err(anyhow!("Virtual output rendering failed: {err:?}"))
            }
        };
        if result.is_ok() {
            self.fulfil_captures(gpu, renderer, common);
        }
        result
    }

    /// Hand this output's picture to capture clients (ext-image-copy-capture), which is
    /// how a viewer such as xr-desktop shows a virtual output: real outputs do this as
    /// part of their KMS render, a virtual one has no other way to be seen. Only dmabuf
    /// buffers are filled (GPU to GPU, no copy through memory); shm captures are refused.
    fn fulfil_captures<R>(&mut self, gpu: Option<&DrmNode>, renderer: &mut R, common: &mut Common)
    where
        R: AsGlowRenderer,
        R::TextureId: Send + Clone + 'static,
        CosmicElement<R>: RenderElement<R>,
        CosmicMappedRenderElement<R>: RenderElement<R>,
        WorkspaceRenderElement<R>: RenderElement<R>,
    {
        let frames = self.output.take_pending_frames();
        if frames.is_empty() {
            return;
        }
        let render_source = self
            .output
            .mirroring()
            .unwrap_or_else(|| self.output.clone());
        let mode_size = self
            .output
            .current_mode()
            .map(|m| m.size.to_logical(1).to_buffer(1, Transform::Normal));
        for (session, frame) in frames {
            let buffer = frame.buffer();
            let size = buffer_dimensions(&buffer);
            if size.is_none() || size != mode_size {
                frame.fail(CaptureFailureReason::BufferConstraints);
                continue;
            }
            let Ok(dmabuf) = get_dmabuf(&buffer) else {
                frame.fail(CaptureFailureReason::BufferConstraints);
                continue;
            };
            let Some(data) = session.user_data().get::<SessionData>() else {
                frame.fail(CaptureFailureReason::Unknown);
                continue;
            };
            let cursor = if session.draw_cursor() {
                CursorMode::All
            } else {
                CursorMode::None
            };
            let mut dmabuf = dmabuf.clone();
            let mut data = data.lock().unwrap();
            let sync = {
                let mut fb = match renderer.bind(&mut dmabuf) {
                    Ok(fb) => fb,
                    Err(err) => {
                        warn!(?err, "Failed to bind capture buffer for virtual output");
                        frame.fail(CaptureFailureReason::Unknown);
                        continue;
                    }
                };
                // Age 0: redraw everything. The client cycles its buffers, so what one
                // holds from before is not necessarily our previous frame.
                match render::render_output::<R>(
                    gpu,
                    renderer,
                    &mut fb,
                    &mut data.dt,
                    0,
                    &common.shell,
                    common.clock.now(),
                    &render_source,
                    cursor,
                    &mut self.screen_filter_state,
                    &common.event_loop_handle,
                ) {
                    Ok(res) => res.sync,
                    Err(err) => {
                        let err: DTError<_> = err;
                        warn!(?err, "Failed to render virtual output for capture");
                        frame.fail(CaptureFailureReason::Unknown);
                        continue;
                    }
                }
            };
            let full = Rectangle::from_size(mode_size.unwrap());
            PendingImageCopyData { frame, damage: vec![full], sync, _buffers: Vec::new() }
                .send_success_when_ready(Transform::Normal, &common.event_loop_handle, common.clock.now());
        }
    }
}

pub fn validate_mode(width: u32, height: u32, refresh_mhz: u32) -> Result<(u32, u32, u32)> {
    if !(MIN_DIMENSION..=MAX_DIMENSION).contains(&width)
        || !(MIN_DIMENSION..=MAX_DIMENSION).contains(&height)
    {
        bail!(
            "Invalid virtual display dimensions {}x{} (must be between {} and {})",
            width,
            height,
            MIN_DIMENSION,
            MAX_DIMENSION
        );
    }
    let refresh_mhz = if refresh_mhz == 0 {
        DEFAULT_REFRESH_MHZ
    } else if (MIN_REFRESH_MHZ..=MAX_REFRESH_MHZ).contains(&refresh_mhz) {
        refresh_mhz
    } else {
        bail!(
            "Invalid refresh rate {} mHz (must be between {} and {})",
            refresh_mhz,
            MIN_REFRESH_MHZ,
            MAX_REFRESH_MHZ
        );
    };
    Ok((width, height, refresh_mhz))
}

/// Parse `COSMIC_VIRTUAL_OUTPUTS` specs like:
/// - `1920x1080`
/// - `2560x1440@120`
/// - `VIRTUAL-TABLET:2560x1600@60,1920x1080@60`
pub fn parse_virtual_outputs_spec(spec: &str) -> Vec<(Option<String>, u32, u32, u32)> {
    let mut parsed = Vec::new();
    for entry in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (name, mode_part) = match entry.split_once(':') {
            Some((n, rest)) if !n.trim().is_empty() => (Some(n.trim().to_string()), rest.trim()),
            _ => (None, entry),
        };
        let (size_part, refresh_mhz) = match mode_part.split_once('@') {
            Some((sz, hz)) => {
                let hz_val: f64 = match hz.trim().parse() {
                    Ok(v) if v > 0.0 => v,
                    _ => {
                        warn!(entry, "Ignoring invalid refresh rate in COSMIC_VIRTUAL_OUTPUTS");
                        continue;
                    }
                };
                // Allow specifying either Hz (e.g. 60, 120, 59.94) or mHz (e.g. 60000)
                let mhz = if hz_val >= 1000.0 {
                    hz_val.round() as u32
                } else {
                    (hz_val * 1000.0).round() as u32
                };
                (sz.trim(), mhz)
            }
            None => (mode_part, DEFAULT_REFRESH_MHZ),
        };
        let Some((w_str, h_str)) = size_part.split_once('x').or_else(|| size_part.split_once('X'))
        else {
            warn!(entry, "Ignoring malformed entry in COSMIC_VIRTUAL_OUTPUTS");
            continue;
        };
        let (Ok(w), Ok(h)) = (w_str.trim().parse::<u32>(), h_str.trim().parse::<u32>()) else {
            warn!(entry, "Ignoring non-numeric size in COSMIC_VIRTUAL_OUTPUTS");
            continue;
        };
        match validate_mode(w, h, refresh_mhz) {
            Ok((w, h, r)) => parsed.push((name, w, h, r)),
            Err(err) => warn!(entry, ?err, "Ignoring invalid COSMIC_VIRTUAL_OUTPUTS entry"),
        }
    }
    parsed
}

pub fn default_headless_spec() -> (Option<String>, u32, u32, u32) {
    (None, DEFAULT_WIDTH, DEFAULT_HEIGHT, DEFAULT_REFRESH_MHZ)
}

pub fn setup_virtual_outputs_channel(
    handle: &LoopHandle<'static, State>,
) -> Sender<VirtualOutputRequest> {
    let (sender, channel) = channel::<VirtualOutputRequest>();
    handle
        .insert_source(channel, |event, _, state| {
            let Event::Msg(req) = event else {
                return;
            };
            match req {
                VirtualOutputRequest::Create {
                    name,
                    width,
                    height,
                    refresh_mhz,
                    reply,
                } => {
                    let res = state
                        .add_virtual_output(name, width, height, refresh_mhz)
                        .map_err(|err| format!("{err:#}"));
                    reply.send(res);
                }
                VirtualOutputRequest::Remove { name, reply } => {
                    let res = state
                        .remove_virtual_output(&name)
                        .map_err(|err| format!("{err:#}"));
                    reply.send(res);
                }
                VirtualOutputRequest::List { reply } => {
                    reply.send(state.list_virtual_outputs());
                }
                VirtualOutputRequest::Focus { name, reply } => {
                    let res = state
                        .focus_output_by_name(&name)
                        .map_err(|err| format!("{err:#}"));
                    reply.send(res);
                }
                VirtualOutputRequest::SetDpms { name, on, reply } => {
                    let res = state
                        .set_output_dpms_by_name(&name, on)
                        .map_err(|err| format!("{err:#}"));
                    reply.send(res);
                }
                VirtualOutputRequest::GetDpms { name, reply } => {
                    let res = state
                        .get_output_dpms_by_name(&name)
                        .map_err(|err| format!("{err:#}"));
                    reply.send(res);
                }
            }
        })
        .expect("Failed to register virtual output request channel");
    sender
}

impl State {
    pub(super) fn create_virtual_output_unconfigured(
        &mut self,
        name: Option<String>,
        width: u32,
        height: u32,
        refresh_mhz: u32,
    ) -> Result<Output> {
        let position_x = self.common.shell.read().global_space().size.w.max(0) as u32;
        let screen_filter = self.common.config.dynamic_conf.screen_filter().clone();
        let loop_handle = self.common.event_loop_handle.clone();

        let kms = match &mut self.backend {
            BackendData::Kms(kms) => kms,
            _ => bail!("Virtual outputs are only supported on the KMS backend"),
        };

        let existing_names: Vec<String> = kms
            .drm_devices
            .values()
            .flat_map(|d| d.inner.outputs.values().map(Output::name))
            .chain(kms.virtual_outputs.keys().cloned())
            .collect();

        let final_name = if let Some(requested) = name {
            if requested.is_empty()
                || requested.chars().any(|c| c.is_whitespace() || c == ':')
            {
                bail!("Invalid virtual output name: {:?}", requested);
            }
            if existing_names.iter().any(|n| n == &requested) {
                bail!("An output named '{}' already exists", requested);
            }
            requested
        } else {
            loop {
                kms.next_virtual_id = kms.next_virtual_id.wrapping_add(1).max(1);
                let candidate = format!("VIRTUAL-{}", kms.next_virtual_id);
                if !existing_names.iter().any(|n| n == &candidate) {
                    break candidate;
                }
            }
        };

        let vo = VirtualOutput::new(
            final_name.clone(),
            width,
            height,
            refresh_mhz,
            (position_x, 0),
            screen_filter,
            loop_handle,
        )?;
        let output = vo.output.clone();
        kms.virtual_outputs.insert(final_name.clone(), vo);
        self.common
            .output_configuration_state
            .add_heads(std::iter::once(&output));
        info!(name = %final_name, width, height, refresh_mhz, "Created virtual output");
        Ok(output)
    }

    pub fn add_virtual_output(
        &mut self,
        name: Option<String>,
        width: u32,
        height: u32,
        refresh_mhz: u32,
    ) -> Result<String> {
        let output =
            self.create_virtual_output_unconfigured(name, width, height, refresh_mhz)?;
        let created_name = output.name();

        if let BackendData::Kms(kms) = &mut self.backend {
            if let Err(err) = kms.refresh_used_devices() {
                warn!(?err, "Failed to refresh GPU devices for virtual output");
            }
        }

        if let Err(err) = self.refresh_output_config() {
            warn!(?err, "Failed to refresh output config after creating virtual output");
            let _ = self.remove_virtual_output(&created_name);
            return Err(err).context("Failed to activate virtual output");
        }

        crate::libei::refresh_absolute_pointer_regions(self);
        OutputPowerState::refresh(self);
        self.backend.schedule_render(&output);
        Ok(created_name)
    }

    pub fn remove_virtual_output(&mut self, name: &str) -> Result<()> {
        let output = {
            let kms = match &mut self.backend {
                BackendData::Kms(kms) => kms,
                _ => bail!("Virtual outputs are only supported on the KMS backend"),
            };

            if !kms.virtual_outputs.contains_key(name) {
                bail!("No virtual output named '{}'", name);
            }

            let total_enabled = kms
                .drm_devices
                .values()
                .flat_map(|d| d.inner.outputs.values())
                .chain(kms.virtual_outputs.values().map(|v| &v.output))
                .filter(|o| o.is_enabled())
                .count();
            let removing_enabled = kms
                .virtual_outputs
                .get(name)
                .is_some_and(|v| v.output.is_enabled());
            if removing_enabled && total_enabled <= 1 {
                bail!("Cannot remove the last remaining enabled output");
            }

            kms.virtual_outputs
                .shift_remove(name)
                .map(|vo| vo.output.clone())
                .ok_or_else(|| anyhow!("No virtual output named '{}'", name))?
        };

        self.common
            .output_configuration_state
            .remove_heads(std::iter::once(&output));
        self.common.remove_output(&output);

        if let Err(err) = self.refresh_output_config() {
            warn!(?err, "Failed to refresh output config after removing virtual output");
        }

        crate::libei::refresh_absolute_pointer_regions(self);
        OutputPowerState::refresh(self);
        info!(name = %name, "Removed virtual output");
        Ok(())
    }

    pub fn list_virtual_outputs(&self) -> Vec<(String, u32, u32, u32)> {
        let BackendData::Kms(kms) = &self.backend else {
            return Vec::new();
        };
        kms.virtual_outputs
            .values()
            .map(|vo| {
                let mode = vo.output.current_mode().unwrap_or(OutputMode {
                    size: (0, 0).into(),
                    refresh: 0,
                });
                (
                    vo.output.name(),
                    mode.size.w.max(0) as u32,
                    mode.size.h.max(0) as u32,
                    mode.refresh.max(0) as u32,
                )
            })
            .collect()
    }

    pub fn focus_output_by_name(&mut self, name: &str) -> Result<()> {
        let shell = self.common.shell.read();
        let output = shell
            .outputs()
            .find(|o| o.name() == name)
            .cloned()
            .ok_or_else(|| anyhow!("No active output named '{}'", name))?;
        let seat = shell.seats.last_active().clone();
        drop(shell);
        seat.set_active_output(&output);
        Ok(())
    }

    pub fn set_output_dpms_by_name(&mut self, name: &str, on: bool) -> Result<()> {
        let output = self
            .backend
            .lock()
            .all_outputs()
            .into_iter()
            .find(|o| o.name() == name)
            .ok_or_else(|| anyhow!("No output named '{}'", name))?;
        crate::wayland::handlers::output_power::set_held_off(name, !on);
        self.set_dpms(&output, on);
        OutputPowerState::refresh(self);
        Ok(())
    }

    pub fn get_output_dpms_by_name(&mut self, name: &str) -> Result<bool> {
        let output = self
            .backend
            .lock()
            .all_outputs()
            .into_iter()
            .find(|o| o.name() == name)
            .ok_or_else(|| anyhow!("No output named '{}'", name))?;
        self.get_dpms(&output)
            .ok_or_else(|| anyhow!("Output '{}' does not expose DPMS state", name))
    }

    pub(super) fn render_virtual_output(&mut self, name: &str) {
        let BackendData::Kms(kms) = &mut self.backend else {
            return;
        };

        if !kms.session.is_active() {
            if let Some(vo) = kms.virtual_outputs.get_mut(name) {
                vo.render_timer = None;
            }
            return;
        }

        let Some(vo) = kms.virtual_outputs.get_mut(name) else {
            return;
        };
        vo.render_timer = None;
        vo.dirty = false;
        vo.last_render = Some(Instant::now());

        let primary_node = *kms.primary_node.read().unwrap();
        if vo.feedback.is_none()
            && let Some(node) = primary_node
            && let Some(dev) = kms.drm_devices.values().find(|d| d.inner.render_node == node)
        {
            let formats = dev.texture_formats.clone();
            if let Ok(fb) = smithay::wayland::dmabuf::DmabufFeedbackBuilder::new(node.dev_id(), formats).build() {
                vo.feedback = Some(crate::state::SurfaceDmabufFeedback {
                    render_feedback: fb.clone(),
                    overlay_scanout_feedback: None,
                    primary_scanout_feedback: fb,
                });
            }
        }
        // The multi-GPU renderer, as real outputs use: client buffers may live on another
        // device (a window that was on a DisplayLink screen), which a single-GPU renderer
        // cannot import ("import for wrong devices").
        let render_result = if let Some(node) = primary_node {
            match kms.api.renderer(&node, &node, Fourcc::Abgr8888) {
                Ok(mut renderer) => vo.render_with_renderer(Some(&node), &mut renderer, &mut self.common),
                Err(err) => Err(anyhow!("Failed to acquire GPU renderer for virtual output: {err:?}")),
            }
        } else if let Some(renderer) = kms.software_renderer.as_mut() {
            vo.render_with_renderer(None, renderer, &mut self.common)
        } else {
            warn!(name, "No GPU or software renderer available for virtual output");
            Ok(())
        };

        if let Err(err) = render_result {
            warn!(name, ?err, "Virtual output render error");
        }

        let animations_going = self.common.shell.read().animations_going();
        if (animations_going || vo.dirty) && vo.enabled && vo.dpms {
            vo.schedule_render();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_virtual_output_env_specs() {
        let specs =
            parse_virtual_outputs_spec("1920x1080, 2560x1440@120, TABLET:2560x1600@59.94");
        assert_eq!(
            specs,
            vec![
                (None, 1920, 1080, 60_000),
                (None, 2560, 1440, 120_000),
                (Some("TABLET".to_string()), 2560, 1600, 59_940),
            ]
        );
    }

    #[test]
    fn skips_invalid_specs() {
        let specs = parse_virtual_outputs_spec("bad,10x10,1920x1080@0,1280x720@60000");
        assert_eq!(specs, vec![(None, 1280, 720, 60_000)]);
    }
}
