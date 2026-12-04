// SPDX-License-Identifier: GPL-3.0-only

use cosmic_comp_config::output::comp::TransformDef;
use smithay::{output::Output, utils::Rectangle};
use tracing::{info, warn};

use crate::{
    utils::prelude::*,
    backend::virtual_output::{VirtualIdentity, VirtualMode, position_right_of_existing},
    state::{BackendData, State},
    wayland::protocols::{
        output_configuration::output_global_name,
        transient_output::{
            TransientOutputHandler, TransientOutputManagerState, TransientOutputRequest,
            delegate_transient_output,
        },
    },
};

/// Size when the client sets none (the protocol leaves it to compositor policy).
const DEFAULT_SIZE: (i32, i32) = (1920, 1080);

/// The protocol has no refresh rate: virtual outputs are paced by the compositor.
/// `COSMIC_VIRTUAL_OUTPUT_HZ` overrides the default of 60.
fn refresh_mhz() -> i32 {
    std::env::var("COSMIC_VIRTUAL_OUTPUT_HZ")
        .ok()
        .and_then(|v| v.trim().parse::<i32>().ok())
        .filter(|hz| (30..=240).contains(hz))
        .map_or(60_000, |hz| hz * 1000)
}

impl TransientOutputHandler for State {
    fn transient_output_state(&mut self) -> &mut TransientOutputManagerState {
        &mut self.common.transient_output_state
    }

    fn create_transient_output(&mut self, request: &TransientOutputRequest) -> Option<Output> {
        let (width, height) = request.size.unwrap_or(DEFAULT_SIZE);
        let Some(spec) = VirtualMode::new_checked(width, height, refresh_mhz()) else {
            warn!(width, height, "Denying a transient output with an out-of-range size");
            return None;
        };
        let ident = VirtualIdentity {
            app_id: request.app_id.clone().filter(|s| !s.is_empty()),
            sink_tag: request.sink_tag.clone().filter(|s| !s.is_empty()),
            description: request.description.clone().filter(|s| !s.is_empty()),
            scale: request.scale120.map(|s| s as f64 / 120.0),
        };
        // The compositor names the output (`Virtual-N`); clients identify it by the
        // wl_output global from `created`, and its configuration is keyed by app id +
        // sink tag, not by name. The position is a starting point: stored
        // configuration for the new set of outputs, when there is some, replaces it below.
        let name_hint = None;
        let position = position_right_of_existing(&self.common);

        let result = if matches!(self.backend, BackendData::Kms(_)) {
            self.backend.kms().create_virtual_output(
                &mut self.common,
                spec,
                name_hint,
                position,
                Some(&ident),
            )
        } else if matches!(self.backend, BackendData::Winit(_)) {
            self.backend.winit().create_virtual_output(
                &mut self.common,
                spec,
                name_hint,
                position,
                Some(&ident),
            )
        } else {
            warn!("Transient outputs are not supported by this backend");
            return None;
        };

        match result {
            Ok(output) => {
                // Virtual outputs are only ever added to the desk: their creation never
                // changes a physical output. Only this output's own stored placement is
                // brought back (where this app put its output with this tag last time in
                // this set of outputs); every other output keeps its live configuration.
                self.restore_transient_placement(&output);
                info!(
                    name = output.name(),
                    app_id = ?ident.app_id,
                    sink_tag = ?ident.sink_tag,
                    "Created a transient output"
                );
                Some(output)
            }
            Err(err) => {
                warn!(?err, "Failed to create a transient output");
                None
            }
        }
    }

    fn reconfigure_transient_output(
        &mut self,
        output: &Output,
        current: &TransientOutputRequest,
        request: &TransientOutputRequest,
    ) -> bool {
        // Only the description may change in place for now. A new size or scale needs
        // a re-created output (the client destroys and creates again); a new app id or
        // tag would change which saved configuration the output belongs to.
        let same = request.size == current.size
            && request.scale120 == current.scale120
            && request.app_id == current.app_id
            && request.sink_tag == current.sink_tag;
        if !same {
            info!(
                name = output.name(),
                "Rejecting a transient output reconfiguration (only the description can change)"
            );
        }
        same
    }

    fn destroy_transient_output(&mut self, output: &Output) {
        let removed = if matches!(self.backend, BackendData::Kms(_)) {
            self.backend
                .kms()
                .destroy_virtual_output(&mut self.common, output)
        } else if matches!(self.backend, BackendData::Winit(_)) {
            self.backend
                .winit()
                .destroy_virtual_output(&mut self.common, output)
        } else {
            false
        };
        if !removed {
            warn!(
                "Transient output {} was already gone when its client released it",
                output.name()
            );
        }
    }

    fn transient_output_global_name(&mut self, output: &Output) -> Option<u32> {
        output_global_name(output)
    }
}

impl State {
    /// Give a newly created transient output its stored position, rotation and scale for
    /// the current set of outputs, unless that would overlap another output (the desk
    /// changed since). Its size stays what the client asked for. Nothing else is touched,
    /// and the result is stored for this set.
    fn restore_transient_placement(&mut self, output: &Output) {
        let outputs = self.common.output_configuration_state.outputs().collect::<Vec<_>>();
        if let Some(stored) = self
            .common
            .config
            .stored_output_config(outputs.iter().cloned(), output)
        {
            let (w, h) = output.config().mode.0;
            let rotated = matches!(
                stored.transform,
                TransformDef::_90 | TransformDef::_270 | TransformDef::Flipped90 | TransformDef::Flipped270
            );
            let (w, h) = if rotated { (h, w) } else { (w, h) };
            let scale = if stored.scale > 0.0 { stored.scale } else { 1.0 };
            let size = ((w as f64 / scale).round() as i32, (h as f64 / scale).round() as i32);
            let at = Rectangle::new(
                (stored.position.0 as i32, stored.position.1 as i32).into(),
                size.into(),
            );
            let clear = outputs
                .iter()
                .filter(|o| *o != output)
                .all(|o| !o.geometry().as_logical().overlaps(at));
            if clear {
                let backup = output.config().clone();
                {
                    let mut config = output.config_mut();
                    config.position = stored.position;
                    config.transform = stored.transform;
                    config.scale = scale;
                }
                let res = self.backend.lock().apply_config_for_outputs(
                    false,
                    &self.common.event_loop_handle,
                    self.common.config.dynamic_conf.screen_filter(),
                    self.common.shell.clone(),
                    &mut self.common.workspace_state.update(),
                    &self.common.xdg_activation_state,
                    self.common.startup_done.clone(),
                    &self.common.clock,
                );
                if let Err(err) = res {
                    warn!(?err, "Could not restore a transient output's placement");
                    *output.config_mut() = backup;
                }
                self.common.refresh();
            } else {
                info!(
                    name = output.name(),
                    "Stored placement now overlaps another output; leaving it beside them"
                );
            }
        }
        self.common
            .config
            .write_outputs(self.common.output_configuration_state.outputs());
    }
}

delegate_transient_output!(State);
