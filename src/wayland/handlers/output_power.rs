// SPDX-License-Identifier: GPL-3.0-only

use smithay::output::Output;

use crate::{
    backend::kms::Surface,
    state::{BackendData, State},
    utils::prelude::OutputExt,
    wayland::protocols::output_power::{
        OutputPowerHandler, OutputPowerState, delegate_output_power,
    },
};

/// Outputs powered off on purpose over D-Bus (SetOutputDpms false), e.g. xr-desktop's
/// "disable physical displays". Input activity and idle resume must not wake these; only
/// SetOutputDpms true does. (Powering off instead of disabling avoids a modeset, which hung
/// a DisplayLink dock on 2026-12-02.)
static HELD_OFF: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

pub fn set_held_off(name: &str, off: bool) {
    let mut held = HELD_OFF.lock().unwrap();
    held.retain(|n| n != name);
    if off {
        held.push(name.to_string());
    }
}

pub fn is_held_off(output: &Output) -> bool {
    HELD_OFF.lock().unwrap().iter().any(|n| *n == output.name())
}

pub fn set_all_surfaces_dpms_on(state: &mut State) {
    let mut changed = false;
    for surface in kms_surfaces(state) {
        if is_held_off(&surface.output) {
            continue;
        }
        if !surface.get_dpms() {
            surface.set_dpms(true);
            changed = true;
        }
    }
    if let BackendData::Kms(kms_state) = &mut state.backend {
        for vo in kms_state.virtual_outputs.values_mut() {
            if is_held_off(&vo.output) {
                continue;
            }
            if !vo.get_dpms() {
                vo.set_dpms(true);
                changed = true;
            }
        }
    }

    if changed {
        // Powering an output on because of input is activity. Without this the idle
        // notifier stays idled, the idle daemon never sees `resumed`, and nothing
        // powers the output off again until real input arrives.
        let seat = state.common.shell.read().seats.last_active().clone();
        state.common.idle_notifier_state.notify_activity(&seat);
        OutputPowerState::refresh(state);
    }
}

fn kms_surfaces(state: &mut State) -> impl Iterator<Item = &mut Surface> {
    if let BackendData::Kms(kms_state) = &mut state.backend {
        Some(
            kms_state
                .drm_devices
                .values_mut()
                .flat_map(|device| device.inner.surfaces.values_mut()),
        )
    } else {
        None
    }
    .into_iter()
    .flatten()
}

// Get KMS `Surface` for output, and for all outputs mirroring it
fn kms_surfaces_for_output<'a>(
    state: &'a mut State,
    output: &'a Output,
) -> impl Iterator<Item = &'a mut Surface> + 'a {
    kms_surfaces(state).filter(move |surface| {
        surface.output == *output || surface.output.mirroring().as_ref() == Some(output)
    })
}

// Get KMS `Surface` for output
fn primary_kms_surface_for_output<'a>(
    state: &'a mut State,
    output: &Output,
) -> Option<&'a mut Surface> {
    kms_surfaces(state).find(|surface| surface.output == *output)
}

impl OutputPowerHandler for State {
    fn output_power_state(&mut self) -> &mut OutputPowerState {
        &mut self.common.output_power_state
    }

    fn get_dpms(&mut self, output: &Output) -> Option<bool> {
        if let Some(surface) = primary_kms_surface_for_output(self, output) {
            return Some(surface.get_dpms());
        }
        if let BackendData::Kms(kms_state) = &self.backend {
            if let Some(vo) = kms_state
                .virtual_outputs
                .values()
                .find(|v| v.output == *output)
            {
                return Some(vo.get_dpms());
            }
        }
        None
    }

    fn set_dpms(&mut self, output: &Output, on: bool) {
        for surface in kms_surfaces_for_output(self, output) {
            surface.set_dpms(on);
        }
        if let BackendData::Kms(kms_state) = &mut self.backend {
            for vo in kms_state.virtual_outputs.values_mut().filter(|v| {
                v.output == *output || v.output.mirroring().as_ref() == Some(output)
            }) {
                vo.set_dpms(on);
            }
        }
    }
}

delegate_output_power!(State);
