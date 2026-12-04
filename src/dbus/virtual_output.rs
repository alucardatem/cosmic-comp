// SPDX-License-Identifier: GPL-3.0-only

use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll, Waker},
};

use smithay::reexports::calloop;

/// Minimal zero-dependency async oneshot channel for replying from the calloop
/// event loop back to a zbus async method handler.
#[derive(Debug)]
struct OneshotState<T> {
    value: Option<T>,
    waker: Option<Waker>,
    closed: bool,
}

#[derive(Debug)]
pub struct OneshotSender<T>(Arc<Mutex<OneshotState<T>>>);

pub struct OneshotReceiver<T>(Arc<Mutex<OneshotState<T>>>);

pub fn oneshot<T>() -> (OneshotSender<T>, OneshotReceiver<T>) {
    let state = Arc::new(Mutex::new(OneshotState {
        value: None,
        waker: None,
        closed: false,
    }));
    (OneshotSender(state.clone()), OneshotReceiver(state))
}

impl<T> OneshotSender<T> {
    pub fn send(self, value: T) {
        let mut guard = self.0.lock().unwrap();
        guard.value = Some(value);
        if let Some(waker) = guard.waker.take() {
            waker.wake();
        }
    }
}

impl<T> Drop for OneshotSender<T> {
    fn drop(&mut self) {
        let mut guard = self.0.lock().unwrap();
        guard.closed = true;
        if let Some(waker) = guard.waker.take() {
            waker.wake();
        }
    }
}

impl<T> Future for OneshotReceiver<T> {
    type Output = Result<T, ()>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut guard = self.0.lock().unwrap();
        if let Some(val) = guard.value.take() {
            Poll::Ready(Ok(val))
        } else if guard.closed {
            Poll::Ready(Err(()))
        } else {
            guard.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

#[derive(Debug)]
pub enum VirtualOutputRequest {
    Create {
        name: Option<String>,
        width: u32,
        height: u32,
        refresh_mhz: u32,
        reply: OneshotSender<Result<String, String>>,
    },
    Remove {
        name: String,
        reply: OneshotSender<Result<(), String>>,
    },
    List {
        reply: OneshotSender<Vec<(String, u32, u32, u32)>>,
    },
    Focus {
        name: String,
        reply: OneshotSender<Result<(), String>>,
    },
    SetDpms {
        name: String,
        on: bool,
        reply: OneshotSender<Result<(), String>>,
    },
    GetDpms {
        name: String,
        reply: OneshotSender<Result<bool, String>>,
    },
}

pub type VirtualOutputSender =
    Arc<Mutex<Option<calloop::channel::Sender<VirtualOutputRequest>>>>;


struct VirtualOutputInterface {
    sender: VirtualOutputSender,
}

impl VirtualOutputInterface {
    fn get_sender(&self) -> zbus::fdo::Result<calloop::channel::Sender<VirtualOutputRequest>> {
        self.sender
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| {
                zbus::fdo::Error::Failed("Virtual output backend is not initialized".to_string())
            })
    }
}

#[zbus::interface(name = "com.system76.CosmicComp.VirtualOutput")]
impl VirtualOutputInterface {
    /// Dynamically create a virtual display with an auto-generated name (e.g. `VIRTUAL-1`).
    /// Pass `refresh_mhz = 0` to default to 60 Hz (60000 mHz).
    async fn create_output(
        &self,
        width: u32,
        height: u32,
        refresh_mhz: u32,
    ) -> zbus::fdo::Result<String> {
        let sender = self.get_sender()?;
        let (tx, rx) = oneshot();
        sender
            .send(VirtualOutputRequest::Create {
                name: None,
                width,
                height,
                refresh_mhz,
                reply: tx,
            })
            .map_err(|err| zbus::fdo::Error::Failed(format!("Failed to queue request: {err}")))?;
        match rx.await {
            Ok(Ok(name)) => Ok(name),
            Ok(Err(err)) => Err(zbus::fdo::Error::Failed(err)),
            Err(()) => Err(zbus::fdo::Error::Failed(
                "Compositor dropped virtual output request".to_string(),
            )),
        }
    }

    /// Dynamically create a virtual display with a custom name (e.g. `VIRTUAL-SUNSHINE`).
    async fn create_named_output(
        &self,
        name: String,
        width: u32,
        height: u32,
        refresh_mhz: u32,
    ) -> zbus::fdo::Result<String> {
        let sender = self.get_sender()?;
        let (tx, rx) = oneshot();
        sender
            .send(VirtualOutputRequest::Create {
                name: (!name.is_empty()).then_some(name),
                width,
                height,
                refresh_mhz,
                reply: tx,
            })
            .map_err(|err| zbus::fdo::Error::Failed(format!("Failed to queue request: {err}")))?;
        match rx.await {
            Ok(Ok(name)) => Ok(name),
            Ok(Err(err)) => Err(zbus::fdo::Error::Failed(err)),
            Err(()) => Err(zbus::fdo::Error::Failed(
                "Compositor dropped virtual output request".to_string(),
            )),
        }
    }

    /// Remove a previously created virtual display by name.
    async fn remove_output(&self, name: String) -> zbus::fdo::Result<()> {
        let sender = self.get_sender()?;
        let (tx, rx) = oneshot();
        sender
            .send(VirtualOutputRequest::Remove { name, reply: tx })
            .map_err(|err| zbus::fdo::Error::Failed(format!("Failed to queue request: {err}")))?;
        match rx.await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(err)) => Err(zbus::fdo::Error::Failed(err)),
            Err(()) => Err(zbus::fdo::Error::Failed(
                "Compositor dropped virtual output request".to_string(),
            )),
        }
    }

    /// List active virtual displays as `(name, width, height, refresh_mhz)` tuples.
    async fn list_outputs(&self) -> zbus::fdo::Result<Vec<(String, u32, u32, u32)>> {
        let sender = self.get_sender()?;
        let (tx, rx) = oneshot();
        sender
            .send(VirtualOutputRequest::List { reply: tx })
            .map_err(|err| zbus::fdo::Error::Failed(format!("Failed to queue request: {err}")))?;
        match rx.await {
            Ok(outputs) => Ok(outputs),
            Err(()) => Err(zbus::fdo::Error::Failed(
                "Compositor dropped virtual output request".to_string(),
            )),
        }
    }

    /// Focus the output named `name` on the active seat so newly launched windows open on it.
    async fn focus_output(&self, name: String) -> zbus::fdo::Result<()> {
        let sender = self.get_sender()?;
        let (tx, rx) = oneshot();
        sender
            .send(VirtualOutputRequest::Focus { name, reply: tx })
            .map_err(|err| zbus::fdo::Error::Failed(format!("Failed to queue request: {err}")))?;
        match rx.await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(err)) => Err(zbus::fdo::Error::Failed(err)),
            Err(()) => Err(zbus::fdo::Error::Failed(
                "Compositor dropped virtual output request".to_string(),
            )),
        }
    }

    /// Power an output on or off via compositor DPMS.
    async fn set_output_dpms(&self, name: String, on: bool) -> zbus::fdo::Result<()> {
        let sender = self.get_sender()?;
        let (tx, rx) = oneshot();
        sender
            .send(VirtualOutputRequest::SetDpms {
                name,
                on,
                reply: tx,
            })
            .map_err(|err| zbus::fdo::Error::Failed(format!("Failed to queue request: {err}")))?;
        match rx.await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(err)) => Err(zbus::fdo::Error::Failed(err)),
            Err(()) => Err(zbus::fdo::Error::Failed(
                "Compositor dropped virtual output request".to_string(),
            )),
        }
    }

    /// Query whether an output is currently powered on via DPMS.
    async fn get_output_dpms(&self, name: String) -> zbus::fdo::Result<bool> {
        let sender = self.get_sender()?;
        let (tx, rx) = oneshot();
        sender
            .send(VirtualOutputRequest::GetDpms { name, reply: tx })
            .map_err(|err| zbus::fdo::Error::Failed(format!("Failed to queue request: {err}")))?;
        match rx.await {
            Ok(Ok(on)) => Ok(on),
            Ok(Err(err)) => Err(zbus::fdo::Error::Failed(err)),
            Err(()) => Err(zbus::fdo::Error::Failed(
                "Compositor dropped virtual output request".to_string(),
            )),
        }
    }
}

#[derive(Debug)]
pub struct VirtualOutputDbusState;

impl VirtualOutputDbusState {
    pub async fn new(
        conn: &zbus::Connection,
        sender: VirtualOutputSender,
    ) -> zbus::Result<Self> {
        let iface = VirtualOutputInterface { sender };
        conn.object_server()
            .at("/com/system76/CosmicComp/VirtualOutput", iface)
            .await?;
        conn.request_name("com.system76.CosmicComp").await?;
        Ok(Self)
    }
}
