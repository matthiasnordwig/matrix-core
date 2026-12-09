//! The search model's DirectML sessions for passages (`passage_way.rs`), held in one place so a model
//! loading onto the card can take them away ([`Sessions::make_way`]): a run on the card holds the
//! read lock for its duration, `make_way` sets a flag (no new run starts), takes the write lock
//! (waits for the running ones) and drops every session (DirectML frees a card's memory only with
//! its session). The caller reserves the loading model's bytes first (services `model_residency`),
//! so a passage after `make_way` sees them as taken (`compute::card_room`) and stays on the CPU.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Sessions by owner id, each with this process's use of its card before it loaded.
pub struct Sessions<T> {
    held: RwLock<Vec<(u64, u64, T)>>,
    yielding: AtomicUsize,
    /// Counts [`make_way`](Self::make_way)s: a session loaded across one is not kept.
    stand: AtomicU64,
}

impl<T> Sessions<T> {
    // The one static (`passage_way::CARD`) exists only with ONNX.
    #[cfg_attr(not(feature = "onnx"), allow(dead_code))]
    pub(crate) const fn new() -> Self {
        Sessions { held: RwLock::new(Vec::new()), yielding: AtomicUsize::new(0), stand: AtomicU64::new(0) }
    }

    fn read(&self) -> RwLockReadGuard<'_, Vec<(u64, u64, T)>> {
        self.held.read().unwrap_or_else(|p| p.into_inner())
    }

    fn write(&self) -> RwLockWriteGuard<'_, Vec<(u64, u64, T)>> {
        self.held.write().unwrap_or_else(|p| p.into_inner())
    }

    /// The count of [`make_way`](Self::make_way)s so far: taken before the room is checked for a load.
    pub fn stand(&self) -> u64 {
        self.stand.load(Ordering::SeqCst)
    }

    /// `session` for owner `id` (replacing its old one), loaded when the card's own use was `before`,
    /// its room checked at [`stand`](Self::stand) `since`; false (dropped) if a model took the card
    /// meanwhile: it loaded beside that model.
    pub fn put(&self, id: u64, before: u64, session: T, since: u64) -> bool {
        let mut held = self.write();
        held.retain(|(i, ..)| *i != id);
        if self.stand() != since {
            return false;
        }
        held.push((id, before, session));
        true
    }

    /// Drops owner `id`'s session.
    pub fn remove(&self, id: u64) {
        self.write().retain(|(i, ..)| *i != id);
    }

    /// The card's own use before owner `id`'s session loaded (`None`: it holds none).
    pub fn before(&self, id: u64) -> Option<u64> {
        self.read().iter().find(|(i, ..)| *i == id).map(|(_, b, _)| *b)
    }

    /// `run` on owner `id`'s session, holding it for that long; `None`: it holds none, or a model
    /// is taking the card ([`make_way`](Self::make_way)).
    pub fn run<R>(&self, id: u64, run: impl FnOnce(&T) -> R) -> Option<R> {
        if self.yielding.load(Ordering::SeqCst) > 0 {
            return None;
        }
        let held = self.read();
        let (.., session) = held.iter().find(|(i, ..)| *i == id)?;
        Some(run(session))
    }

    /// Drops every session once the runs on them have ended; none starts meanwhile.
    pub fn make_way(&self) {
        self.yielding.fetch_add(1, Ordering::SeqCst);
        let mut held = self.write();
        self.stand.fetch_add(1, Ordering::SeqCst);
        let dropped = std::mem::take(&mut *held);
        drop(held);
        drop(dropped);
        self.yielding.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::sync::Arc;
    use std::time::Duration;

    use super::Sessions;

    /// A chat model loading while a passage runs on the card: the session goes only after that
    /// run, no run starts while it goes, and nothing is left for the next passage.
    #[test]
    fn a_model_taking_the_card_waits_for_the_running_passage_and_takes_every_session() {
        let s = Arc::new(Sessions::<String>::new());
        s.put(1, 7, "card".into(), 0);
        s.put(2, 9, "measuring".into(), 0);
        assert_eq!(s.before(1), Some(7));
        let (running, ran) = (mpsc::channel(), mpsc::channel::<()>());
        let passage = {
            let s = s.clone();
            std::thread::spawn(move || {
                s.run(1, |session| {
                    running.0.send(()).unwrap();
                    ran.1.recv().unwrap();
                    session.clone()
                })
            })
        };
        running.1.recv().unwrap();
        let (done, made) = mpsc::channel();
        let chat = {
            let s = s.clone();
            std::thread::spawn(move || {
                s.make_way();
                done.send(()).unwrap();
            })
        };
        assert!(made.recv_timeout(Duration::from_millis(200)).is_err(), "waits for the running passage");
        assert_eq!(s.run(2, |_| ()), None, "no run starts while a model takes the card");
        ran.0.send(()).unwrap();
        assert_eq!(passage.join().unwrap().as_deref(), Some("card"));
        made.recv_timeout(Duration::from_secs(5)).unwrap();
        chat.join().unwrap();
        assert_eq!((s.before(1), s.before(2)), (None, None), "every session gone");
        assert_eq!(s.run(1, |_| ()), None, "the next passage: the CPU");
        // A load that began before the model took the card is not kept beside it.
        assert!(!s.put(1, 3, "loaded meanwhile".into(), 0));
        assert_eq!(s.before(1), None);
        assert!(s.put(1, 3, "again".into(), s.stand()));
        assert_eq!(s.run(1, |x| x.clone()).as_deref(), Some("again"));
        s.remove(1);
        assert_eq!(s.before(1), None);
    }
}
