//! Streams that outlive their HTTP connection (the resume protocol), and the SSE writer.
//!
//! The old gateway sits behind an ingress that cuts every request after about 95 s. It asks for `strata_resume: true`,
//! reads the stream, and when the connection is cut it reconnects with `GET /v1/strata/stream?id=<answer id>&from=<n>`
//! where n is the number of data items already seen. The answer keeps running in between. This module keeps every
//! item of a running or recently finished answer, so a reader can start at any item.
use super::common::SseItem;
use bytes::Bytes;
use futures_util::stream::{self, Stream};
use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Notify;

struct Inner {
    items: Vec<SseItem>,
    done: bool,
    ended: Option<Instant>,
    readers: usize,
    unread_since: Instant,
}

pub struct StreamJob {
    pub id: String,
    pub done_marker: bool,
    pub cancel: Arc<AtomicBool>,
    /// a plain stream (no resume) is cancelled when its only reader goes away
    pub cancel_on_orphan: bool,
    inner: Mutex<Inner>,
    notify: Notify,
}

impl StreamJob {
    pub fn new(id: String, done_marker: bool, cancel: Arc<AtomicBool>, cancel_on_orphan: bool) -> Arc<Self> {
        Arc::new(Self { id, done_marker, cancel, cancel_on_orphan, inner: Mutex::new(Inner { items: vec![], done: false, ended: None, readers: 0, unread_since: Instant::now() }), notify: Notify::new() })
    }

    pub fn push(&self, items: Vec<SseItem>) {
        let mut g = self.inner.lock().unwrap();
        for it in items {
            if it.data == "[DONE]" {
                continue; // written by the reader once everything is delivered, not counted as an item
            }
            g.items.push(it);
        }
        drop(g);
        self.notify.notify_waiters();
    }

    pub fn finish(&self) {
        let mut g = self.inner.lock().unwrap();
        g.done = true;
        g.ended = Some(Instant::now());
        drop(g);
        self.notify.notify_waiters();
    }

    pub fn is_done(&self) -> bool {
        self.inner.lock().unwrap().done
    }
    pub fn item_count(&self) -> usize {
        self.inner.lock().unwrap().items.len()
    }

    /// bytes of an SSE stream starting at item `from`
    pub fn reader(self: &Arc<Self>, from: usize, heartbeat: Duration) -> impl Stream<Item = Result<Bytes, Infallible>> + Send + 'static {
        {
            let mut g = self.inner.lock().unwrap();
            g.readers += 1;
        }
        struct St {
            job: Arc<StreamJob>,
            n: usize,
            finished: bool,
            hb: Duration,
            _guard: Guard,
        }
        struct Guard(Arc<StreamJob>);
        impl Drop for Guard {
            fn drop(&mut self) {
                let mut g = self.0.inner.lock().unwrap();
                g.readers = g.readers.saturating_sub(1);
                if g.readers == 0 {
                    g.unread_since = Instant::now();
                    if self.0.cancel_on_orphan && !g.done {
                        self.0.cancel.store(true, Relaxed);
                    }
                }
            }
        }
        let st = St { job: self.clone(), n: from, finished: false, hb: heartbeat, _guard: Guard(self.clone()) };
        stream::unfold(st, |mut st| async move {
            if st.finished {
                return None;
            }
            loop {
                let job = st.job.clone();
                let notified = job.notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                let (chunk, done) = {
                    let g = st.job.inner.lock().unwrap();
                    let mut buf = String::new();
                    for it in g.items.iter().skip(st.n) {
                        if let Some(e) = &it.event {
                            buf.push_str("event: ");
                            buf.push_str(e);
                            buf.push('\n');
                        }
                        buf.push_str("data: ");
                        buf.push_str(&it.data);
                        buf.push_str("\n\n");
                    }
                    let had = g.items.len() > st.n;
                    st.n = st.n.max(g.items.len());
                    let done = g.done;
                    (if had { Some(buf) } else { None }, done)
                };
                if let Some(mut buf) = chunk {
                    if done && st.job.done_marker {
                        buf.push_str("data: [DONE]\n\n");
                    }
                    st.finished = done;
                    return Some((Ok(Bytes::from(buf)), st));
                }
                if done {
                    st.finished = true;
                    if st.job.done_marker {
                        return Some((Ok(Bytes::from_static(b"data: [DONE]\n\n")), st));
                    }
                    return None;
                }
                if tokio::time::timeout(st.hb, notified).await.is_err() {
                    return Some((Ok(Bytes::from_static(b": keep-alive\n\n")), st));
                }
            }
        })
    }
}

#[derive(Default)]
pub struct Jobs {
    map: Mutex<HashMap<String, Arc<StreamJob>>>,
}

impl Jobs {
    pub fn put(&self, j: Arc<StreamJob>) {
        self.map.lock().unwrap().insert(j.id.clone(), j);
    }
    pub fn get(&self, id: &str) -> Option<Arc<StreamJob>> {
        self.map.lock().unwrap().get(id).cloned()
    }
    pub fn len(&self) -> usize {
        self.map.lock().unwrap().len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// cancel answers nobody has read for `orphan`, forget finished ones after `keep`
    pub fn sweep(&self, orphan: Duration, keep: Duration, max_finished: usize) {
        let mut m = self.map.lock().unwrap();
        let mut gone = Vec::new();
        let mut finished: Vec<(String, Instant)> = Vec::new();
        for (id, j) in m.iter() {
            let g = j.inner.lock().unwrap();
            if !g.done && g.readers == 0 && g.unread_since.elapsed() > orphan {
                j.cancel.store(true, Relaxed);
            }
            if let Some(e) = g.ended {
                if e.elapsed() > keep {
                    gone.push(id.clone());
                } else {
                    finished.push((id.clone(), e));
                }
            }
        }
        if finished.len() > max_finished {
            finished.sort_by_key(|f| f.1);
            for f in finished.iter().take(finished.len() - max_finished) {
                gone.push(f.0.clone());
            }
        }
        for id in gone {
            m.remove(&id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;

    async fn collect(job: &Arc<StreamJob>, from: usize) -> String {
        let s = job.reader(from, Duration::from_millis(30));
        let parts: Vec<Bytes> = s.map(|r| r.unwrap()).collect().await;
        parts.iter().map(|b| String::from_utf8_lossy(b).into_owned()).collect()
    }

    #[tokio::test]
    async fn reader_from_any_item_and_done_marker() {
        let job = StreamJob::new("x".into(), true, Arc::new(AtomicBool::new(false)), false);
        job.push(vec![SseItem { event: None, data: "a".into() }, SseItem { event: None, data: "b".into() }, SseItem::done()]);
        job.finish();
        assert_eq!(collect(&job, 0).await, "data: a\n\ndata: b\n\ndata: [DONE]\n\n");
        assert_eq!(collect(&job, 1).await, "data: b\n\ndata: [DONE]\n\n");
        assert_eq!(collect(&job, 2).await, "data: [DONE]\n\n");
    }

    #[tokio::test]
    async fn heartbeat_while_waiting_and_events_with_names() {
        let job = StreamJob::new("y".into(), false, Arc::new(AtomicBool::new(false)), false);
        let j2 = job.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            j2.push(vec![SseItem { event: Some("message_stop".into()), data: "{}".into() }]);
            j2.finish();
        });
        let out = collect(&job, 0).await;
        assert!(out.contains(": keep-alive\n\n"));
        assert!(out.ends_with("event: message_stop\ndata: {}\n\n"));
    }

    #[tokio::test]
    async fn dropping_the_only_reader_cancels_a_plain_stream_but_not_a_resumable_one() {
        let c1 = Arc::new(AtomicBool::new(false));
        let plain = StreamJob::new("p".into(), true, c1.clone(), true);
        drop(plain.reader(0, Duration::from_millis(10)));
        assert!(c1.load(Relaxed));
        let c2 = Arc::new(AtomicBool::new(false));
        let res = StreamJob::new("r".into(), true, c2.clone(), false);
        drop(res.reader(0, Duration::from_millis(10)));
        assert!(!c2.load(Relaxed));
        // orphan sweep cancels it after the grace time
        let jobs = Jobs::default();
        jobs.put(res);
        jobs.sweep(Duration::from_millis(0), Duration::from_secs(60), 10);
        assert!(c2.load(Relaxed));
    }
}
