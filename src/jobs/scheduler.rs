//! Pure synchronous scheduling state machine for book jobs.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use crate::cache::BookKey;
use crate::engine::PageResult;
use crate::lrr::LrrSource;
use crate::render::{ImageFormat, RenderProfile};

pub(super) type PageId = (String, usize);

/// Pages the server renders in the background after the reader's page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RenderAhead {
    /// Next page to render.
    pub(super) from: usize,
    /// Last page of the window (inclusive).
    pub(super) to: usize,
    pub(super) lang: Option<String>,
    pub(super) format: ImageFormat,
}

pub(super) struct Job {
    pub(super) id: String,
    pub(super) key: BookKey,
    pub(super) source: LrrSource,
    pub(super) urls: Vec<String>,
    pub(super) results: Vec<Option<Arc<PageResult>>>,
    pub(super) seq: u64,
    /// `(seq, index)` of finished pages, one entry per index.
    pub(super) finished: Vec<(u64, usize)>,
    pub(super) focus: usize,
    pub(super) last_touch: Instant,
    /// Translation + typesetting settings from the latest `open_book`, `None` when the client sent none.
    pub(super) render: Option<Arc<RenderProfile>>,
    pub(super) render_ahead: Option<RenderAhead>,
}

impl Job {
    pub(super) fn done(&self) -> usize {
        self.results.iter().flatten().count()
    }

    pub(super) fn touch(&mut self, focus: Option<usize>) {
        self.last_touch = Instant::now();
        if let Some(f) = focus {
            self.focus = f;
        }
    }

    pub(super) fn set_result(&mut self, index: usize, result: Arc<PageResult>) {
        self.seq += 1;
        self.finished.retain(|e| e.1 != index);
        self.finished.push((self.seq, index));
        self.results[index] = Some(result);
    }
}

pub(super) enum Fetched {
    Fetching,
    Ready(Vec<u8>),
    Failed(&'static str),
}

#[derive(Default)]
pub(super) struct State {
    pub(super) jobs: Vec<Job>,
    /// Explicit page requests, front = newest, at most one per job.
    pub(super) explicit: VecDeque<PageId>,
    pub(super) fetched: HashMap<PageId, Fetched>,
    pub(super) inferring: Option<PageId>,
}

impl State {
    pub(super) fn job_mut(&mut self, id: &str) -> Option<&mut Job> {
        self.jobs.iter_mut().find(|j| j.id == id)
    }

    /// A reader asked for `index` of job `job_id` (or moved its focus there):
    /// that page goes to the front and the job's older explicit requests drop back
    /// to normal read-ahead, now centred on `index`. Returns false for an unknown job.
    pub(super) fn request_page(&mut self, job_id: &str, index: usize) -> bool {
        let Some(job) = self.job_mut(job_id) else {
            return false;
        };
        job.touch(Some(index));
        let pending = job.results.get(index).is_some_and(Option::is_none);
        self.explicit.retain(|p| p.0 != job_id);
        if pending {
            self.explicit.push_front((job_id.to_owned(), index));
        }
        true
    }

    pub(super) fn remove_job(&mut self, id: &str) {
        self.jobs.retain(|j| j.id != id);
        self.explicit.retain(|p| p.0 != id);
        self.fetched.retain(|p, _| p.0 != id);
    }

    /// Pages to read next, in priority order, at most `limit`.
    pub(super) fn upcoming(&self, limit: usize) -> Vec<PageId> {
        if limit == 0 {
            return Vec::new();
        }
        let mut out: Vec<PageId> = Vec::new();
        let mut seen: HashSet<PageId> = HashSet::new();
        for id in &self.explicit {
            let pending = self
                .jobs
                .iter()
                .find(|j| j.id == id.0)
                .is_some_and(|j| j.results.get(id.1).is_some_and(Option::is_none));
            if pending && seen.insert(id.clone()) {
                out.push(id.clone());
                if out.len() == limit {
                    return out;
                }
            }
        }
        let mut order: Vec<&Job> = self.jobs.iter().collect();
        order.sort_by_key(|j| Reverse(j.last_touch));
        for job in order {
            for index in focus_order(job.focus, job.results.len()) {
                if job.results[index].is_none() {
                    let id = (job.id.clone(), index);
                    if seen.insert(id.clone()) {
                        out.push(id);
                        if out.len() == limit {
                            return out;
                        }
                    }
                }
            }
        }
        out
    }
}

struct FocusOrder {
    total: usize,
    ahead: usize,
    back: usize,
    ahead_left: u8,
    emit_focus: Option<usize>,
}

impl Iterator for FocusOrder {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if let Some(focus) = self.emit_focus.take() {
            return Some(focus);
        }
        while self.ahead < self.total || self.back > 0 {
            if self.ahead_left > 0 && self.ahead < self.total {
                let page = self.ahead;
                self.ahead += 1;
                self.ahead_left -= 1;
                return Some(page);
            }
            self.ahead_left = 2;
            if self.back > 0 {
                self.back -= 1;
                return Some(self.back);
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = (self.total - self.ahead) + self.back + usize::from(self.emit_focus.is_some());
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for FocusOrder {}

/// Page order around a focus page: the focus, then two ahead per one back.
pub fn focus_order(focus: usize, total: usize) -> impl Iterator<Item = usize> {
    if total == 0 {
        FocusOrder {
            total: 0,
            ahead: 0,
            back: 0,
            ahead_left: 0,
            emit_focus: None,
        }
    } else {
        let focus = focus.min(total - 1);
        FocusOrder {
            total,
            ahead: focus + 1,
            back: focus,
            ahead_left: 2,
            emit_focus: Some(focus),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn test_job(id: &str, pages: usize) -> Job {
        Job {
            id: id.to_owned(),
            key: BookKey::new("http://lrr.test", id),
            source: LrrSource::new("http://lrr.test".to_owned(), None, reqwest::Client::new()),
            urls: (0..pages).map(|i| format!("/p/{i}")).collect(),
            results: vec![None; pages],
            seq: 0,
            finished: Vec::new(),
            focus: 0,
            last_touch: Instant::now(),
            render: None,
            render_ahead: None,
        }
    }

    #[test]
    fn newest_request_goes_first_and_older_ones_drop_back() {
        let mut state = State::default();
        state.jobs.push(test_job("book", 100));
        for page in 52..=58 {
            assert!(state.request_page("book", page));
        }
        assert_eq!(state.upcoming(1), vec![("book".to_owned(), 58)]);
        assert!(state.request_page("book", 59));
        let got: Vec<usize> = state.upcoming(8).iter().map(|p| p.1).collect();
        // Read-ahead around 59, forward-biased; 52..58 only as ordinary back pages.
        assert_eq!(got, vec![59, 60, 61, 58, 62, 63, 57, 64]);
        assert_eq!(state.explicit.len(), 1);
    }

    #[test]
    fn prefetch_keeps_the_focused_page_first() {
        let mut state = State::default();
        state.jobs.push(test_job("book", 100));
        state.request_page("book", 30);
        // What `Jobs::page` does for `PageIntent::Prefetch`: touch only.
        state.job_mut("book").expect("job").touch(None);
        let got: Vec<usize> = state.upcoming(4).iter().map(|p| p.1).collect();
        assert_eq!(got, vec![30, 31, 32, 29]);
    }

    #[test]
    fn newer_request_of_one_book_leaves_other_books_requests() {
        let mut state = State::default();
        state.jobs.push(test_job("a", 10));
        state.jobs.push(test_job("b", 10));
        state.request_page("a", 3);
        state.request_page("b", 5);
        state.request_page("a", 7);
        let got = state.upcoming(2);
        assert_eq!(got, vec![("a".to_owned(), 7), ("b".to_owned(), 5)]);
    }

    #[test]
    fn upcoming_respects_zero_limit() {
        let mut state = State::default();
        state.jobs.push(test_job("a", 10));
        state.request_page("a", 3);
        assert!(state.upcoming(0).is_empty());
    }

    #[test]
    fn focus_order_goes_two_ahead_one_back() {
        assert_eq!(
            focus_order(0, 6).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4, 5]
        );
        assert_eq!(
            focus_order(5, 10).collect::<Vec<_>>(),
            vec![5, 6, 7, 4, 8, 9, 3, 2, 1, 0]
        );
        assert_eq!(
            focus_order(9, 10).collect::<Vec<_>>(),
            vec![9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
        );
        assert_eq!(focus_order(20, 3).collect::<Vec<_>>(), vec![2, 1, 0]);
        assert_eq!(focus_order(0, 0).next(), None);
    }

    #[test]
    fn focus_order_covers_every_page_once() {
        for total in 1..20 {
            for focus in 0..total {
                let mut order: Vec<usize> = focus_order(focus, total).collect();
                assert_eq!(order[0], focus);
                order.sort_unstable();
                assert_eq!(order, (0..total).collect::<Vec<_>>(), "{focus}/{total}");
            }
        }
    }
}
