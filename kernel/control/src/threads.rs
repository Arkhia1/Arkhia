use std::sync::atomic::{AtomicUsize, Ordering};

pub fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(4))
}

pub fn in_parallel<T: Sync, R: Send>(
    elements: &[T],
    threads: usize,
    computation: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let mut ranges: Vec<(usize, R)> = std::thread::scope(|reach| {
        let workers: Vec<_> = (0..threads.clamp(1, elements.len().max(1)))
            .map(|_| {
                reach.spawn(|| {
                    let mut completed = Vec::new();
                    loop {
                        let rank = next.fetch_add(1, Ordering::Relaxed);
                        let Some(element) = elements.get(rank) else {
                            return completed;
                        };
                        completed.push((rank, computation(element)));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| match worker.join() {
                Ok(completed) => completed,
                Err(panicked) => std::panic::resume_unwind(panicked),
            })
            .collect()
    });
    ranges.sort_by_key(|(rank, _)| *rank);
    ranges.into_iter().map(|(_, outcome)| outcome).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_and_result_do_not_depend_on_thread_count() {
        let elements: Vec<u64> = (0..97).collect();
        let square = |n: &u64| n * n + 1;
        let alone = in_parallel(&elements, 1, square);
        assert_eq!(alone, elements.iter().map(square).collect::<Vec<_>>());
        for threads in [2, 3, 8, 200] {
            assert_eq!(in_parallel(&elements, threads, square), alone);
        }
        assert!(in_parallel(&[] as &[u64], 4, square).is_empty());
    }
}
