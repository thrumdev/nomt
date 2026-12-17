use super::{CompleteIo, IoCommand, IoKind, IoKindResult, IoPacket, PagePool, PAGE_SIZE};
use crossbeam_channel::{Receiver, Sender, TryRecvError};
use io_uring::{cqueue, opcode, squeue, types, IoUring};
use slab::Slab;
use std::collections::VecDeque;
use threadpool::ThreadPool;

const RING_CAPACITY: u32 = 1024;

// max number of inflight requests is bounded by the slab.
const MAX_IN_FLIGHT: usize = RING_CAPACITY as usize;

pub fn check_iou_permissions() -> super::IoUringPermission {
    let maybe_ring = IoUring::<squeue::Entry, cqueue::Entry>::builder()
        .setup_single_issuer()
        .build(RING_CAPACITY);

    match maybe_ring {
        // EPERM -> PermissionDenied
        // https://doc.rust-lang.org/stable/src/std/sys/pal/unix/mod.rs.html#278
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            super::IoUringPermission::Denied
        }
        Err(e) if e.kind() == std::io::ErrorKind::InvalidInput => {
            println!("
                The device has permission to use io_uring, but does not support the flags required
                for io_uring_setup.  NOMT uses the IORING_SETUP_SINGLE_ISSUER flag for io_uring which
                was introduced in linux 6.0. Please update your kernel to at least version 6.0
                to use NOMT with io_uring.
            ");
            // Note that support for IORING_SETUP_SINGLE_ISSUER was added in linux 6.0.  A 5.x kernel will throw EINVAL on .build()
            super::IoUringPermission::NotSupported
        }
        _ => super::IoUringPermission::Allowed,
    }
}

struct PendingIo {
    command: IoCommand,
    completion_sender: Sender<CompleteIo>,
}

pub fn start_io_worker(
    page_pool: PagePool,
    io_workers_tp: &ThreadPool,
    io_workers: usize,
) -> Sender<IoPacket> {
    // main bound is from the pending slab.
    let (command_tx, command_rx) = crossbeam_channel::unbounded();

    start_workers(page_pool, io_workers_tp, command_rx, io_workers);

    command_tx
}

fn start_workers(
    page_pool: PagePool,
    io_workers_tp: &ThreadPool,
    command_rx: Receiver<IoPacket>,
    io_workers: usize,
) {
    for _ in 0..io_workers {
        io_workers_tp.execute({
            let page_pool = page_pool.clone();
            let command_rx = command_rx.clone();
            move || run_worker(page_pool, command_rx)
        });
    }
}

fn run_worker(page_pool: PagePool, command_rx: Receiver<IoPacket>) {
    let mut pending: Slab<PendingIo> = Slab::with_capacity(MAX_IN_FLIGHT);

    let mut ring = IoUring::<squeue::Entry, cqueue::Entry>::builder()
        .setup_single_issuer()
        .build(RING_CAPACITY)
        .expect("Error building io_uring");

    let (submitter, mut submit_queue, mut complete_queue) = ring.split();
    let mut retries = VecDeque::<IoPacket>::new();

    // Indicates whether the worker detected that it should shutdown.
    let mut shutdown = false;

    loop {
        // 1. process completions.
        if !pending.is_empty() {
            complete_queue.sync();
            while let Some(completion_event) = complete_queue.next() {
                if pending.get(completion_event.user_data() as usize).is_none() {
                    continue;
                }
                let PendingIo {
                    command,
                    completion_sender,
                } = pending.remove(completion_event.user_data() as usize);

                let io_uring_res = completion_event.result();

                let result = match completion_result(&command.kind, io_uring_res) {
                    IoKindResult::Ok => Ok(()),
                    IoKindResult::Err => Err(std::io::Error::from_raw_os_error(io_uring_res.abs())),
                    IoKindResult::Retry => {
                        retries.push_back(IoPacket {
                            command,
                            completion_sender,
                        });
                        continue;
                    }
                };

                let complete = CompleteIo { command, result };
                let _ = completion_sender.send(complete);
            }
        } else if shutdown {
            // No pending IOs and we are shutting down. That means we can exit the worker.
            //
            // Why the `drop` here? Well, recall that the iou accepts commands parametrized with
            // buffers. These buffers are allocated in the page pool. If the page pool is dropped
            // before the ring is dropped, then that's a use-after-free.
            //
            // So in other words, we plumb `page_pool` all the way here and drop it here only to
            // ensure safety.
            drop(page_pool);
            return;
        }

        // 2. accept new I/O requests when slab has space & submission queue is not full.
        let mut to_submit = false;

        submit_queue.sync();
        while pending.len() < MAX_IN_FLIGHT && !submit_queue.is_full() {
            let next_io = if !retries.is_empty() {
                // re-apply partially failed reads and writes
                // unwrap: known not empty
                retries.pop_front().unwrap()
            } else if pending.is_empty() {
                // block on new I/O if nothing in-flight.
                match command_rx.recv() {
                    Ok(command) => command,
                    Err(_) => {
                        shutdown = true;
                        break;
                    }
                }
            } else {
                match command_rx.try_recv() {
                    Ok(command) => command,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        shutdown = true;
                        break;
                    }
                }
            };

            to_submit = true;
            let pending_index = pending.insert(PendingIo {
                command: next_io.command,
                completion_sender: next_io.completion_sender,
            });

            let entry = submission_entry(&mut pending.get_mut(pending_index).unwrap().command)
                .user_data(pending_index as u64);

            // unwrap: known not full
            unsafe { submit_queue.push(&entry).unwrap() };
        }

        // 3. submit all together.
        if to_submit {
            submit_queue.sync();
        }

        // With I/O in flight and nothing new to submit, block for a completion: polling with
        // zero submissions keeps the CPU from the kernel's direct I/O completion work.
        let idle = !to_submit && !pending.is_empty();
        let wait = if idle || pending.len() == MAX_IN_FLIGHT {
            1
        } else {
            0
        };

        // Do submit handling EINTR.
        loop {
            match submitter.submit_and_wait(wait) {
                Ok(_submitted) => break,
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => (),
                other @ Err(_) => panic!("unexpected error: {:?}", other),
            }
        }
    }
}

fn submission_entry(command: &mut IoCommand) -> squeue::Entry {
    match command.kind {
        IoKind::Read(fd, page_index, ref mut page) => {
            opcode::Read::new(types::Fd(fd), page.as_mut_ptr(), PAGE_SIZE as u32)
                .offset(page_index * PAGE_SIZE as u64)
                .build()
        }
        IoKind::Write(fd, page_index, ref page) => {
            opcode::Write::new(types::Fd(fd), page.as_ptr(), PAGE_SIZE as u32)
                .offset(page_index * PAGE_SIZE as u64)
                .build()
        }
        IoKind::WriteArc(fd, page_index, ref page) => {
            let page: &[u8] = &*page;
            opcode::Write::new(types::Fd(fd), page.as_ptr(), PAGE_SIZE as u32)
                .offset(page_index * PAGE_SIZE as u64)
                .build()
        }
        IoKind::WriteShared(fd, page_index, ref page) => {
            let page: &[u8; PAGE_SIZE] = page.as_ref().as_ref();
            opcode::Write::new(types::Fd(fd), page.as_ptr(), PAGE_SIZE as u32)
                .offset(page_index * PAGE_SIZE as u64)
                .build()
        }
    }
}

/// Classifies the result of a completion.
///
/// io_uring never uses errno to pass back error information. Instead, the result is what the
/// equivalent system call would have returned in case of success, and `-errno` in case of error.
fn completion_result(kind: &IoKind, io_uring_res: i32) -> IoKindResult {
    if io_uring_res >= 0 {
        kind.get_result(io_uring_res as isize)
    } else if io_uring_res == -libc::EINTR {
        IoKindResult::Retry
    } else {
        IoKindResult::Err
    }
}

#[cfg(test)]
mod tests {
    use super::{completion_result, IoKind, IoKindResult, PagePool, MAX_IN_FLIGHT, PAGE_SIZE};
    use crate::io::{start_io_pool, CompleteIo, IoCommand, IoHandle, IoPool};
    use std::{io::Write as _, os::fd::AsRawFd, time::Duration};

    // Reads on a pipe complete only when the test writes, so the test decides when the worker
    // has I/O in flight.
    fn read(pool: &IoPool, pipe: &std::io::PipeReader, user_data: u64) -> IoCommand {
        let page = pool.page_pool().alloc_fat_page();
        IoCommand {
            kind: IoKind::Read(pipe.as_raw_fd(), 0, page),
            user_data,
        }
    }

    fn complete(io: &IoHandle) -> CompleteIo {
        let complete = io.receiver().recv_timeout(Duration::from_secs(30)).unwrap();
        complete.result.as_ref().unwrap();
        complete
    }

    #[test]
    fn idle_worker_waits_for_in_flight_completion() {
        let mut pool = start_io_pool(1, PagePool::new());
        let io = pool.make_handle();
        let (a_rx, mut a_tx) = std::io::pipe().unwrap();
        let (b_rx, mut b_tx) = std::io::pipe().unwrap();
        b_tx.write_all(&[2; PAGE_SIZE]).unwrap();

        io.send(read(&pool, &a_rx, 1)).unwrap();
        // Let the worker submit A and find nothing more to submit.
        std::thread::sleep(Duration::from_millis(100));
        io.send(read(&pool, &b_rx, 2)).unwrap();
        // The cost of waiting: B is readable, but the lone worker sleeps until A completes.
        assert!(io
            .receiver()
            .recv_timeout(Duration::from_millis(100))
            .is_err());

        a_tx.write_all(&[1; PAGE_SIZE]).unwrap();
        for _ in 0..2 {
            let CompleteIo { command, .. } = complete(&io);
            let user_data = command.user_data;
            assert_eq!(command.kind.unwrap_buf()[..], [user_data as u8; PAGE_SIZE]);
        }
        pool.shutdown();
    }

    #[test]
    fn full_queue_drains() {
        const READS: usize = MAX_IN_FLIGHT + 100;
        let mut pool = start_io_pool(1, PagePool::new());
        let io = pool.make_handle();
        let (rx, mut tx) = std::io::pipe().unwrap();

        for i in 0..READS {
            io.send(read(&pool, &rx, i as u64)).unwrap();
        }
        for i in 0..READS {
            tx.write_all(&[i as u8; PAGE_SIZE]).unwrap();
        }
        for _ in 0..READS {
            let page = complete(&io).command.kind.unwrap_buf();
            assert!(page.iter().all(|byte| *byte == page[0]));
        }
        pool.shutdown();
    }

    #[test]
    fn short_read_is_retried() {
        let mut pool = start_io_pool(1, PagePool::new());
        let io = pool.make_handle();
        let (rx, mut tx) = std::io::pipe().unwrap();

        io.send(read(&pool, &rx, 0)).unwrap();
        tx.write_all(&[1; 100]).unwrap();
        // Let the short read complete, so the next write lands on the retry.
        std::thread::sleep(Duration::from_millis(100));
        assert!(io.try_recv().is_err());
        tx.write_all(&[2; PAGE_SIZE]).unwrap();

        assert_eq!(complete(&io).command.kind.unwrap_buf()[..], [2; PAGE_SIZE]);
        pool.shutdown();
    }

    #[test]
    fn shutdown_waits_for_in_flight_io() {
        let mut pool = start_io_pool(3, PagePool::new());
        let io = pool.make_handle();
        let (rx, mut tx) = std::io::pipe().unwrap();

        io.send(read(&pool, &rx, 0)).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        let writer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            tx.write_all(&[1; PAGE_SIZE]).unwrap();
        });
        // Disconnects the workers while one of them sleeps on the read.
        pool.shutdown();

        io.try_recv().unwrap().result.unwrap();
        writer.join().unwrap();
    }

    fn set_errno(errno: i32) {
        unsafe { *libc::__errno_location() = errno };
    }

    #[test]
    fn completion_error_does_not_depend_on_errno() {
        let kind = IoKind::Read(0, 0, PagePool::new().alloc_fat_page());

        set_errno(libc::EINTR);
        assert!(matches!(
            completion_result(&kind, -libc::EIO),
            IoKindResult::Err
        ));

        set_errno(libc::EIO);
        assert!(matches!(
            completion_result(&kind, -libc::EINTR),
            IoKindResult::Retry
        ));

        assert!(matches!(
            completion_result(&kind, PAGE_SIZE as i32),
            IoKindResult::Ok
        ));
    }
}
