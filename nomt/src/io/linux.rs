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
    let mut retries = VecDeque::<IoPacket>::new();

    let ring = IoUring::<squeue::Entry, cqueue::Entry>::builder()
        .setup_single_issuer()
        .build(RING_CAPACITY);
    // The ring lives only inside this `match`. A request holds a buffer from the page pool, so
    // the page pool must outlive the ring: dropping it first would be a use-after-free.
    let failure = match ring {
        Ok(mut ring) => drive_ring(&mut ring, &mut pending, &mut retries, &command_rx).err(),
        Err(error) => Some(error),
    };

    if let Some(error) = failure {
        fail_requests(error, pending, retries, command_rx, &page_pool);
    }
}

/// Serve requests on the ring until the I/O pool shuts down.
///
/// Returns an error when the ring can no longer be used. `pending` then holds the requests that
/// were handed to the ring and not completed, and `retries` those waiting to be resubmitted.
fn drive_ring(
    ring: &mut IoUring<squeue::Entry, cqueue::Entry>,
    pending: &mut Slab<PendingIo>,
    retries: &mut VecDeque<IoPacket>,
    command_rx: &Receiver<IoPacket>,
) -> std::io::Result<()> {
    let (submitter, mut submit_queue, mut complete_queue) = ring.split();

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
            return Ok(());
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

        let wait = if pending.len() == MAX_IN_FLIGHT { 1 } else { 0 };

        // Do submit handling EINTR.
        loop {
            match submitter.submit_and_wait(wait) {
                Ok(_submitted) => break,
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => (),
                Err(error) => return Err(error),
            }
        }
    }
}

/// Answer every request with an error, those in hand and those still to come, until the I/O pool
/// shuts down.
///
/// A request that nobody answers leaves its sender waiting forever: the completion channel of a
/// handle does not close when a worker goes away.
fn fail_requests(
    error: std::io::Error,
    pending: Slab<PendingIo>,
    retries: VecDeque<IoPacket>,
    command_rx: Receiver<IoPacket>,
    page_pool: &PagePool,
) {
    let fail = |command: IoCommand, completion_sender: Sender<CompleteIo>| {
        let result = Err(std::io::Error::new(
            error.kind(),
            format!("the I/O worker stopped: {error}"),
        ));
        let _ = completion_sender.send(CompleteIo { command, result });
    };

    for (_, pending_io) in pending {
        fail(
            detach_buffer(pending_io.command, page_pool),
            pending_io.completion_sender,
        );
    }
    for packet in retries {
        fail(packet.command, packet.completion_sender);
    }
    for packet in command_rx {
        fail(packet.command, packet.completion_sender);
    }
}

/// Take the buffer of a request that was handed to the ring out of circulation.
///
/// The kernel may still read or write that buffer after the ring is closed. Handing it back
/// with the completion would let it be recycled for another page in the meantime. So the buffer
/// is leaked, and the completion of a request that owned its buffer carries another one.
fn detach_buffer(command: IoCommand, page_pool: &PagePool) -> IoCommand {
    let kind = match command.kind {
        IoKind::Read(fd, pn, page) => {
            std::mem::forget(page);
            IoKind::Read(fd, pn, page_pool.alloc_fat_page())
        }
        IoKind::Write(fd, pn, page) => {
            std::mem::forget(page);
            IoKind::Write(fd, pn, page_pool.alloc_fat_page())
        }
        IoKind::WriteArc(fd, pn, page) => {
            std::mem::forget(page.clone());
            IoKind::WriteArc(fd, pn, page)
        }
        IoKind::WriteShared(fd, pn, page) => {
            std::mem::forget(page.clone());
            IoKind::WriteShared(fd, pn, page)
        }
    };
    IoCommand {
        kind,
        user_data: command.user_data,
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
    use super::{completion_result, IoKind, IoKindResult, PagePool, PAGE_SIZE};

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
