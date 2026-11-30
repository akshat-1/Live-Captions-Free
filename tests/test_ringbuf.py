import threading

import numpy as np

from lcf.ringbuf import RingBuffer


def test_write_read_roundtrip():
    rb = RingBuffer(10)
    assert rb.write(np.arange(4, dtype=np.float32)) == 0
    assert rb.write(np.arange(4, 7, dtype=np.float32)) == 4
    x, start = rb.read(0, 7)
    assert start == 0 and x.tolist() == list(range(7))


def test_overflow_drops_oldest_and_reports_it():
    rb = RingBuffer(5)
    rb.write(np.arange(8, dtype=np.float32))        # 0..7, only 3..7 survive
    assert rb.oldest == 3 and rb.end == 8
    x, start = rb.read(0, 4)                         # reader at 0 fell behind
    assert start == 3 and x.tolist() == [3, 4, 5, 6]


def test_wraparound_and_independent_readers():
    rb = RingBuffer(6)
    for i in range(5):
        rb.write(np.array([i * 2, i * 2 + 1], dtype=np.float32))
    a, sa = rb.read(6, 3)
    b, sb = rb.read(8, 10)
    assert (sa, a.tolist()) == (6, [6, 7, 8])
    assert (sb, b.tolist()) == (8, [8, 9])


def test_block_larger_than_capacity_keeps_newest():
    rb = RingBuffer(4)
    rb.write(np.arange(10, dtype=np.float32))
    x, s = rb.read(0, 100)
    assert s == 6 and x.tolist() == [6, 7, 8, 9]


def test_memory_is_constant():
    rb = RingBuffer(1000)
    before = rb._buf.nbytes
    for _ in range(10_000):
        rb.write(np.ones(320, dtype=np.float32))
    assert rb._buf.nbytes == before and rb.end == 3_200_000


def test_wait_until_wakes_on_write():
    rb = RingBuffer(100)
    got = []
    t = threading.Thread(target=lambda: got.append(rb.wait_until(5, timeout=2)))
    t.start()
    rb.write(np.zeros(5, dtype=np.float32))
    t.join()
    assert got == [True]
