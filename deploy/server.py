# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve an HWM policy over WebSocket."""

import argparse
import logging
import time
from concurrent.futures import Future
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Thread

from .cli import add_model_args, batch_size
from .protocol import MAX_BYTES, pack, unpack


class BatchQueue:
    def __init__(self, engine, max_batch, wait):
        self.engine, self.max_batch, self.wait = engine, max_batch, wait
        self.queue = Queue(maxsize=128)
        Thread(target=self.consume, daemon=True).start()

    def submit(self, examples):
        if not isinstance(examples, list) or not 1 <= len(examples) <= self.max_batch:
            raise ValueError(f"Send 1..{self.max_batch} examples per request")
        examples = [self.engine.prepare(x) for x in examples]
        future = Future()
        try:
            self.queue.put_nowait((examples, future))
        except Full:
            raise ValueError("Policy request queue is full") from None
        return future.result()

    def consume(self):
        pending = None
        while True:
            examples, future = self.queue.get() if pending is None else pending
            pending = None
            batch = [(examples, future)]
            count = len(examples)
            end = time.monotonic() + self.wait
            while count < self.max_batch:
                try:
                    request = self.queue.get(timeout=max(0.0, end - time.monotonic()))
                except Empty:
                    break
                if count + len(request[0]) > self.max_batch:
                    pending = request
                    break
                count += len(request[0])
                batch.append(request)
            try:
                output = self.engine.predict_prepared([obs for examples, _ in batch for obs in examples])
            except Exception as exc:
                logging.exception("Inference failed")
                for _, future in batch:
                    future.set_exception(exc)
            else:
                start = 0
                for examples, future in batch:
                    end = start + len(examples)
                    future.set_result(output[start:end])
                    start = end


def make_server(engine, host, port, max_batch, wait=.020):
    from websockets.sync.server import serve

    queue = BatchQueue(engine, max_batch, wait)

    def handler(ws):
        for frame in ws:
            try:
                message = unpack(frame)
                if message["op"] == "metadata":
                    response = {"interface": engine.config["interface"], "max_batch": max_batch}
                elif message["op"] == "predict":
                    response = {"actions": queue.submit(message["examples"])}
                else:
                    raise ValueError("Unknown HWM policy operation")
            except Exception as exc:
                response = {"error": f"{type(exc).__name__}: {exc}"}
            ws.send(pack(response))

    return serve(handler, host, port, max_size=MAX_BYTES, compression=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=46130)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=batch_size, default=2)
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    from hwm import HWM0Pipeline

    engine = HWM0Pipeline.from_pretrained(args.model, args.device, robot=args.robot, arms=args.arms)
    with make_server(engine, args.host, args.port, args.batch_size) as server:
        port = server.socket.getsockname()[1]
        if args.ready_file:
            args.ready_file.write_text(f"{port}\n", encoding="utf-8")
        print(f"READY ws://{args.host}:{port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
