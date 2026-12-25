import argparse
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
import threading
import time
import traceback

from ..config import load_config, model_files
from ..shared.wire import MAX_BYTES, POLICY_ID, pack, unpack


MAX_BATCH_SIZE = 10


def main():
    p = argparse.ArgumentParser(description="Serve one hwm0 policy on a trusted local connection.")
    p.add_argument("--checkpoint", required=True, type=Path, help="RoboCasa365 model directory")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=46130)
    p.add_argument("--ready-file", type=Path, help="Write the bound port once the model is ready")
    p.add_argument("--batch-size", type=int, default=os.getenv("BATCH_SIZE", "2"))
    args = p.parse_args()
    if not 1 <= args.batch_size <= MAX_BATCH_SIZE:
        p.error(f"Choose --batch-size 1..{MAX_BATCH_SIZE}")
    if not args.checkpoint.is_dir():
        p.error("--checkpoint must be a RoboCasa365 model directory")
    from .model import Policy
    model = Policy(args.checkpoint)
    checkpoint, _, _ = model_files(args.checkpoint)
    queue = Queue(maxsize=128)
    identity = {"policy": POLICY_ID, "checkpoint": args.checkpoint.name, "size_bytes": checkpoint.stat().st_size,
                "config": load_config("policy.json"), "batch_size": args.batch_size}

    def worker():
        while True:
            batch = [queue.get()]
            end = time.monotonic() + 0.020
            while len(batch) < args.batch_size:
                try:
                    batch.append(queue.get(timeout=max(0., end - time.monotonic())))
                except Empty:
                    break
            try:
                ys = model.predict([x for x, f in batch])
                for (_, f), y in zip(batch, ys, strict=True):
                    f.set_result(y)
            except Exception as e:
                traceback.print_exc()
                for _, f in batch:
                    f.set_exception(e)

    class Handler(BaseHTTPRequestHandler):
        def send_body(self, data, mime):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/ready":
                return self.send_error(404)
            self.send_body(json.dumps(identity).encode(), "application/json")

        def do_POST(self):
            if self.path != "/action":
                return self.send_error(404)
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= MAX_BYTES:
                    return self.send_error(413)
                x = unpack(self.rfile.read(n))
                if set(x) != {"image", "lang", "state", "specified_state", "memory_images", "memory_frame_offsets",
                              "memory_control_step", "noise_seed"}:
                    raise ValueError("Invalid observation fields")
            except (ValueError, TypeError, KeyError) as e:
                return self.send_error(400, str(e))
            f = Future()
            try:
                queue.put_nowait((x, f))
            except Full:
                return self.send_error(503, "Queue is full")
            try:
                y = f.result()
            except Exception:
                return self.send_error(500, "Inference failed; see server log")
            self.send_body(pack(y), "application/msgpack")

        def log_message(self, *unused):
            pass

    threading.Thread(target=worker, daemon=True).start()
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        if args.ready_file:
            args.ready_file.write_text(f"{server.server_port}\n")
        print(f"READY: http://{args.host}:{server.server_port} ({args.checkpoint.name})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
