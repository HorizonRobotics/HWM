# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from inspect import signature

from websockets.sync.client import connect

from hwm.utils.policy_interface import PolicyInterface

from .protocol import MAX_BYTES, pack, unpack


DIRECT = {"proxy": None} if "proxy" in signature(connect).parameters else {}


class Client:
    def __init__(self, url, timeout=900):
        self.socket = connect(url, max_size=MAX_BYTES, compression=None, open_timeout=15, **DIRECT)
        self.timeout = timeout
        try:
            self.interface = PolicyInterface(self._call({"op": "metadata"})["interface"])
        except BaseException:
            self.close()
            raise

    def _call(self, message):
        self.socket.send(pack(message))
        response = unpack(self.socket.recv(timeout=self.timeout))
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def predict(self, examples):
        """Return the full model trajectory for each observation, at the model action rate."""
        result = self._call({"op": "predict", "examples": examples})["actions"]
        self.interface.check_actions(result, len(examples))
        return result

    def close(self):
        self.socket.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
