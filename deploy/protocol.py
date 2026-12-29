# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import msgpack
import numpy as np


MAX_BYTES = 16 * 1024 * 1024
DTYPES = {"|u1", "<f4"}


def _encode(value):
    if isinstance(value, np.ndarray) and value.dtype.str in DTYPES:
        return {"_array": value.dtype.str, "shape": value.shape, "data": value.tobytes()}
    raise TypeError("Unsupported policy payload")


def _decode(value):
    if "_array" not in value:
        return value
    if set(value) != {"_array", "shape", "data"} or value["_array"] not in DTYPES:
        raise ValueError("Invalid array type")
    shape = value["shape"]
    if not isinstance(shape, list) or len(shape) > 4 or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("Invalid array shape")
    dtype = np.dtype(value["_array"])
    data = value["data"]
    if not isinstance(data, bytes) or len(data) != math.prod(shape) * dtype.itemsize:
        raise ValueError("Invalid array data")
    return np.frombuffer(data, dtype=dtype).reshape(shape)


def pack(value):
    return msgpack.packb(value, use_bin_type=True, default=_encode)


def unpack(value):
    if not isinstance(value, bytes):
        raise ValueError("Expected a binary message")
    return msgpack.unpackb(value, raw=False, object_hook=_decode)
