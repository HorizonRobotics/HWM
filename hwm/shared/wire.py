import msgpack
import numpy as np

POLICY_ID = "hwm0"
MAX_BYTES = 16 * 1024 * 1024
DTYPES = {"|u1", "<f4", "|b1"}


def _encode(value):
    if isinstance(value, np.ndarray) and value.dtype.str in DTYPES:
        return {"_array": value.dtype.str, "shape": value.shape, "data": value.tobytes()}
    raise TypeError("Unsupported policy payload")


def _decode(x):
    if "_array" not in x:
        return x
    if set(x) != {"_array", "shape", "data"} or x["_array"] not in DTYPES:
        raise ValueError("Invalid array type")
    shape = x["shape"]
    if not isinstance(shape, list) or len(shape) > 5 or any(type(d) != int or d < 0 or d > MAX_BYTES for d in shape):
        raise ValueError("Invalid array dimensions")
    return np.frombuffer(x["data"], dtype=x["_array"]).reshape(shape)


def pack(x):
    return msgpack.packb(x, default=_encode, use_bin_type=True)


def unpack(body):
    if len(body) > MAX_BYTES:
        raise ValueError("Policy request exceeds size limit")
    return msgpack.unpackb(body, raw=False, object_hook=_decode)
