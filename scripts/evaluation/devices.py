# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve simulator rendering devices from GPU UUIDs."""

import ctypes as c
from uuid import UUID


def egl_device(gpu_uuid):
    egl = c.CDLL("libEGL.so.1")
    egl.eglGetProcAddress.argtypes = [c.c_char_p]
    egl.eglGetProcAddress.restype = c.c_void_p

    def extension(name, *args):
        address = egl.eglGetProcAddress(name.encode())
        if not address:
            raise RuntimeError(f"EGL does not expose {name}; cannot bind {gpu_uuid}")
        return c.CFUNCTYPE(c.c_uint, *args)(address)

    devices = extension("eglQueryDevicesEXT", c.c_int, c.POINTER(c.c_void_p), c.POINTER(c.c_int))
    binary = extension("eglQueryDeviceBinaryEXT", c.c_void_p, c.c_int, c.c_int, c.c_void_p, c.POINTER(c.c_int))
    count, size = c.c_int(), c.c_int()
    if devices(0, None, c.byref(count)) and count.value:
        ids = (c.c_void_p * count.value)()
        if devices(count, ids, c.byref(count)):
            for i, device in enumerate(ids):
                buf = (c.c_ubyte * 16)()
                if binary(device, 0x335C, 16, buf, c.byref(size)) and size.value == 16:
                    if UUID(bytes=bytes(buf)) == UUID(gpu_uuid.removeprefix("GPU-")):
                        return i
    raise RuntimeError(f"No EGL renderer matched {gpu_uuid}")


def vulkan_device(gpu_uuid):
    import vulkan as vk

    app = vk.VkApplicationInfo(apiVersion=vk.VK_MAKE_VERSION(1, 1, 0))
    instance = vk.vkCreateInstance(vk.VkInstanceCreateInfo(pApplicationInfo=app), None)
    try:
        for index, device in enumerate(vk.vkEnumeratePhysicalDevices(instance)):
            ids = vk.VkPhysicalDeviceIDProperties()
            vk.vkGetPhysicalDeviceProperties2(device, vk.VkPhysicalDeviceProperties2(pNext=ids))
            if UUID(bytes=bytes(ids.deviceUUID)) == UUID(gpu_uuid.removeprefix("GPU-")):
                return index
    finally:
        vk.vkDestroyInstance(instance, None)
    raise RuntimeError(f"No Vulkan device matched {gpu_uuid}")
