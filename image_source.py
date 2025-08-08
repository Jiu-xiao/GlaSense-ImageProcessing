import glob
import os
import time

import numpy as np

MODE = 2  # 1: Real-Time USB Serial Data, 2: Load from file

# ---- Serial Param ----
SERIAL_PORT = 'COM11'
BAUDRATE = 2000000
TIMEOUT = 5
FRAME_WIDTH = 320
FRAME_HEIGHT = 240
BYTES_PER_PIXEL = 2
IMAGE_SIZE = FRAME_WIDTH * FRAME_HEIGHT * BYTES_PER_PIXEL
PACKET_SIZE = 54
DATA_SIZE = 48
PREFIX = 0xA5

SAMPLE_DIR = 'samples'


def rgb565_to_rgb888(img565):
    img565 = np.asarray(img565, dtype=np.uint16)
    r = ((img565 >> 11) & 0x1F).astype(np.uint8)
    g = ((img565 >> 5) & 0x3F).astype(np.uint8)
    b = (img565 & 0x1F).astype(np.uint8)
    r = (r << 3) | (r >> 2)
    g = (g << 2) | (g >> 4)
    b = (b << 3) | (b >> 2)
    img_rgb = np.dstack((r, g, b))
    return img_rgb


def get_image_frames():
    if MODE == 1:
        import serial
        import struct
        def crc8(data):
            crc = 0xFF
            for b in data:
                crc ^= b
                for _ in range(8):
                    if crc & 0x01:
                        crc = (crc >> 1) ^ 0x8C
                    else:
                        crc >>= 1
            return crc

        ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=TIMEOUT)
        total_packet_count = (IMAGE_SIZE + DATA_SIZE - 1) // DATA_SIZE
        try:
            while True:
                image_data = bytearray(IMAGE_SIZE)
                received_index = set()
                # ---- 找帧头 ----
                while True:
                    head = ser.read(1)
                    if len(head) == 0: continue
                    if head[0] != PREFIX: continue
                    rest = ser.read(PACKET_SIZE - 1)
                    if len(rest) != PACKET_SIZE - 1: continue
                    packet = head + rest
                    prefix, max_pkt_cnt, idx = struct.unpack_from("<BHH", packet, 0)
                    if crc8(packet[:-1]) != packet[-1]: continue
                    if idx != 0: continue
                    received_index.add(idx)
                    offset = idx * DATA_SIZE
                    image_data[offset:offset + DATA_SIZE] = packet[5:5 + DATA_SIZE]
                    break

                # ---- 收包 ----
                while len(received_index) < total_packet_count:
                    head = ser.read(1)
                    if len(head) == 0: continue
                    if head[0] != PREFIX: continue
                    rest = ser.read(PACKET_SIZE - 1)
                    if len(rest) != PACKET_SIZE - 1: continue
                    packet = head + rest
                    prefix, max_pkt_cnt, idx = struct.unpack_from("<BHH", packet, 0)
                    if crc8(packet[:-1]) != packet[-1]: continue
                    if idx in received_index: continue
                    offset = idx * DATA_SIZE
                    if offset >= IMAGE_SIZE: continue
                    copy_len = min(DATA_SIZE, IMAGE_SIZE - offset)
                    image_data[offset:offset + copy_len] = packet[5:5 + copy_len]
                    received_index.add(idx)

                if len(received_index) == total_packet_count:
                    img = np.frombuffer(image_data, dtype=np.uint16).reshape(FRAME_HEIGHT, FRAME_WIDTH)
                    img = img.byteswap()
                    img_rgb = rgb565_to_rgb888(img)
                    yield img_rgb
        finally:
            ser.close()
    elif MODE == 2:
        img_files = sorted(glob.glob(os.path.join(SAMPLE_DIR, "*.png")))
        while True:
            if not img_files:
                print("[INFO] No image files found, waiting...")
                time.sleep(1)
                continue
            for fname in img_files:
                from matplotlib import pyplot as plt
                img_rgb = plt.imread(fname)
                if img_rgb.dtype == np.float32 or img_rgb.max() <= 1.0:
                    img_rgb = (img_rgb * 255).astype(np.uint8)
                else:
                    img_rgb = img_rgb.astype(np.uint8)
                yield img_rgb
            time.sleep(0.3)
