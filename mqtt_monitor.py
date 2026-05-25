from datetime import datetime, UTC
import json
import logging
import signal
import sys
import random
import threading
import time
from collections import deque

import numpy as np
import paho.mqtt.client as mqtt

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

_stop_event = threading.Event()

WATCHDOG_INTERVAL = 60 * 1  # seconds between silence checks

# Per-device state
buffers: dict[str, deque] = {d: deque(maxlen=config.BUFFER_SIZE) for d in config.DEVICES}

now = time.time()
interval = WATCHDOG_INTERVAL  # 5 minutes in seconds

for device_id in config.DEVICES:
    start_time = now - (49 * interval)

    for i in range(50):
        buffers[device_id].append({
            "timestamp": start_time + (i * interval),
            "value": random.uniform(2, 8),
            "connected": 1
        })

last_seen: dict[str, float] = {d: time.time() for d in config.DEVICES}
predicting: dict[str, bool] = {d: False for d in config.DEVICES}
_lock = threading.Lock()


def hex_combine(start, end, data):
    output = ""
    for i in range(start, end):
        output += f"{data[i]:02X}"
    return output


def decode(hex_string, serial):
    # convert hex string -> byte array
    data = bytes.fromhex(hex_string)

    packet_len = len(data)
    output = {}

    # validate
    if packet_len == 23:

        # decode
        evc = data[0]

        bts = (
            f"{data[1]:02X}"
            f"{data[2]:02X}"
            f"{data[3]:02X}"
            f"{data[4]:02X}"
        )

        csq = data[5]

        ccid = hex_combine(6, 16, data)

        operator = int(data[9])

        lcid = data[16] + data[17]

        fv = f"{data[18]}.{data[19]}.{data[20]}"

        temp_nb = data[21] & 0x7F

        if data[21] >> 7:
            temp_nb *= -1

        tmp = float(f"{temp_nb}.{data[22]}")

        ccidT = "".join(str(int(data[i])) for i in range(6, 17))

        # output
        output["evc"] = evc
        output["bts"] = bts
        output["csq"] = csq
        output["ccid"] = ccid
        output["ccidT"] = ccidT
        output["serial"] = serial
        output["temp"] = tmp
        output["operator"] = operator
        output["lcid"] = lcid
        output["firmware"] = fv
        output["date"] = time.time()
        output["lat"] = 0.0
        output["lng"] = 0.0

    else:
        print("packet length is not correct!")

    return output

def predict_next(buf: deque) -> tuple[float, float]:
    """Return (predicted_value, predicted_timestamp) using linear regression on buf."""
    records = list(buf)
    timestamps = np.array([r["timestamp"] for r in records], dtype=float)
    values = np.array([r["value"] for r in records], dtype=float)

    coeffs = np.polyfit(timestamps, values, deg=1)
    poly = np.poly1d(coeffs)

    intervals = np.diff(timestamps)
    next_interval = float(np.median(intervals)) if len(intervals) > 0 else 1.0
    next_ts = timestamps[-1] + next_interval
    #next_val = float(poly(next_ts))
    next_val = np.clip(poly(next_ts), 2, 8)

    return next_val, next_ts


def on_connect(client: mqtt.Client, userdata, flags, reason_code, properties):
    if reason_code.is_failure:
        log.error("Failed to connect to broker: %s", reason_code)
        return
    log.info("Connected to broker %s:%d", config.BROKER_HOST, config.BROKER_PORT)
    for device_id in config.DEVICES:
        topic = config.SUBSCRIBE_TOPIC.format(device_id=device_id)
        client.subscribe(topic)
        log.info("Subscribed to %s", topic)

def on_connect_digi(client: mqtt.Client, userdata, flags, reason_code, properties):
    if reason_code.is_failure:
        log.error("Failed to connect to broker: %s", reason_code)
        return
    log.info("Connected to broker %s:%d", config.BROKER_HOST_DIGI, config.BROKER_PORT_DIGI)


def on_message(client: mqtt.Client, userdata, msg):
    # Extract device_id from topic: devices/<id>/events[/...]
    parts = msg.topic.split("/")
    device_id = parts[1] if len(parts) >= 2 else None

    if device_id not in config.DEVICES:
        return

    raw = msg.payload
    try:
        display = raw.decode("utf-8")
    except UnicodeDecodeError:
        display = raw.hex()

    print(f"[{device_id}] topic={msg.topic}  payload={display}", flush=True)

    # Try to parse as JSON for buffering/prediction
    try:
        parsed = decode(display, device_id)
        value = parsed.get("temp")
        timestamp = parsed.get("date", time.time())
    except (json.JSONDecodeError, UnicodeDecodeError):
        value = None
        timestamp = time.time()

    with _lock:
        last_seen[device_id] = time.time()
        if predicting[device_id]:
            log.info("Device %s is back online — stopping prediction", device_id)
            predicting[device_id] = False
        if value is not None:
            buffers[device_id].append({"timestamp": float(timestamp), "value": float(value)})
            print(buffers[device_id])


def watchdog(client: mqtt.Client, client1: mqtt.Client):
    while not _stop_event.is_set():
        _stop_event.wait(timeout=WATCHDOG_INTERVAL)
        now = time.time()
        with _lock:
            for device_id in config.DEVICES:
                silent_for = now - last_seen[device_id]
                buf = buffers[device_id]

                if silent_for < config.SILENCE_TIMEOUT:
                    continue
                if len(buf) < 2:
                    log.warning(
                        "Device %s is silent but buffer too small (%d records) to predict",
                        device_id,
                        len(buf),
                    )
                    continue

                if not predicting[device_id]:
                    log.info(
                        "Device %s silent for %.1f s — starting prediction",
                        device_id,
                        silent_for,
                    )
                    predicting[device_id] = True

                predicted_value, predicted_ts = predict_next(buf)
                
                dt = datetime.fromtimestamp(round(predicted_ts, 3), UTC)

                formatted = dt.strftime("%Y-%m-%d %H:%M:%S UTC")

                payload = json.dumps(
                    {
                        "imei": device_id,
                        "temperature": round(predicted_value, 6),
                        "dt": formatted,
                        "operator": 1,
                        "predicted": True,
                    }
                )
                topic = config.PUBLISH_TOPIC.format(device_id=device_id)
                client1.publish(topic, payload)
                log.info("Published prediction for %s → value=%.4f", device_id, predicted_value)

                # Append synthetic record so next prediction builds on it
                buf.append({"timestamp": predicted_ts, "value": predicted_value})


def _shutdown(signum, frame):
    log.info("Received signal %d — shutting down", signum)
    _stop_event.set()


def main():
    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    # connect old broker

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

    if config.BROKER_USER:
        client.username_pw_set(config.BROKER_USER, config.BROKER_PASS)

    client.on_connect = on_connect
    client.on_message = on_message

    client.connect(config.BROKER_HOST, config.BROKER_PORT, keepalive=60)

    # connect new broker

    client1 = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

    client1.on_connect = on_connect_digi

    client1.connect(config.BROKER_HOST_DIGI, config.BROKER_PORT_DIGI, keepalive=60)
    
    t = threading.Thread(target=watchdog, args=(client,client1,), daemon=True)
    t.start()

    log.info(
        "Monitoring %d device(s) — silence timeout: %ds",
        len(config.DEVICES),
        config.SILENCE_TIMEOUT,
    )

    client.loop_start()
    client1.loop_start()
    _stop_event.wait()
    log.info("Stopping MQTT client")
    client.loop_stop()
    client.disconnect()
    client1.loop_stop()
    client1.disconnect()
    log.info("Stopped")


if __name__ == "__main__":
    main()
