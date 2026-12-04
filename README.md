# DeepStream VMS Backend

Add a live video stream by its address and run GPU detection on it. It uses NVIDIA DeepStream for video and AI, Kafka for events, FastAPI for the API, PostgreSQL for state, and MediaMTX for live video.

Accepted stream addresses (the type is detected from the address): RTSP, RTMP, HLS (`.m3u8`) and HTTP/MJPEG.

> **Capacity:** how many streams can run at the same time depends on your GPU. Until a benchmark result is recorded, the scheduler admits at most `DEFAULT_MAX_STREAMS_PER_GPU` streams (8 by default). Streams over the limit wait in `PENDING_CAPACITY`.

## Architecture

```
Client ──HTTPS──▶ Envoy ──▶ FastAPI (control plane) ──▶ PostgreSQL (desired + actual state)
                                │
                                ▼
                       Scheduler (GPU admission control, leader-elected)
                                │ pipeline.commands (Kafka)
                                ▼
                 GPU node agent ──▶ worker processes (DeepStream pipeline, 2 streams each)
   stream ─▶ source ─▶ nvstreammux ─▶ nvinfer ─▶ nvtracker ─▶ nvdsosd ─▶ NVENC ─▶ MediaMTX ─▶ HLS/WebRTC
                                         └─▶ Kafka: detection.events · pipeline.events · worker.heartbeat
```

| Part | Files |
|---|---|
| API and scheduler | `app/` (`app/api/v1/streams.py`, `app/services/scheduler.py`, `app/services/model_router.py`) |
| GPU node agent and DeepStream workers | `worker/agent.py`, `worker/runner.py`, `worker/pipeline/` |
| Live video | MediaMTX (`deploy/mediamtx`), `app/services/mediamtx.py` |
| Gateway | Envoy (`deploy/envoy`) |

### Key design decisions

- **One worker = one OS process with up to `CAMERAS_PER_WORKER` streams (default 2).** A crash only affects that worker's streams.
- **Streams with the same models share a worker.** A stream with a different model set never reloads another stream's TensorRT engines.
- **Changes never interrupt other streams.** Adding or removing a stream only touches that stream's source in the running pipeline.
- **The scheduler reconciles from the database** every 2 s, so lost messages, restarts and crashes heal by themselves.
- **Kafka never blocks video.** Events are sampled and rate-limited; if the producer queue is full, events are dropped and counted.
- **HLS and HTTP sources** need `STREAMMUX_LIVE_SOURCE=false` (the compose default). They deliver a whole segment at once, and live-source mode would drop most of those frames. Set it to `true` for RTSP cameras.
- **HTTP/MJPEG cameras** are decoded by a dedicated source (`souphttpsrc → multipartdemux → nvjpegdec`), because `uridecodebin` cannot play them.

## Quick start (single GPU server, Docker Compose)

No NVIDIA GPU? Set `COMPOSE_PROFILES=cpu` in `.env` to run the analysis on the CPU (slow, a few streams): see `docs/DEPLOYMENT.md`, section 1b.

Prerequisites: NVIDIA driver, Docker, [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/), and NGC access for the DeepStream base image. Full steps: `docs/DEPLOYMENT.md`.

```bash
python scripts/vms.py init          # creates .env, generates every secret, Kafka certificates and logins
mkdir -p models                     # put the ONNX/engine/label files from config/models/models.yaml here
# put a TLS certificate and key at deploy/envoy/certs/tls.crt and tls.key
docker compose build
docker compose up -d
python scripts/register_models.py --api https://HOST:8443 --user admin config/models/models.yaml
python scripts/add_stream.py "https://example.com/camera/playlist.m3u8"   # asks which model to run
python scripts/live_viewer.py       # live page with the annotated video on http://localhost:8080
```

On Windows, `run_all.bat` starts everything and the live viewer; `add_stream.bat` and `delete_stream.bat` add and remove streams.

Using the API directly:

```bash
TOKEN=$(curl -sk -X POST https://HOST:8443/api/v1/auth/token -H 'content-type: application/json' \
        -d '{"username":"admin","password":"..."}' | jq -r .access_token)
curl -sk -X POST https://HOST:8443/api/v1/streams -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' \
     -d '{"id":"CAM_101","name":"Gate","stream_url":"rtsp://user:pass@10.0.0.5/stream1","stream_mode":"annotated"}'
curl -sk -X POST https://HOST:8443/api/v1/streams/CAM_101/models -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' \
     -d '{"models":[{"model_id":"vehicle_detection"}]}'
curl -sk -X POST https://HOST:8443/api/v1/streams/CAM_101/start -H "Authorization: Bearer $TOKEN"
curl -sk https://HOST:8443/api/v1/streams/CAM_101/video -H "Authorization: Bearer $TOKEN"   # HLS / WebRTC URLs
```

The API reference is in `docs/API.md`. The interactive `/docs` page is only served when `ENVIRONMENT` is not `production`.

## Checks

```bash
pip install -r requirements-dev.txt
ruff check .
```

CI (`.github/workflows/ci.yml`) runs lint, a migration check against PostgreSQL, pip-audit and Trivy, the image builds, and the compose and Envoy validation on every push.

## Docs

| Document | Contents |
|---|---|
| `docs/API.md` and `docs/openapi.json` | API reference |
| `docs/DEPLOYMENT.md` | Server setup, security checklist, operations |
| `docs/SECRETS.md` | Where each secret is used and how to rotate it |
| `docs/DATA_RETENTION.md` | Retention of stored data |
| `docs/BENCHMARK.md` | Capacity measurement procedure |
