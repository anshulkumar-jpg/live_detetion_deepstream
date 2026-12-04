# Deployment and operations

## 1. Single GPU server (Docker Compose)

1. Install the NVIDIA driver and the NVIDIA Container Toolkit. Check that `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi` works.
2. Log in to NGC: `docker login nvcr.io` (username `$oauthtoken`, password = your NGC API key).
3. `python scripts/vms.py init` creates `.env` from `.env.example`, generates every secret that is still `CHANGE_ME` (JWT, Fernet key, command-signing key, publish token, database, admin password) and the Kafka / MediaMTX security files. It never overwrites an existing value, and works on Windows, Linux and macOS.
4. Put your model files in `./models`, matching the paths in `config/models/models.yaml`. The folder must be writable, because nvinfer caches the TensorRT engines it builds there.
5. Put a TLS certificate and key at `deploy/envoy/certs/tls.crt` and `tls.key`.
6. `python scripts/vms.py up --build` or directly `docker compose build && docker compose up -d`. Other commands: `vms.py status`, `logs`, `down`, `run` (start cameras and the live viewer), `rotate-key`. The `*.bat` files still work on Windows.
7. Validate the GPU, then benchmark, then register models (README, steps 1–3).

**DeepStream image and pyds version.** `docker/Dockerfile.worker` defaults to `nvcr.io/nvidia/deepstream:8.0-triton-multiarch` (needed for RTX 50xx / Blackwell) and the pyds v1.2.2 wheel (cp312). If your driver needs another DeepStream release, override both:

```bash
docker compose build --build-arg DS_IMAGE=... --build-arg PYDS_WHEEL_URL=... gpu-agent
```

**Ports.**

| Port | Use |
|---|---|
| 8443 | Envoy: API, `/hls/`, `/webrtc/` |
| 8554 | RTSP read |
| 8189/udp | WebRTC ICE |

Everything else (API, Kafka, PostgreSQL, MediaMTX control API) is only reachable inside the compose network.

**WebRTC from outside the host.** Set `WEBRTC_ADDITIONAL_HOSTS` in `.env` (comma separated, e.g. `127.0.0.1,localhost,10.0.0.5`) to the address(es) browsers use to reach this server. No machine-specific address is committed.

## 1b. A server without a GPU (CPU mode)

DeepStream needs an NVIDIA GPU. On a CPU-only server (for example an AWS `t3a.xlarge`) the stack can run the video
analysis on the CPU instead. It is **much slower**: about 2 to 3 analysed frames a second per stream on a few streams, and no
GPU tracker or NVENC. Use it for a demo or a small test, not for production load.

1. Skip the NVIDIA driver, the NVIDIA Container Toolkit and the NGC login. Docker and Docker Compose are enough.
2. `python3 scripts/vms.py init` (the new `.env` has `COMPOSE_PROFILES=cpu`). Then keep these values in `.env`:

   ```
   COMPOSE_PROFILES=cpu
   DEFAULT_MAX_STREAMS_PER_GPU=2     # streams the server may run (4 vCPU: 2 is realistic)
   CAMERAS_PER_WORKER=2
   CPU_PROCESS_FPS=5                 # frames a second analysed per stream (lower = less CPU)
   ```

3. Copy the model folders into `./models` (only the `.onnx` files are used in CPU mode) and build and start:

   ```bash
   docker compose build
   docker compose up -d
   ```

   The `cpu-agent` service (`docker/Dockerfile.cpu`) replaces `gpu-agent`. Switch back with `COMPOSE_PROFILES=gpu`.
4. Register the models and add streams exactly as in section 1.

What differs from the GPU worker: primary detector models only (posture and Re-ID models are skipped), every NVIDIA tracker is
replaced by ByteTrack, and the annotated video is encoded by `ffmpeg` (libx264) at `CPU_OUTPUT_WIDTH` pixels wide. Set `CPU_DEBUG=1` to
log how long each stage takes.

## 2. Security checklist

- Secrets come only from the environment (`.env`). Production startup refuses missing or weak secrets.
- RTSP credentials are Fernet-encrypted in PostgreSQL. Workers decrypt them in memory, and logs redact `user:pass@` from URLs.
- JWT with RBAC (admin, operator, viewer). Every write is recorded in `audit_logs`.
- Envoy terminates TLS (TLS 1.2 minimum) and blocks `/internal/*` from outside.
- There is no shared "internal admin token". Each service has its own secret with one purpose: `COMMAND_SIGNING_KEY` (scheduler signs, GPU agents verify), `MEDIAMTX_PUBLISH_TOKEN` (workers publish video, nothing else), `MEDIAMTX_API_PASSWORD` (API and scheduler call the MediaMTX control API), `MEDIAMTX_METRICS_PASSWORD` (Prometheus), and one Kafka login per service. Envoy removes `x-internal-token` / `x-service-token` from outside requests, and the API ignores them anyway.
- MediaMTX uses `authMethod: http`:
  - reading a stream requires a **camera-scoped video token** (5 min, see docs/API.md), re-checked against the user database on each request
  - publishing requires user `worker`, the publish token, a private source IP and the path `cam/<id>/processed`
  - the control API (port 9997) and metrics need their own logins; `pprof` is refused. Camera passwords are not written into MediaMTX: raw streams (which would) are off unless `ALLOW_RAW_STREAMS=true`.
- GPU nodes only run **signed** commands (HMAC-SHA256; node id and expiry are inside the signature; replays are refused) and refuse any model setting outside an allow-list. `custom-lib-path` must be inside `/opt/vms/lib`, which is built into the image.
- Envoy: TLS 1.2+, 5 MB request-body limit, local rate limits (strict on `/auth/token`), `/docs` and `/openapi.json` closed.
- Rotation of every key: `docs/SECRETS.md`. Data retention: `docs/DATA_RETENTION.md`.
- Docker Compose: Kafka is already secured (TLS + SCRAM logins + per-topic permissions). Run `python scripts/make_kafka_security.py` once; it creates the certificates in `deploy/kafka/certs/` and one password per service in `.env` (`start_services.bat` does this on the first start). The broker's `deploy/kafka/kafka-init.sh` creates the logins and permissions every time it starts, so the first start of Kafka takes about a minute longer.
- Every GPU node needs `COMMAND_SIGNING_KEY` (the same value as the scheduler) and `MEDIAMTX_PUBLISH_TOKEN`. Use at least 32 and 24 random characters.
- Containers: the API image runs as non-root. The GPU agent needs the NVIDIA runtime.

## 3. Operations

| Situation | What happens / what to do |
|---|---|
| Camera stuck in `PENDING_CAPACITY` | `status_reason` on the stream names the failing admission check. Add GPU capacity, raise limits after benchmarking, or stop other cameras. Retries are automatic. |
| Camera `RECONNECTING` | nvurisrcbin reconnects every `RTSP_RECONNECT_INTERVAL_S`. A stall watchdog (`SOURCE_STALL_TIMEOUT_S`, 20 s with no frames) marks the source, and source errors re-add only that source after a backoff. |
| Camera `FAILED` | Retried with exponential backoff (30 s up to 10 min). `status_reason` holds the last error. |
| Worker crash | The agent reports `WORKER_FAILED` immediately. A missed heartbeat (20 s) has the same effect. The scheduler marks the worker FAILED, re-admits its cameras on new workers and stops any surviving process. Healthy workers are not touched. |
| Model engine fails to load | `MODEL_LOAD_FAILED`: the version is marked FAILED and the model rolls back automatically to the last good version. Only cameras that use the model are rebuilt. |
| Manual rollback | `PUT /api/v1/models/{id}` with `{"activate_version":"1"}` |
| Scheduler restart | All state is in PostgreSQL. The next reconcile pass converges, and the standby takes over within about 5 s. |
| Kafka backlog | Detection events are sampled (`DETECTION_EVENT_INTERVAL_FRAMES`) and rate-limited (`EVENTS_MAX_PER_SECOND_PER_CAMERA`). Tune these rather than letting Kafka throttle video. |

**Retention.**

- Kafka: 24 h.
- PostgreSQL holds track-level rows only. Prune `detection_events` and `gpu_resource_metrics` with a cron job, or partition them by month for large fleets.

## 4. Before you go live on a server

1. In `.env` set `ENVIRONMENT=production` (the compose default when it is missing). Production start-up refuses missing or weak secrets.
2. Set `PUBLIC_BASE_URL` and `PUBLIC_RTSP_URL` to the address clients use, and `WEBRTC_ADDITIONAL_HOSTS` to the server's IP (comma separated) so browsers can reach WebRTC on 8189.
3. Use a real TLS certificate in `deploy/envoy/certs/` (`tls.crt`, `tls.key`).
4. Open only 8443/tcp (API and video through Envoy) and 8189/tcp+udp (WebRTC) in the firewall. Do not publish 5432, 9092 or 9997.
5. HLS/HTTP cameras: keep `STREAMMUX_LIVE_SOURCE=false`. RTSP cameras: set it to `true`.
6. Copy the model files into `./models` and run `scripts/register_models.py`. Run `scripts/benchmark.py` once and record the capacity, then raise `DEFAULT_MAX_STREAMS_PER_GPU` if the GPU allows.
7. Change the bootstrap admin password (`POST /api/v1/auth/password`) and keep `.env` at mode 600.
8. The live page (`scripts/live_viewer.py`, port 8080) is a local convenience tool and is not part of the compose stack. Run it on a trusted machine, or use the `video` URLs from the API behind Envoy.
