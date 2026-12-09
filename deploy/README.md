# Deploying the NISAR Flood Mapper to Cloud Run

The app is served from a container that carries the 55 labelled chips, both
source checkpoints and the `reports/` tree, so it needs no network at runtime.

| | |
|---|---|
| Project | `nisar-flood-pfw-12382` |
| Region | `us-central1` |
| Image | `us-central1-docker.pkg.dev/nisar-flood-pfw-12382/nisar/flood-mapper` |
| Service | `nisar-flood-mapper` |

## Build context

The image needs files from two places: the app code lives on `feature/webapp`,
while `data/chips`, `data/labels` and `runs/*/seed0/best.pt` are gitignored and
exist only in a working checkout. `build_context.sh` assembles both into one
directory.

## Rebuild and redeploy

    deploy/build_context.sh /tmp/nisar-ctx
    cd /tmp/nisar-ctx
    docker buildx build --platform linux/amd64 -t "$IMAGE:v2" --push .
    gcloud run deploy nisar-flood-mapper --image "$IMAGE:v2" --region us-central1

`--platform linux/amd64` is required: Cloud Run does not run arm64 images, and
an Apple Silicon machine builds arm64 by default.

## Cost

The service holds one warm instance so there is no cold start during a demo.
That is the whole cost; idle time still bills for a held instance.

Scale to zero when the demo is over:

    gcloud run services update nisar-flood-mapper --region us-central1 --min-instances=0

Delete it outright:

    gcloud run services delete nisar-flood-mapper --region us-central1

## Notes

- `libexpat1` is installed because rasterio's bundled GDAL links against it and
  `python:3.12-slim` does not ship it.
- Streamlit runs with XSRF and CORS checks off: Cloud Run terminates TLS in
  front of the container and proxies to it.
- `NISAR_FLOOD_ROOT=/app` points the app at the baked-in copies of `data/`,
  `reports/` and `docs/` instead of a repo checkout.
