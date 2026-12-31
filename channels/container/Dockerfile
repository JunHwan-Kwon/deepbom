ARG DEEPBOM_VERSION=2.10.2
FROM node:24.24.0-bookworm-slim@sha256:57701ab7c5e907b8a28c043c4ae5dad66156fc2016bc05602f07d688cf2c0202
ARG DEEPBOM_VERSION
RUN npm install --global --omit=dev "deepbom@${DEEPBOM_VERSION}" \
    && npm cache clean --force
USER node
WORKDIR /workspace
ENTRYPOINT ["deepbom"]
CMD ["--help"]
