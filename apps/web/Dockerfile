# Multi-stage build for the Section 15 Next.js UI, matching
# docker-compose.yml's `web` service (build context: ./apps/web).
#
# IMPORTANT, and the reason this Dockerfile takes a build ARG rather than
# just reading an env var at container start: Next.js inlines every
# NEXT_PUBLIC_* variable into the client JS bundle at `next build` time,
# not at container runtime. Setting NEXT_PUBLIC_API_BASE_URL only via
# docker-compose.yml's `environment:` block (or `env_file:`) would
# silently have no effect on the already-built bundle — the same class of
# bug backend/Dockerfile's own comment documents being caught for the
# backend's `context: ./backend` vs `context: .` issue. Caught here before
# ever building this image, not after. This Dockerfile declares
# NEXT_PUBLIC_API_BASE_URL as a build ARG, and docker-compose.yml passes
# it via `build.args`, specifically so the value is baked in correctly at
# image-build time.

FROM node:20-alpine AS deps
WORKDIR /app
COPY package.json package-lock.json* ./
RUN npm ci

FROM node:20-alpine AS builder
WORKDIR /app
COPY --from=deps /app/node_modules ./node_modules
COPY . .

ARG NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
ENV NEXT_PUBLIC_API_BASE_URL=${NEXT_PUBLIC_API_BASE_URL}
ENV NEXT_TELEMETRY_DISABLED=1

RUN npm run build

FROM node:20-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production
ENV NEXT_TELEMETRY_DISABLED=1

RUN addgroup --system --gid 1001 nodejs && adduser --system --uid 1001 nextjs

# next.config.js sets output: "standalone" specifically so this stage can
# copy just the pruned server bundle + static assets, not the full
# node_modules tree.
COPY --from=builder /app/public ./public
COPY --from=builder --chown=nextjs:nodejs /app/.next/standalone ./
COPY --from=builder --chown=nextjs:nodejs /app/.next/static ./.next/static

USER nextjs
EXPOSE 3000
ENV PORT=3000
ENV HOSTNAME="0.0.0.0"

CMD ["node", "server.js"]
