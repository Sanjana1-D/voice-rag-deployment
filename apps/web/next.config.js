/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // Lean production image: the Dockerfile copies only .next/standalone +
  // .next/static, not the full node_modules tree. See apps/web/Dockerfile.
  output: "standalone",
};

module.exports = nextConfig;
