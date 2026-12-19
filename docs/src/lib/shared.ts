export const appName = 'Aquaregia';
export const basePath = (process.env.NEXT_PUBLIC_BASE_PATH ?? '').replace(/\/$/, '');
export const docsRoute = '/docs';
export const docsImageRoute = `${basePath}/og/docs`;
export const docsContentRoute = `${basePath}/llms.mdx/docs`;

export const gitConfig = {
  user: 'minorcell',
  repo: 'aquaregia',
  branch: 'dev',
};

export const brandLogoUrl = `https://raw.githubusercontent.com/${gitConfig.user}/${gitConfig.repo}/${gitConfig.branch}/docs/public/brand/aquaregia-logo.svg`;
