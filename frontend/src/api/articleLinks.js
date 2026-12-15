const APPROVED_ARTICLE_DOMAINS = [
  'reuters.com',
  'apnews.com',
  'bbc.com',
  'bbc.co.uk',
  'npr.org',
  'snopes.com',
  'politifact.com',
  'factcheck.org',
  'fullfact.org',
];

export function validateArticleUrl(value) {
  let url;
  try {
    url = new URL(String(value || '').trim());
  } catch {
    throw new Error("Link isn't valid. Enter a complete HTTPS article link.");
  }

  const hostname = url.hostname.toLowerCase().replace(/\.$/, '');
  const hasPublicHost = hostname.includes('.')
    && hostname !== 'localhost'
    && !hostname.endsWith('.localhost')
    && !hostname.endsWith('.local')
    && !hostname.endsWith('.internal')
    && !/^\d{1,3}(\.\d{1,3}){3}$/.test(hostname)
    && !hostname.startsWith('[');

  if (
    url.protocol !== 'https:'
    || url.username
    || url.password
    || url.port
    || !hasPublicHost
  ) {
    throw new Error("Link isn't valid. Enter a complete HTTPS article link.");
  }

  const isApproved = APPROVED_ARTICLE_DOMAINS.some(
    (domain) => hostname === domain || hostname.endsWith(`.${domain}`),
  ) || hostname.endsWith('.org')
    || hostname.endsWith('.edu')
    || hostname.endsWith('.gov')
    || /\.(ac|edu|gov)\.[a-z]{2}$/.test(hostname);
  if (!isApproved) {
    throw new Error(
      "Link isn't available. Use an article from a supported publisher, organization, or educational website.",
    );
  }

  url.hostname = hostname;
  return url;
}
