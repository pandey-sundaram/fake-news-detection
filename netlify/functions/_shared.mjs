export const STOP_WORDS = new Set([
  'is', 'the', 'of', 'and', 'to', 'a', 'in', 'that', 'it', 'for', 'on',
  'with', 'as', 'this', 'was', 'at', 'by', 'an', 'be', 'from', 'are',
  'were', 'has', 'have', 'had', 'will', 'would', 'can', 'could', 'about',
  'across', 'every', 'all', 'over', 'announces', 'announce', 'new',
]);

export const CATEGORY_RSS_URLS = {
  top: 'https://news.google.com/rss/headlines/section/topic/NATION?hl=en-IN&gl=IN&ceid=IN:en',
  business: 'https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-IN&gl=IN&ceid=IN:en',
  tech: 'https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=en-IN&gl=IN&ceid=IN:en',
  science: 'https://news.google.com/rss/headlines/section/topic/SCIENCE?hl=en-IN&gl=IN&ceid=IN:en',
  sports: 'https://news.google.com/rss/headlines/section/topic/SPORTS?hl=en-IN&gl=IN&ceid=IN:en',
};

export const WIRE_AGENCIES = [
  { key: 'ani', name: 'ANI News', domain: 'aninews.in', tokens: ['ani', 'aninews'] },
  { key: 'reuters', name: 'Reuters', domain: 'reuters.com', tokens: ['reuters'] },
];

export const STARTER_DATASET = [
  { text: 'Government of India launches new digital scholarship portal for university students', label: 1 },
  { text: 'ISRO announces next milestone test for Gaganyaan human spaceflight mission', label: 1 },
  { text: 'Reserve Bank of India keeps repo rate unchanged in latest monetary policy review', label: 1 },
  { text: 'Indian Railways introduces new Vande Bharat Express route connecting major cities', label: 1 },
  { text: 'Supreme Court upholds constitutional validity of digital public infrastructure framework', label: 1 },
  { text: 'Ministry of Health issues seasonal advisory for dengue prevention across states', label: 1 },
  { text: 'India and Japan sign bilateral agreement on semiconductor supply chain cooperation', label: 1 },
  { text: 'Parliament passes budget bill following debate in Lok Sabha and Rajya Sabha', label: 1 },
  { text: 'Meteorological Department forecasts normal monsoon rainfall across central India', label: 1 },
  { text: 'National Highway Authority completes new expressway corridor reducing travel time', label: 1 },
  { text: 'Drinking cold water immediately after meals causes instant heart failure scientists confirm', label: 0 },
  { text: 'UNESCO declares Indian national anthem best in the world in secret emergency vote', label: 0 },
  { text: 'RBI to embed GPS tracking microchips inside all new currency notes starting tomorrow', label: 0 },
  { text: 'WhatsApp will start charging users monthly fee unless message is forwarded to ten contacts', label: 0 },
  { text: 'Government announces free laptops and cash transfer to every citizen clicking viral link', label: 0 },
  { text: 'NASA confirms earth will experience six days of complete darkness next week', label: 0 },
  { text: 'Boiling lemon and baking soda cures all chronic diseases overnight doctors hide this', label: 0 },
  { text: 'Mobile tower radiation instantly boils water and causes sudden magnetic collapse', label: 0 },
  { text: 'Secret treaty bans all internet access across the country starting midnight tonight', label: 0 },
  { text: 'Viral photo proves ancient aliens built underground power plants beneath major cities', label: 0 },
  { text: 'Delhi Government Announces Free Wi-Fi Across Every Metro Station and Bus', label: 0 },
  { text: 'Government announces free Wi-Fi and unlimited data for every citizen starting tomorrow', label: 0 },
  { text: 'Banks to close all ATMs nationwide for seven days due to secret virus attack', label: 0 },
  { text: 'Reserve Bank confirms 500 rupee notes will be banned starting midnight tonight', label: 0 },
  { text: 'Supreme Court orders all school and college exams cancelled across India effective immediately', label: 0 },
  { text: 'Delhi government to provide free internet for up to 1.5 GB data through selected Wi-Fi hotspots', label: 1 },
  { text: 'Delhi Metro extends operational timings on select corridors ahead of major festival', label: 1 },
];

const newsCache = new Map();

export function extractKeywords(text, limit = 8) {
  // Strip formatted numbers first so '$1,000,000' never turns into bogus '000' tokens
  const cleaned = String(text || '').toLowerCase().replace(/[$₹€£]?\d[\d,]*(?:\.\d+)?/g, ' ');
  const words = cleaned.match(/\b[a-z]{3,}\b/g) || [];
  return words.filter((w) => !STOP_WORDS.has(w)).slice(0, limit).join(' ');
}

export function extractNumbers(text) {
  const raw = String(text || '').match(/\b\d[\d,]*(?:\.\d+)?\b/g) || [];
  return raw.map((t) => t.replace(/,/g, '')).filter((t) => t.length >= 2);
}

export function isValidNewsClaim(text) {
  const t = String(text || '').trim();
  if (t.length < 10) return false;
  const words = t.match(/[a-zA-Z0-9$₹€£']+/g) || [];
  return words.length >= 3;
}

export function containsWholeWord(blob, word) {
  const escaped = String(word || '').replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return new RegExp(`\\b${escaped}\\b`, 'i').test(String(blob || ''));
}

export function decodeEntities(str) {
  return String(str || '')
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, '$1')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&#(\d+);/g, (_, code) => String.fromCharCode(Number(code)))
    .trim();
}

function getTagText(xmlBlock, tag) {
  const m = xmlBlock.match(new RegExp(`<${tag}[^>]*>([\\s\\S]*?)</${tag}>`, 'i'));
  return m ? decodeEntities(m[1]).replace(/<[^>]+>/g, '').trim() : '';
}

export async function fetchWithTimeout(url, options = {}, timeoutMs = 4000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, {
      ...options,
      signal: controller.signal,
      headers: {
        'User-Agent': 'VeriNews24/1.0',
        ...(options.headers || {}),
      },
    });
  } finally {
    clearTimeout(timer);
  }
}

export async function parseRssFeed(url, maxItems = 5) {
  try {
    const resp = await fetchWithTimeout(url, {}, 4000);
    if (!resp.ok) return [];
    const xml = await resp.text();
    const items = xml.match(/<item\b[\s\S]*?<\/item>/gi) || [];
    const articles = [];
    for (const block of items.slice(0, maxItems)) {
      const title = getTagText(block, 'title');
      const link = getTagText(block, 'link') || '#';
      const pubDate = getTagText(block, 'pubDate').slice(0, 16);
      const source = getTagText(block, 'source') || 'Google News';
      if (title) {
        articles.push({ title, url: link, source, publishedAt: pubDate, description: '' });
      }
    }
    return articles;
  } catch {
    return [];
  }
}

export function searchGoogleNewsRss(query, maxItems = 5) {
  if (!query) return Promise.resolve([]);
  const url = `https://news.google.com/rss/search?q=${encodeURIComponent(query)}&hl=en-IN&gl=IN&ceid=IN:en`;
  return parseRssFeed(url, maxItems);
}

export async function searchNewsApi(query, domains = '') {
  const apiKey = (process.env.NEWS_API_KEY || '').trim();
  if (!apiKey || !query) return [];
  let url = `https://newsapi.org/v2/everything?q=${encodeURIComponent(query)}&apiKey=${encodeURIComponent(apiKey)}&language=en&sortBy=relevancy&pageSize=4`;
  if (domains) url += `&domains=${encodeURIComponent(domains)}`;
  try {
    const resp = await fetchWithTimeout(url, {}, 3500);
    if (!resp.ok) return [];
    const data = await resp.json();
    return (data.articles || [])
      .filter((a) => a.title && a.title !== '[Removed]')
      .map((a) => ({
        title: a.title || 'Untitled',
        url: a.url || '#',
        source: (a.source && a.source.name) || 'NewsAPI',
        publishedAt: (a.publishedAt || '').slice(0, 10),
        description: a.description || '',
      }));
  } catch {
    return [];
  }
}

export async function getLatestNews(category = 'top') {
  const cat = CATEGORY_RSS_URLS[category] ? category : 'top';
  const now = Date.now();
  const cached = newsCache.get(cat);
  if (cached && cached.expires > now && cached.data.length) {
    return cached.data;
  }

  const urls = [CATEGORY_RSS_URLS[cat]];
  if (cat === 'top') {
    urls.push('https://news.google.com/rss/search?q=India&hl=en-IN&gl=IN&ceid=IN:en');
  }
  for (const rssUrl of urls) {
    const items = await parseRssFeed(rssUrl, 6);
    if (items.length) {
      newsCache.set(cat, { expires: now + 300000, data: items });
      return items;
    }
  }

  if (cat === 'top' && process.env.NEWS_API_KEY) {
    const apiKey = process.env.NEWS_API_KEY.trim();
    const url = `https://newsapi.org/v2/everything?q=India&apiKey=${encodeURIComponent(apiKey)}&language=en&sortBy=publishedAt&pageSize=6`;
    try {
      const resp = await fetchWithTimeout(url, {}, 3500);
      if (resp.ok) {
        const data = await resp.json();
        const items = (data.articles || [])
          .filter((a) => a.title && a.title !== '[Removed]')
          .map((a) => ({
            title: a.title || 'Untitled',
            url: a.url || '#',
            source: (a.source && a.source.name) || 'NewsAPI',
            publishedAt: (a.publishedAt || '').slice(0, 10),
          }));
        if (items.length) {
          newsCache.set(cat, { expires: now + 300000, data: items });
          return items;
        }
      }
    } catch {
      // ignore fallback error
    }
  }

  return (cached && cached.data) || [];
}
