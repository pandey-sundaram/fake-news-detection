import { getStore } from '@netlify/blobs';
import { TRAINED_DATASET } from './trained_dataset.mjs';
import {
  STARTER_DATASET,
  STOP_WORDS,
  WIRE_AGENCIES,
  containsWholeWord,
  decodeEntities,
  extractKeywords,
  extractNumbers,
  fetchWithTimeout,
  isValidNewsClaim,
  searchGoogleNewsRss,
  searchNewsApi,
} from './_shared.mjs';

const GITHUB_DATASET_URL = 'https://raw.githubusercontent.com/pandey-sundaram/fake-news-detection/main/dataset.csv';
const remoteDatasetCache = { expires: 0, data: [] };

const BASE_DATASET = (Array.isArray(TRAINED_DATASET) && TRAINED_DATASET.length >= 2)
  ? TRAINED_DATASET
  : STARTER_DATASET;

function parseCsvLine(line) {
  const fields = [];
  let current = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      fields.push(current);
      current = '';
    } else {
      current += ch;
    }
  }
  fields.push(current);
  return fields;
}

async function fetchLiveGitHubDataset() {
  const now = Date.now();
  if (remoteDatasetCache.expires > now && remoteDatasetCache.data.length >= 2) {
    return remoteDatasetCache.data;
  }
  try {
    const resp = await fetchWithTimeout(GITHUB_DATASET_URL, {}, 5000);
    if (!resp.ok) return remoteDatasetCache.data;
    const csv = await resp.text();
    const lines = csv.split(/\r?\n/).slice(1);
    const parsed = [];
    for (const line of lines) {
      if (!line.trim()) continue;
      const cols = parseCsvLine(line);
      if (cols.length < 2) continue;
      const label = Number(String(cols[cols.length - 1]).trim());
      const text = cols.slice(0, cols.length - 1).join(',').replace(/\s+/g, ' ').trim();
      if (text.length >= 5 && (label === 0 || label === 1)) {
        parsed.push({ text, label });
      }
    }
    if (parsed.length >= 2) {
      remoteDatasetCache.data = parsed;
      remoteDatasetCache.expires = now + 600000;
    }
  } catch {
    // keep cached dataset on transient fetch errors
  }
  return remoteDatasetCache.data;
}

const OPENROUTER_URL = 'https://openrouter.ai/api/v1/chat/completions';
const OPENROUTER_MODELS_URL = 'https://openrouter.ai/api/v1/models';

const modelsCache = { expires: 0, data: [] };
const rateLimitedUntil = new Map();
let memoryFallbackDataset = BASE_DATASET.map((x) => ({ ...x }));

function getBlobStore() {
  try {
    return getStore('verinews-data');
  } catch {
    return null;
  }
}

async function loadDataset() {
  const store = getBlobStore();
  if (!store) return memoryFallbackDataset;
  try {
    const stored = await store.get('dataset', { type: 'json' });
    if (Array.isArray(stored) && stored.length >= 2) {
      return stored;
    }
    await store.setJSON('dataset', BASE_DATASET);
    return BASE_DATASET.map((x) => ({ ...x }));
  } catch {
    return memoryFallbackDataset;
  }
}

async function saveDataset(dataset) {
  memoryFallbackDataset = dataset;
  const store = getBlobStore();
  if (!store) return;
  try {
    await store.setJSON('dataset', dataset);
  } catch {
    // fallback already updated in memory
  }
}

function tokenize(text) {
  const words = String(text || '').toLowerCase().match(/\b[a-z0-9]{2,}\b/g) || [];
  return words.filter((w) => !STOP_WORDS.has(w));
}

function vectorizeDataset(dataset) {
  const docs = dataset.map((row) => tokenize(row.text));
  const df = new Map();
  for (const tokens of docs) {
    for (const tok of new Set(tokens)) {
      df.set(tok, (df.get(tok) || 0) + 1);
    }
  }
  const vocab = new Map();
  let idx = 0;
  for (const tok of df.keys()) vocab.set(tok, idx++);

  const N = docs.length;
  const idf = new Float64Array(idx);
  for (const [tok, col] of vocab.entries()) {
    idf[col] = Math.log((1 + N) / (1 + (df.get(tok) || 0))) + 1;
  }

  const toSparse = (tokens) => {
    const counts = new Map();
    for (const t of tokens) {
      const col = vocab.get(t);
      if (col !== undefined) counts.set(col, (counts.get(col) || 0) + 1);
    }
    let normSq = 0;
    const vec = [];
    for (const [col, tf] of counts.entries()) {
      const w = tf * idf[col];
      normSq += w * w;
      vec.push([col, w]);
    }
    const norm = Math.sqrt(normSq) || 1;
    for (const pair of vec) pair[1] /= norm;
    return vec;
  };

  return { X: docs.map(toSparse), toSparse, dim: idx };
}

function trainAndPredict(dataset, inputText) {
  if (!inputText || dataset.length < 2) return { prediction: null, confidence: null };
  const { X, toSparse, dim } = vectorizeDataset(dataset);
  const w = new Float64Array(dim);
  let b = 0;
  const lr = 0.85;
  const reg = 0.002;
  const epochs = 90;
  const n = dataset.length;

  for (let epoch = 0; epoch < epochs; epoch++) {
    for (let i = 0; i < n; i++) {
      const vec = X[i];
      let z = b;
      for (const [col, val] of vec) z += w[col] * val;
      const p = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      const err = p - dataset[i].label;
      for (const [col, val] of vec) {
        w[col] -= lr * ((err * val) + reg * w[col]);
      }
      b -= lr * err;
    }
  }

  const testVec = toSparse(tokenize(inputText));
  let z = b;
  for (const [col, val] of testVec) z += w[col] * val;
  const prob = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
  const pred = prob >= 0.5 ? 1 : 0;
  const confidence = Number((Math.max(prob, 1 - prob) * 100).toFixed(2));
  return {
    prediction: pred === 1 ? 'REAL NEWS' : 'FAKE NEWS',
    confidence,
  };
}

function isPublicHttpUrl(text) {
  try {
    const parsed = new URL(text.trim());
    if (!['http:', 'https:'].includes(parsed.protocol) || !parsed.hostname) return false;
    const host = parsed.hostname.toLowerCase();
    if (['localhost', '127.0.0.1', '0.0.0.0', '::1'].includes(host)) return false;
    if (/^(10\.|192\.168\.|169\.254\.|172\.(1[6-9]|2\d|3[01])\.)/.test(host)) return false;
    return true;
  } catch {
    return false;
  }
}

async function extractClaimFromUrl(rawInput) {
  const text = rawInput.trim();
  if (!isPublicHttpUrl(text)) return { userInput: text, sourceUrl: null };
  try {
    const resp = await fetchWithTimeout(text, {}, 4000);
    if (resp.ok) {
      const body = (await resp.text()).slice(0, 100000);
      const ogTitle = body.match(/<meta[^>]+property=["']og:title["'][^>]+content=["']([^"']+)["']/i);
      const titleTag = body.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
      const ogDesc = body.match(/<meta[^>]+(?:property=["']og:description["']|name=["']description["'])[^>]+content=["']([^"']+)["']/i);
      const title = ogTitle ? decodeEntities(ogTitle[1]) : (titleTag ? decodeEntities(titleTag[1].replace(/\s+/g, ' ')) : '');
      const desc = ogDesc ? decodeEntities(ogDesc[1]) : '';
      if (title && desc && !title.toLowerCase().includes(desc.toLowerCase())) {
        return { userInput: `${title}. ${desc.slice(0, 180)}`, sourceUrl: text };
      }
      if (title) return { userInput: title, sourceUrl: text };
    }
  } catch {
    // fallback to slug words
  }
  const pathname = new URL(text).pathname;
  const words = (pathname.replace(/[-_]/g, ' ').match(/[a-zA-Z0-9]{2,}/g) || [])
    .filter((w) => !/^\d+$/.test(w) && !['html', 'htm', 'news', 'article', 'amp'].includes(w.toLowerCase()));
  return { userInput: words.join(' ') || text, sourceUrl: text };
}

async function fetchRelatedArticles(userInput) {
  const broad = extractKeywords(userInput, 5) || userInput.slice(0, 80);
  const shortQ = extractKeywords(userInput, 2) || broad;
  let [rss, api] = await Promise.all([searchGoogleNewsRss(broad, 5), searchNewsApi(broad)]);
  if (!rss.length && !api.length && shortQ !== broad) {
    [rss, api] = await Promise.all([searchGoogleNewsRss(shortQ, 5), searchNewsApi(shortQ)]);
  }
  const merged = [];
  const seen = new Set();
  for (const a of [...rss, ...api]) {
    const key = a.title.toLowerCase().replace(/\W+/g, '').slice(0, 60);
    if (key && !seen.has(key)) {
      seen.add(key);
      merged.push(a);
    }
    if (merged.length >= 6) break;
  }
  return {
    resource_status: merged.length ? 'Resource Available' : 'No Resource Available',
    related_sources: merged,
  };
}

function scoreWireAgency(userInput, agency, candidates) {
  const matching = candidates.filter((a) => {
    const u = (a.url || '').toLowerCase();
    const s = (a.source || '').toLowerCase();
    return u.includes(agency.domain) || agency.tokens.some((t) => s.includes(t));
  });
  if (!matching.length) {
    return {
      key: agency.key,
      name: agency.name,
      domain: agency.domain,
      score: 0,
      status: 'No Report Found',
      badge: 'none',
      headline: null,
      url: null,
      publishedAt: '',
    };
  }
  const claimWords = new Set(extractKeywords(userInput, 10).split(' ').filter(Boolean));
  const hoaxTerms = new Set(['dead', 'died', 'killed', 'death', 'instant', 'miracle', 'microchip', 'flat', 'whatsapp']);
  let best = matching[0];
  let bestOverlap = -1;
  for (const art of matching) {
    const blob = `${art.title || ''} ${art.description || ''}`.toLowerCase();
    let overlap = 0;
    for (const w of claimWords) if (blob.includes(w)) overlap++;
    if (overlap > bestOverlap) {
      bestOverlap = overlap;
      best = art;
    }
  }
  const bestBlob = `${best.title || ''} ${best.description || ''}`.toLowerCase();
  const ratio = claimWords.size ? bestOverlap / claimWords.size : 0;
  const contradicted = [...claimWords].some((w) => hoaxTerms.has(w) && !bestBlob.includes(w));

  let score;
  let status;
  let badge;
  if (contradicted) {
    score = 10; status = 'Contradicted'; badge = 'fake';
  } else if (ratio >= 0.55) {
    score = Math.min(98, Math.floor(68 + ratio * 30)); status = 'Verified Match'; badge = 'real';
  } else if (ratio >= 0.25) {
    score = Math.floor(42 + ratio * 35); status = 'Partial Match'; badge = 'partial';
  } else {
    score = Math.max(18, Math.floor(ratio * 55)); status = 'Low Relevance'; badge = 'partial';
  }

  return {
    key: agency.key,
    name: agency.name,
    domain: agency.domain,
    score,
    status,
    badge,
    headline: best.title,
    url: best.url,
    publishedAt: best.publishedAt || '',
  };
}

async function verifyWireAgencies(userInput) {
  const broad = extractKeywords(userInput, 5) || userInput.slice(0, 80);
  const shortQ = extractKeywords(userInput, 2) || broad;
  return Promise.all(
    WIRE_AGENCIES.map(async (agency) => {
      let [rss, api] = await Promise.all([
        searchGoogleNewsRss(`site:${agency.domain} ${broad}`, 3),
        searchNewsApi(broad, agency.domain),
      ]);
      let combined = [...rss, ...api];
      if (!combined.length && shortQ !== broad) {
        [rss, api] = await Promise.all([
          searchGoogleNewsRss(`site:${agency.domain} ${shortQ}`, 3),
          searchNewsApi(shortQ, agency.domain),
        ]);
        combined = [...rss, ...api];
      }
      return scoreWireAgency(userInput, agency, combined);
    }),
  );
}

async function getCandidateFreeModels() {
  const configured = (process.env.OPENROUTER_MODEL || '').trim();
  const candidates = configured ? [configured] : [];
  const preferredFast = [
    'google/gemma-4-26b-a4b-it:free',
    'google/gemma-4-31b-it:free',
    'nvidia/nemotron-3.5-lightning:free',
    'baidu/ernie-5.5-flash-preview:free',
  ];
  const now = Date.now();
  if (modelsCache.expires <= now) {
    const deepseek = [];
    const fast = [];
    const rest = [];
    try {
      const resp = await fetchWithTimeout(OPENROUTER_MODELS_URL, {}, 3000);
      if (resp.ok) {
        const data = (await resp.json()).data || [];
        const freeIds = [];
        for (const item of data) {
          const id = item.id || '';
          const p = item.pricing || {};
          const isFree = id.endsWith(':free') || (String(p.prompt) === '0' && String(p.completion) === '0');
          if (isFree) {
            freeIds.push(id);
            if (id.toLowerCase().includes('deepseek')) deepseek.push(id);
          }
        }
        for (const pf of preferredFast) {
          if (freeIds.includes(pf) && !deepseek.includes(pf)) fast.push(pf);
        }
        for (const id of freeIds) {
          if (!deepseek.includes(id) && !fast.includes(id)) rest.push(id);
        }
      }
    } catch {
      // fallback to openrouter/free
    }
    modelsCache.data = [...deepseek, ...fast, ...rest];
    modelsCache.expires = now + 1800000;
  }
  for (const m of modelsCache.data) {
    if (!candidates.includes(m) && (rateLimitedUntil.get(m) || 0) <= now) candidates.push(m);
  }
  if (!candidates.includes('openrouter/free') && (rateLimitedUntil.get('openrouter/free') || 0) <= now) {
    candidates.push('openrouter/free');
  }
  return candidates;
}

function extractJsonPayload(raw) {
  if (typeof raw !== 'string' || !raw.trim()) throw new Error('Empty response');
  let cleaned = raw.replace(/<think>[\s\S]*?<\/think>/g, '').trim();
  const fence = cleaned.match(/```(?:json)?\s*(\{[\s\S]*?\})\s*```/);
  if (fence) cleaned = fence[1];
  else {
    const braces = cleaned.match(/\{[\s\S]*\}/);
    if (braces) cleaned = braces[0];
  }
  return JSON.parse(cleaned);
}

function fallbackLiveVerification(newsText, liveArticles, mlPrediction) {
  if (!isValidNewsClaim(newsText)) {
    return {
      status: 'success',
      is_fallback: true,
      is_invalid_claim: true,
      verdict: 'UNVERIFIED',
      correctness_percentage: 0,
      correct_news: 'Please enter a complete news headline, factual claim, or article URL (at least 3 words).',
      explanation: 'Input is too short to evaluate as a news claim.',
    };
  }

  const claimWords = new Set(extractKeywords(newsText, 10).split(' ').filter(Boolean));
  const claimNumbers = extractNumbers(newsText);
  const hoaxTerms = new Set(['dead', 'died', 'killed', 'death', 'instant', 'miracle', 'microchip', 'flat', 'whatsapp', 'secret']);
  const lowerClaim = String(newsText || '').toLowerCase();
  const hasUniversalClaim = (
    (lowerClaim.includes('free') && ['every', 'all ', 'nationwide', 'unlimited', 'lifetime'].some((t) => lowerClaim.includes(t)))
    || lowerClaim.includes('across every')
  );

  let bestArticle = null;
  let bestOverlap = 0;
  for (const art of liveArticles) {
    const artBlob = `${art.title || ''} ${art.description || ''}`.toLowerCase();
    let overlap = 0;
    for (const w of claimWords) if (containsWholeWord(artBlob, w)) overlap++;
    if (overlap > bestOverlap) {
      bestOverlap = overlap;
      bestArticle = art;
    }
  }
  const bestBlob = bestArticle ? `${bestArticle.title || ''} ${bestArticle.description || ''}`.toLowerCase() : '';
  const bestBlobNumbers = new Set(extractNumbers(bestBlob));
  const ratio = claimWords.size ? bestOverlap / claimWords.size : 0;
  const missingNumbers = claimNumbers.filter((n) => !bestBlobNumbers.has(n));
  const contradicted = liveArticles.length > 0 && [...claimWords].some((w) => hoaxTerms.has(w) && !containsWholeWord(bestBlob, w));
  const unsupportedUniversal = hasUniversalClaim && (ratio < 0.78 || (!bestBlob.includes('every') && !bestBlob.includes('all ')));

  let verdict;
  let pct;
  let correctNews;
  let explanation;

  if (contradicted || (!liveArticles.length && mlPrediction === 'FAKE NEWS')) {
    pct = 15; verdict = 'FAKE';
    correctNews = liveArticles.length
      ? `Recent news reports do not support this claim. Latest coverage reports: ${liveArticles.slice(0, 2).map((a) => `${a.title} (${a.source})`).join('; ')}.`
      : 'No credible recent news coverage supports this claim.';
    explanation = 'Submitted claim conflicts with or lacks support in live news coverage.';
  } else if (unsupportedUniversal && mlPrediction === 'FAKE NEWS') {
    pct = 20; verdict = 'FAKE';
    correctNews = liveArticles.length
      ? `No live news report supports this sweeping claim. Closest reports: ${liveArticles.slice(0, 2).map((a) => `${a.title} (${a.source})`).join('; ')}.`
      : 'No credible news report supports this sweeping freebie/universal claim.';
    explanation = 'Local classifier flagged this claim as FAKE and no single live article confirms its full scope.';
  } else if (missingNumbers.length) {
    pct = 15; verdict = 'UNVERIFIED';
    correctNews = liveArticles.length
      ? `Live news reports do not confirm the figure(s) (${claimNumbers.slice(0, 3).join(', ')}) in this claim. Closest coverage: ${liveArticles.slice(0, 2).map((a) => `${a.title} (${a.source})`).join('; ')}.`
      : `No credible live report confirms the figure(s) (${claimNumbers.slice(0, 3).join(', ')}) in this claim.`;
    explanation = 'Claim contains specific numeric values not confirmed by live headlines (AI fact-check unavailable right now).';
  } else if (liveArticles.length && ratio >= 0.75 && !unsupportedUniversal && claimWords.size >= 3) {
    // Never claim 92% REAL purely from keyword overlap without AI confirmation
    pct = Math.min(72, Math.max(58, Math.floor(52 + ratio * 20))); verdict = 'PARTIALLY TRUE';
    correctNews = `A live headline closely overlaps this topic (verify full details): ${bestArticle.title} (${bestArticle.source}).`;
    explanation = `Fallback matched ${bestOverlap}/${claimWords.size} whole words in a single article; AI verifier was temporarily unavailable.`;
  } else if (liveArticles.length) {
    pct = mlPrediction === 'FAKE NEWS' ? 30 : 42; verdict = mlPrediction === 'FAKE NEWS' ? 'PARTIALLY TRUE' : 'UNVERIFIED';
    correctNews = `Only partial/related coverage was found: ${liveArticles.slice(0, 2).map((a) => `${a.title} (${a.source})`).join('; ')}.`;
    explanation = 'No single live article confirms every detail of the claim; verify exact facts in the sources below.';
  } else {
    pct = mlPrediction === 'FAKE NEWS' ? 25 : 40;
    verdict = mlPrediction === 'FAKE NEWS' ? 'FAKE' : 'UNVERIFIED';
    correctNews = 'No matching live news reports were found for this exact claim right now.';
    explanation = 'Try including specific names, dates, or events for stronger live coverage matching.';
  }

  return { status: 'success', is_fallback: true, verdict, correctness_percentage: pct, correct_news: correctNews, explanation };
}

async function verifyWithOpenRouter(newsText, liveArticles, mlPrediction) {
  const apiKey = (process.env.OPENROUTER_API_KEY || '').trim();
  if (!apiKey) return fallbackLiveVerification(newsText, liveArticles, mlPrediction);

  const contextLines = liveArticles.length
    ? liveArticles.slice(0, 4).map((a) => `- ${a.title} (${a.source}, ${a.publishedAt})`).join('\n')
    : 'No matching recent live news articles were found.';

  if (!isValidNewsClaim(newsText)) {
    return fallbackLiveVerification(newsText, liveArticles, mlPrediction);
  }

  const systemPrompt =
    'You are a strict fact-checker. Check the claim against BOTH the live headlines AND established real-world facts ' +
    '(geography, GDP/economic magnitudes, numbers, science, history, official policies). ' +
    'If a claim is absurd, factually wrong (e.g. wrong number/scale/unit), exaggerated, or a hoax, mark it FAKE (0-20%). ' +
    'If the input is just a greeting or fragment and not a factual claim, mark it UNVERIFIED (0%). ' +
    'Reply ONLY with compact JSON:\n' +
    '{"verdict": "REAL"|"PARTIALLY TRUE"|"FAKE"|"UNVERIFIED", "correctness_percentage": <0-100 int>, "correct_news": "<2 concise sentences of true facts>", "explanation": "<1 concise sentence>"}';
  const userPrompt = `Claim: ${newsText}\nHeadlines:\n${contextLines}`;

  const models = (await getCandidateFreeModels()).slice(0, 2);
  for (const modelId of models) {
    try {
      const resp = await fetchWithTimeout(
        OPENROUTER_URL,
        {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${apiKey}`,
            'Content-Type': 'application/json',
            'HTTP-Referer': process.env.URL || 'https://verinews24.cc.cd',
            'X-Title': 'VeriNews24',
          },
          body: JSON.stringify({
            model: modelId,
            messages: [
              { role: 'system', content: systemPrompt },
              { role: 'user', content: userPrompt },
            ],
            temperature: 0.1,
            max_tokens: 800,
          }),
        },
        7000,
      );
      if (resp.status === 429) {
        rateLimitedUntil.set(modelId, Date.now() + 60000);
        continue;
      }
      if (!resp.ok) continue;
      const data = await resp.json();
      const msg = (data.choices && data.choices[0] && data.choices[0].message) || {};
      const parsed = extractJsonPayload(msg.content || msg.reasoning || '');
      const pct = Math.max(0, Math.min(100, Math.round(Number(parsed.correctness_percentage || 0))));
      return {
        status: 'success',
        model_used: modelId,
        verdict: String(parsed.verdict || 'UNVERIFIED').toUpperCase(),
        correctness_percentage: pct,
        correct_news: parsed.correct_news || 'No summary provided.',
        explanation: parsed.explanation || '',
      };
    } catch {
      continue;
    }
  }
  return fallbackLiveVerification(newsText, liveArticles, mlPrediction);
}

function applyLearnedSamples(dataset, samples) {
  const map = new Map();
  for (const row of dataset) {
    const txt = String(row.text || '').replace(/\s+/g, ' ').trim();
    if (txt.length >= 5 && (row.label === 0 || row.label === 1)) {
      map.set(txt.toLowerCase(), { text: txt, label: row.label });
    }
  }
  let added = 0;
  for (const [rawText, label] of samples) {
    const txt = String(rawText || '').replace(/\s+/g, ' ').trim();
    if (txt.length < 5 || (label !== 0 && label !== 1)) continue;
    const key = txt.toLowerCase();
    const existing = map.get(key);
    if (!existing || existing.label !== label) {
      map.set(key, { text: txt, label });
      added++;
    }
  }
  const updated = Array.from(map.values());
  return { dataset: updated, learned: added > 0, added, total: updated.length };
}

function buildSignalSummary({ prediction, resourceStatus, wireChecks, aiResult }) {
  const activeWires = (wireChecks || []).filter((w) => w.score > 0);
  const topWireScore = activeWires.length ? Math.max(...activeWires.map((w) => w.score)) : 0;
  const aiVerdict = String((aiResult && aiResult.verdict) || 'UNVERIFIED').toUpperCase();
  const aiPct = Number((aiResult && aiResult.correctness_percentage) || 0);
  const isFallback = Boolean(aiResult && aiResult.is_fallback);
  const isInvalid = Boolean(aiResult && aiResult.is_invalid_claim);

  let consensusLabel = 'Mixed Signals';
  let consensusClass = 'partial';
  if (isInvalid) {
    consensusLabel = 'Not a News Claim';
    consensusClass = 'partial';
  } else if (aiVerdict === 'FAKE' && (prediction === 'FAKE NEWS' || activeWires.some((w) => w.badge === 'fake') || aiPct <= 25)) {
    consensusLabel = 'Strong Fake Signal';
    consensusClass = 'fake';
  } else if (aiVerdict === 'FAKE') {
    consensusLabel = 'Flagged False';
    consensusClass = 'fake';
  } else if (isFallback) {
    consensusLabel = 'Needs Verification';
    consensusClass = 'partial';
  } else if (aiVerdict === 'REAL' && (topWireScore >= 50 || prediction === 'REAL NEWS')) {
    consensusLabel = 'High Real Consensus';
    consensusClass = 'real';
  } else if (aiVerdict === 'REAL') {
    consensusLabel = 'Verified True';
    consensusClass = 'real';
  }

  return {
    consensus_label: consensusLabel,
    consensus_class: consensusClass,
    wire_hits: activeWires.length,
    top_wire_score: topWireScore,
    has_live_sources: resourceStatus === 'Resource Available',
  };
}

export default async (req) => {
  if (req.method === 'GET') {
    const [loadedDataset, remoteDataset] = await Promise.all([
      loadDataset(),
      fetchLiveGitHubDataset(),
    ]);
    let dataset = loadedDataset;
    const incomingRows = [...BASE_DATASET, ...remoteDataset].map((x) => [x.text, x.label]);
    const mergedBase = applyLearnedSamples(dataset, incomingRows);
    if (mergedBase.learned) {
      dataset = mergedBase.dataset;
      await saveDataset(dataset);
    }
    return Response.json({ version: '3.0.0', dataset_count: dataset.length });
  }

  if (req.method !== 'POST') {
    return Response.json({ error: 'Method not allowed' }, { status: 405 });
  }

  const startedAt = Date.now();
  let body = {};
  try {
    body = await req.json();
  } catch {
    return Response.json({ error: 'Invalid JSON body' }, { status: 400 });
  }

  const rawInput = String(body.news_text || '').trim();
  const teachLabel = String(body.teach_label || '').trim();
  if (!rawInput) {
    return Response.json({ error: 'news_text is required' }, { status: 400 });
  }

  const [loadedDataset, remoteDataset] = await Promise.all([
    loadDataset(),
    fetchLiveGitHubDataset(),
  ]);
  let dataset = loadedDataset;
  // Merge bundled trained baseline + live 24/7 GitHub Actions dataset (zero Netlify rebuilds needed)
  const incomingRows = [...BASE_DATASET, ...remoteDataset].map((x) => [x.text, x.label]);
  const mergedBase = applyLearnedSamples(dataset, incomingRows);
  if (mergedBase.learned) {
    dataset = mergedBase.dataset;
    await saveDataset(dataset);
  }
  const { userInput, sourceUrl } = await extractClaimFromUrl(rawInput);

  let learnStatus = { learned: false, added: 0, total: dataset.length };
  if (teachLabel === '0' || teachLabel === '1') {
    const res = applyLearnedSamples(dataset, [[userInput, Number(teachLabel)]]);
    dataset = res.dataset;
    learnStatus = { learned: res.learned, added: res.added, total: res.total };
    if (res.learned) await saveDataset(dataset);
  }

  const [{ prediction, confidence }, relatedRes, wireChecks] = await Promise.all([
    Promise.resolve(trainAndPredict(dataset, userInput)),
    fetchRelatedArticles(userInput),
    verifyWireAgencies(userInput),
  ]);

  const aiResult = await verifyWithOpenRouter(userInput, relatedRes.related_sources, prediction);

  if (teachLabel !== '0' && teachLabel !== '1') {
    const autoSamples = [];
    if (aiResult.status === 'success' && !aiResult.is_fallback) {
      if (aiResult.verdict === 'REAL' && aiResult.correctness_percentage >= 80) {
        autoSamples.push([userInput, 1]);
      } else if (aiResult.verdict === 'FAKE' && aiResult.correctness_percentage <= 25) {
        autoSamples.push([userInput, 0]);
      }
    }
    for (const wire of wireChecks) {
      if (wire.headline && wire.score >= 70) autoSamples.push([wire.headline, 1]);
    }
    const res = applyLearnedSamples(dataset, autoSamples);
    dataset = res.dataset;
    learnStatus = { learned: res.learned, added: res.added, total: res.total };
    if (res.learned) await saveDataset(dataset);
  }

  const signals = buildSignalSummary({
    prediction,
    resourceStatus: relatedRes.resource_status,
    wireChecks,
    aiResult,
  });

  return Response.json({
    version: '2.0.0',
    response_ms: Date.now() - startedAt,
    user_input: userInput,
    source_url: sourceUrl,
    prediction,
    confidence,
    resource_status: relatedRes.resource_status,
    related_sources: relatedRes.related_sources,
    wire_checks: wireChecks,
    ai_result: aiResult,
    signals,
    learn_status: learnStatus,
    dataset_count: dataset.length,
  });
};
