import { CATEGORY_RSS_URLS, getLatestNews } from './_shared.mjs';

export default async (req) => {
  const url = new URL(req.url);
  const rawCat = (url.searchParams.get('category') || 'top').toLowerCase();
  const category = CATEGORY_RSS_URLS[rawCat] ? rawCat : 'top';
  const articles = await getLatestNews(category);
  return Response.json({ category, articles });
};
