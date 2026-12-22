// Preserve bookmarked filters and BOM choices in the unified model library.
const url=new URL('/search/',location.origin);url.search=location.search;url.hash='catalog';location.replace(url.href);
