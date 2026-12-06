// Byte-level BPE for the browser demos. It mirrors cs336_basics/tokenizer.py:
// split on special tokens, pre-tokenize with the GPT-2 regex, count pre-tokens,
// then merge the most frequent adjacent pair, breaking ties towards the greater pair.
//
// A token is stored as a "byte string": one JavaScript character per byte (code 0-255).
// Comparing two byte strings with < then compares the underlying bytes, exactly like
// Python compares bytes objects, so the tie-breaking rule matches the Python code.

export const PAT_SOURCE = String.raw`'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`;
// The same alternatives as named groups, so the demo can say which rule produced each piece.
const PAT_NAMED = String.raw`(?<contraction>'(?:[sdmt]|ll|ve|re))|(?<letters> ?\p{L}+)|(?<numbers> ?\p{N}+)|(?<symbols> ?[^\s\p{L}\p{N}]+)|(?<space>\s+(?!\S)|\s+)`;

const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', {fatal: true});

export const utf8 = text => Array.from(encoder.encode(text));
export const byteString = text => String.fromCharCode(...encoder.encode(text));
export const bytesOf = token => Array.from(token, ch => ch.charCodeAt(0));
export const hex = b => b.toString(16).padStart(2, '0');

/** Readable form of a byte string: decoded text when the bytes are valid UTF-8, \xNN escapes otherwise. */
export function show(token) {
  const bytes = Uint8Array.from(bytesOf(token));
  try { return decoder.decode(bytes); } catch { return Array.from(bytes, b => `\\x${hex(b)}`).join(''); }
}

const escapeRegex = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

/** Split text on special tokens (longest first, like the Python code). Returns [{text, special}]. */
export function splitSpecial(text, specials = []) {
  const list = [...new Set(specials.filter(Boolean))].sort((a, b) => b.length - a.length);
  if (!list.length) return [{text, special: false}];
  const re = new RegExp(`(${list.map(escapeRegex).join('|')})`, 'g');
  return text.split(re).filter(s => s !== '').map(s => ({text: s, special: list.includes(s)}));
}

/** Pre-tokenize one segment with the GPT-2 pattern. Returns [{text, kind}]. */
export function regexPieces(segment) {
  const re = new RegExp(PAT_NAMED, 'gu'), out = [];
  for (const m of segment.matchAll(re)) out.push({text: m[0], kind: Object.keys(m.groups).find(k => m.groups[k] !== undefined)});
  return out;
}

/** Pre-token counts for a corpus. mode 'regex' uses the GPT-2 pattern; 'space' splits on whitespace (the handout's toy example). */
export function countPretokens(text, {mode = 'regex', specials = ['<|endoftext|>']} = {}) {
  const counts = new Map();
  for (const seg of splitSpecial(text, specials)) {
    if (seg.special) continue; // special tokens are hard boundaries and never counted
    const pieces = mode === 'space' ? seg.text.split(/\s+/).filter(Boolean) : regexPieces(seg.text).map(p => p.text);
    for (const p of pieces) counts.set(p, (counts.get(p) ?? 0) + 1);
  }
  return counts;
}

/** Each pre-token becomes a sequence of single-byte tokens, with its frequency. */
export const initWords = counts => [...counts].map(([text, freq]) => ({text, freq, tokens: Array.from(byteString(text))}));

const SEP = 'Ā'; // code 256 never occurs in a byte string, so pair keys are unambiguous
const key = (a, b) => a + SEP + b;
const unkey = k => k.split(SEP);

/** Naive pair counting: every adjacent pair inside every word, weighted by word frequency. */
export function countPairs(words) {
  const counts = new Map();
  for (const w of words) for (let i = 0; i + 1 < w.tokens.length; i++) {
    const k = key(w.tokens[i], w.tokens[i + 1]);
    counts.set(k, (counts.get(k) ?? 0) + w.freq);
  }
  return counts;
}

/** Python's max(pair_counts, key=lambda p: (pair_counts[p], p)): highest count, then the lexicographically greater pair. */
export const comparePairs = ([a1, b1], [a2, b2]) => (a1 < a2 ? -1 : a1 > a2 ? 1 : b1 < b2 ? -1 : b1 > b2 ? 1 : 0);
export function rankedPairs(counts) {
  return [...counts].map(([k, n]) => ({pair: unkey(k), count: n}))
    .sort((x, y) => y.count - x.count || comparePairs(y.pair, x.pair));
}

/** Replace every non-overlapping occurrence of pair, left to right (merge_word in tokenizer.py). */
export function mergeTokens(tokens, [a, b]) {
  const out = [];
  for (let i = 0; i < tokens.length;) {
    if (i + 1 < tokens.length && tokens[i] === a && tokens[i + 1] === b) { out.push(a + b); i += 2; }
    else { out.push(tokens[i]); i += 1; }
  }
  return out;
}

/** One training step. Returns null when no pair is left. */
export function step(words) {
  const ranked = rankedPairs(countPairs(words));
  if (!ranked.length) return null;
  const best = ranked[0];
  const next = words.map(w => ({...w, tokens: mergeTokens(w.tokens, best.pair)}));
  return {best, ranked, words: next};
}

/** Train for a number of merges; returns the list of merges and the final words. */
export function train(words, merges) {
  const out = [];
  for (let i = 0; i < merges; i++) {
    const s = step(words);
    if (!s) break;
    out.push(s.best.pair); words = s.words;
  }
  return {merges: out, words};
}

/** find_chunk_boundaries on an in-memory list of document lengths (each document ends with a separator). */
export function chunkBoundaries(docLengths, sepLength, chunks) {
  const starts = [], ends = [];
  let pos = 0;
  for (const n of docLengths) { starts.push(pos); pos += n; ends.push(pos); pos += sepLength; }
  const size = pos, chunk = Math.floor(size / chunks);
  const guesses = Array.from({length: chunks + 1}, (_, i) => i * chunk); guesses[chunks] = size;
  // Each interior guess moves forward to the next separator, which starts where a document ends.
  const snapped = guesses.map((g, i) => (i === 0 || i === chunks) ? g : (ends.find(e => e >= g) ?? size));
  return {size, guesses, snapped, boundaries: [...new Set(snapped)].sort((a, b) => a - b), ends};
}
