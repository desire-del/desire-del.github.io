// Interactive demonstrations for the CS336 Assignment 1 project page.
// Each element <div class="a1-demo" data-demo="name"> is filled by demos[name](element).
import {utf8, hex, show, splitSpecial, regexPieces, countPretokens, initWords, step, rankedPairs, countPairs, chunkBoundaries} from './bpe.mjs';

const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
// Make whitespace visible inside token chips.
const visible = s => esc(s).replace(/ /g, '<span class="a1-ws">·</span>').replace(/\n/g, '<span class="a1-ws">↵</span>').replace(/\t/g, '<span class="a1-ws">⇥</span>');
const chip = (text, cls = '') => `<span class="a1-chip ${cls}">${visible(text)}</span>`;
const n = x => x.toLocaleString('en-US');

function frame(el, {title, intro, notice}) {
  el.innerHTML = '';
  const head = document.createElement('div'); head.className = 'a1-demo-head';
  head.innerHTML = `<span class="a1-kicker">Interactive</span><h4>${title}</h4>${intro ? `<p class="a1-try">${intro}</p>` : ''}`;
  const controls = document.createElement('div'); controls.className = 'a1-controls';
  const output = document.createElement('div'); output.className = 'a1-output'; output.setAttribute('aria-live', 'polite');
  el.append(head, controls, output);
  if (notice) { const p = document.createElement('p'); p.className = 'a1-notice'; p.innerHTML = `<b>What to notice.</b> ${notice}`; el.append(p); }
  return {controls, output};
}
function field(parent, label, input) {
  const wrap = document.createElement('label'); wrap.className = 'a1-field';
  const cap = document.createElement('span'); cap.innerHTML = label; wrap.append(cap, input); parent.append(wrap); return cap;
}
function textInput(value, rows = 1) {
  const i = document.createElement(rows > 1 ? 'textarea' : 'input');
  if (rows > 1) i.rows = rows; else i.type = 'text';
  i.value = value; i.spellcheck = false; i.autocomplete = 'off'; return i;
}
function select(options, value) {
  const s = document.createElement('select');
  for (const [v, t] of options) { const o = document.createElement('option'); o.value = v; o.textContent = t; s.append(o); }
  s.value = value; return s;
}
function buttons(parent, list) {
  const row = document.createElement('div'); row.className = 'a1-actions';
  for (const [text, fn] of list) { const b = document.createElement('button'); b.type = 'button'; b.textContent = text; b.addEventListener('click', fn); row.append(b); }
  parent.append(row); return row;
}

// ---------- 1. Text, code points, bytes ----------
function bytesDemo(el) {
  const {controls, output} = frame(el, {
    title: 'From characters to bytes',
    intro: 'Type an accented letter, a Chinese character or an emoji and watch the byte count grow.',
    notice: 'ASCII characters cost one UTF-8 byte; é costs two, 世 three, 👋 four. A byte-level tokenizer starts from these bytes, so it never meets an unknown symbol, but plain text gets long fast.'});
  const input = textInput('héllo 世界 👋'); field(controls, 'Text', input);
  const draw = () => {
    const chars = Array.from(input.value);
    const rows = chars.map(ch => {
      const cp = ch.codePointAt(0), b = utf8(ch);
      return `<tr><td class="a1-big">${visible(ch)}</td><td><code>U+${cp.toString(16).toUpperCase().padStart(4, '0')}</code></td><td>${b.map(x => `<code class="a1-byte">${hex(x)}</code>`).join(' ')}</td><td>${b.length}</td></tr>`;
    }).join('');
    const u8 = utf8(input.value).length, u16 = chars.reduce((s, c) => s + (c.codePointAt(0) > 0xffff ? 4 : 2), 0), u32 = chars.length * 4;
    output.innerHTML = `<div class="a1-table"><table><thead><tr><th>Character</th><th>Code point</th><th>UTF-8 bytes (hex)</th><th>Bytes</th></tr></thead><tbody>${rows || '<tr><td colspan="4">Type something above.</td></tr>'}</tbody></table></div>
      <p class="a1-result">${n(chars.length)} characters. Encoded size: <strong>UTF-8 ${n(u8)} bytes</strong>, UTF-16 ${n(u16)} bytes, UTF-32 ${n(u32)} bytes.</p>`;
  };
  input.addEventListener('input', draw); draw();
}

// ---------- 2. Pre-tokenization ----------
const KIND = {contraction: 'Contraction', letters: 'Letters', numbers: 'Numbers', symbols: 'Punctuation', space: 'Whitespace'};
function pretokDemo(el) {
  const {controls, output} = frame(el, {
    title: 'The GPT-2 pre-tokenizer',
    intro: 'Edit the text, then switch off special-token splitting and see what happens to <|endoftext|>.',
    notice: 'Spaces stick to the start of the following word, so “ the” and “the” are different pre-tokens. Without the split, <|endoftext|> is cut into ordinary punctuation and letters, and the two documents can leak into each other.'});
  const input = textInput("Once upon a time, Lily's cat found 3 shiny stones!<|endoftext|>The  next day, it rained.", 3);
  field(controls, 'Text', input);
  const mode = select([['on', 'Split on them first'], ['off', 'Ignore them']], 'on'); field(controls, 'Special tokens', mode);
  const draw = () => {
    const specials = mode.value === 'on' ? ['<|endoftext|>'] : [];
    let html = '', total = 0;
    for (const seg of splitSpecial(input.value, specials)) {
      if (seg.special) { html += chip(seg.text, 'a1-special'); continue; }
      for (const p of regexPieces(seg.text)) { html += `<span class="a1-chip a1-k-${p.kind}" title="${KIND[p.kind]}">${visible(p.text)}</span>`; total++; }
    }
    const counts = countPretokens(input.value, {specials});
    output.innerHTML = `<div class="a1-legend">${Object.entries(KIND).map(([k, v]) => `<span><i class="a1-k-${k}"></i>${v}</span>`).join('')}${specials.length ? '<span><i class="a1-special"></i>Special token</span>' : ''}</div>
      <div class="a1-chips">${html}</div>
      <p class="a1-result">${n(total)} pre-tokens, ${n(counts.size)} distinct. Only the distinct ones and their counts are kept for training.</p>`;
  };
  input.addEventListener('input', draw); mode.addEventListener('change', draw); draw();
}

// ---------- 3. BPE training, one merge at a time ----------
const TOY = 'low low low low low\nlower lower widest widest widest\nnewest newest newest newest newest newest';
function pairLabel([a, b]) { return `${chip(show(a))}<span class="a1-plus">+</span>${chip(show(b))}`; }
function bpeDemo(el) {
  const {controls, output} = frame(el, {
    title: 'Train BPE one merge at a time',
    intro: 'Press “Next merge” and follow the winning pair. The first merge is a tie between (e, s) and (s, t).',
    notice: 'Each merge only rewrites the words that contain the winning pair, and most pair counts do not change at all. The naive loop still recounts everything on every merge. Part 1.4 removes that waste.'});
  const corpus = textInput(TOY, 3); field(controls, 'Training text', corpus);
  const mode = select([['space', 'Whitespace (handout example)'], ['regex', 'GPT-2 regex']], 'space'); field(controls, 'Pre-tokenization', mode);
  let history;
  const reset = () => { history = [{words: initWords(countPretokens(corpus.value, {mode: mode.value})), best: null}]; draw(); };
  const next = () => {
    const cur = history.at(-1), s = step(cur.words);
    if (s) history.push({words: s.words, best: s.best, ranked: s.ranked}); draw();
  };
  buttons(el.insertBefore(document.createElement('div'), output), [
    ['Next merge', next], ['Run 10 merges', () => { for (let i = 0; i < 10; i++) next(); }], ['Back', () => { if (history.length > 1) history.pop(); draw(); }], ['Reset', reset]]);
  function draw() {
    const cur = history.at(-1), k = history.length - 1, last = cur.best;
    const merged = last ? last.pair[0] + last.pair[1] : null;
    const ranked = rankedPairs(countPairs(cur.words));
    const top = ranked[0];
    const words = [...cur.words].sort((a, b) => b.freq - a.freq).slice(0, 14).map(w =>
      `<tr><td>${chip(w.text)}</td><td>${n(w.freq)}</td><td><div class="a1-chips tight">${w.tokens.map(t => chip(show(t), t === merged ? 'a1-new' : '')).join('')}</div></td></tr>`).join('');
    const tieCount = top ? ranked.filter(r => r.count === top.count).length : 0;
    const pairs = ranked.slice(0, 8).map((r, i) => `<tr class="${i === 0 ? 'a1-win' : r.count === top.count ? 'a1-tie' : ''}"><td>${pairLabel(r.pair)}</td><td>${n(r.count)}</td><td>${i === 0 ? 'merge next' : r.count === top.count ? 'tied, loses' : ''}</td></tr>`).join('');
    const merges = history.slice(1).map(h =>`<li>${pairLabel(h.best.pair)}</li>`).join('');
    output.innerHTML = `<p class="a1-result">${k ? `Merge ${k}: ${pairLabel(last.pair)} → ${chip(show(merged), 'a1-new')} (count ${n(last.count)}).` : 'No merges yet: every word is a sequence of single bytes.'}
      ${top ? `Next: ${pairLabel(top.pair)} with count ${n(top.count)}${tieCount > 1 ? `, ahead of ${tieCount - 1} tied pair${tieCount > 2 ? 's' : ''} because it is the lexicographically greater one` : ''}.` : ' No pairs left to merge.'}</p>
      <div class="a1-split">
        <div><h5>Pre-tokens</h5><div class="a1-table"><table><thead><tr><th>Word</th><th>Count</th><th>Current tokens</th></tr></thead><tbody>${words}</tbody></table></div></div>
        <div><h5>Pair counts</h5><div class="a1-table"><table><thead><tr><th>Pair</th><th>Count</th><th></th></tr></thead><tbody>${pairs || '<tr><td colspan="3">None</td></tr>'}</tbody></table></div></div>
      </div>
      <h5>Merges so far</h5>${merges ? `<ol class="a1-merges">${merges}</ol>` : '<p class="a1-muted">None yet.</p>'}`;
  }
  corpus.addEventListener('input', reset); mode.addEventListener('change', reset); reset();
}

// ---------- 4. Chunk boundaries ----------
function rng(seed) { return () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 32; }; }
function chunkDemo(el) {
  const {controls, output} = frame(el, {
    title: 'Cutting a file into chunks without splitting a document',
    intro: 'Raise the number of chunks until two dashed guesses land in the same document.',
    notice: 'Each guess moves forward to the next <|endoftext|>, so no document is ever split between two workers. When two guesses fall inside the same document they move to the same place, and the file gets fewer chunks than requested.'});
  const docs = document.createElement('input'); docs.type = 'range'; docs.min = 4; docs.max = 60; docs.value = 24;
  const chunks = document.createElement('input'); chunks.type = 'range'; chunks.min = 2; chunks.max = 16; chunks.value = 6;
  const docCap = field(controls, '', docs), chunkCap = field(controls, '', chunks);
  let seed = 3;
  buttons(el.insertBefore(document.createElement('div'), output), [['New documents', () => { seed++; draw(); }]]);
  function draw() {
    docCap.innerHTML = `Documents <b>${docs.value}</b>`; chunkCap.innerHTML = `Chunks requested <b>${chunks.value}</b>`;
    const r = rng(seed), lens = Array.from({length: +docs.value}, () => Math.round(20 + 380 * r() ** 2));
    const c = chunkBoundaries(lens, 13, +chunks.value);
    const W = 640, L = 10, R = 630, X = v => L + v / c.size * (R - L);
    let svg = `<svg class="a1-svg" viewBox="0 0 ${W} 150" role="img" aria-label="A file of ${docs.value} documents cut into ${c.boundaries.length - 1} chunks"><title>Chunk boundaries</title>`;
    // documents as alternating bars, separators as thin marks
    let pos = 0;
    lens.forEach((len, i) => { svg += `<rect x="${X(pos)}" y="58" width="${Math.max(X(pos + len) - X(pos), .5)}" height="34" class="${i % 2 ? 'a1-doc-b' : 'a1-doc-a'}"/>`; pos += len; svg += `<rect x="${X(pos)}" y="54" width="${Math.max(X(pos + 13) - X(pos), 1.2)}" height="42" class="a1-sep"/>`; pos += 13; });
    for (let i = 1; i < c.guesses.length - 1; i++) {
      const g = X(c.guesses[i]), s = X(c.snapped[i]);
      svg += `<path d="M${g} 22V100" class="a1-guess"/><path d="M${g} 34H${s}" class="a1-snap" marker-end="url(#a1-arrow)"/>`;
    }
    for (const b of c.boundaries) svg += `<path d="M${X(b)} 48V110" class="a1-cut"/>`;
    c.boundaries.slice(0, -1).forEach((b, i) => { const e = c.boundaries[i + 1]; svg += `<text x="${(X(b) + X(e)) / 2}" y="130" text-anchor="middle" class="a1-svg-label">${i + 1}</text>`; });
    svg += `<defs><marker id="a1-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" class="a1-arrowhead"/></marker></defs></svg>`;
    const sizes = c.boundaries.slice(1).map((e, i) => e - c.boundaries[i]);
    output.innerHTML = `<div class="a1-figure">${svg}</div>
      <div class="a1-legend"><span><i class="a1-doc-a"></i>Document</span><span><i class="a1-sep"></i>&lt;|endoftext|&gt;</span><span><i class="a1-guess-key"></i>Even guess</span><span><i class="a1-cut-key"></i>Final boundary</span></div>
      <p class="a1-result">${chunks.value} chunks requested, <strong>${sizes.length} produced</strong>. The largest is ${(Math.max(...sizes) / Math.min(...sizes)).toFixed(1)}× the smallest.</p>`;
  }
  docs.addEventListener('input', draw); chunks.addEventListener('input', draw); draw();
}

const demos = {bytes: bytesDemo, pretok: pretokDemo, bpe: bpeDemo, chunks: chunkDemo};
for (const el of document.querySelectorAll('.a1-demo')) {
  const make = demos[el.dataset.demo];
  if (make && el.dataset.ready !== 'true') { make(el); el.dataset.ready = 'true'; }
}
