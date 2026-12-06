// Browser/Node port of src/features.py :: rule_features (1:1, checked by tests/test_parity.py)
// Lexicons (SYL_EXC, SYL_PROJECT, ZIPF) are injected by the page or by the Node test.
(function (root) {
  const RARE_ZIPF = 4.0, LONG_WORD = 7;
  const ABBREV = new Set(["mr","mrs","ms","dr","prof","st","vs","etc","eg","ie","us","uk","no","fig","jr","sr","inc","ltd","co","mt","approx","e.g","i.e"]);
  const SUBORDINATORS = new Set(["that","which","who","whom","whose","when","where","while","whereas","although","though","because","if","unless","whether","until","since"]);

  const LIGATURES = { "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl" };
  const URLISH = /(www\.|https?:|@|\.(com|org|edu|net|kr|co)\b)/i;
  function normalize(text) {
    let t = text;
    for (const [k, v] of Object.entries(LIGATURES)) t = t.split(k).join(v);
    t = t.normalize("NFD").replace(/[̀-ͯ]/g, "");
    t = t.replace(/’/g, "'").replace(/‘/g, "'");
    t = t.replace(/“/g, '"').replace(/”/g, '"');
    t = t.replace(/—/g, " — ").replace(/–/g, " – ");
    t = t.replace(/[ \t ]+/g, " ");
    t = t.replace(/\s*\n\s*/g, " ");
    return t.trim();
  }

  function splitSentences(text) {
    const t = normalize(text);
    const re = /([.!?])(["')\]]*)\s+(?=["'(\[]?[A-Z0-9])/g;
    const out = []; let start = 0, m;
    while ((m = re.exec(t)) !== null) {
      const end = m.index + m[1].length + m[2].length;
      if (m[1] === ".") {
        const before = t.slice(start, m.index);
        const last = before ? before.split(/[\s("']+/).pop().toLowerCase() : "";
        if (ABBREV.has(last.replace(/\.+$/, "")) || /^[a-z]$/.test(last) || /^(?:[a-z]\.)+[a-z]$/.test(last)) continue;
      }
      const seg = t.slice(start, end).trim();
      if (seg) out.push(seg);
      start = m.index + m[0].length;
    }
    const tail = t.slice(start).trim();
    if (tail) out.push(tail);
    return out;
  }

  function tokenize(text) {
    const toks = [];
    for (const chunk of normalize(text).split(/[\s\-\u2010\u2011\u2012\u2013\u2014\uff0d/]+/)) {
      if (URLISH.test(chunk)) continue;
      let c = chunk.replace(/(?<=[A-Za-z])\.(?=[A-Za-z])/g, "");
      c = c.replace(/^[^A-Za-z0-9']+|[^A-Za-z0-9']+$/g, "").replace(/^'+|'+$/g, "");
      if (c && /^[A-Za-z]+(?:'[A-Za-z]+)*$/.test(c)) toks.push(c);
    }
    return toks;
  }

  function heuristicSyllables(word) {
    let w = word.toLowerCase().replace(/'/g, "");
    if (w.length <= 3) return 1;
    w = w.replace(/(?:[^laeiouy]es|ed|[^laeiouy]e)$/, "");
    w = w.replace(/^y/, "");
    const g = w.match(/[aeiouy]{1,2}/g);
    return Math.max(1, g ? g.length : 0);
  }

  function makeExtractor(LEX) {
    const SYL_EXC = LEX.SYL_EXC, SYL_PROJECT = LEX.SYL_PROJECT, ZIPF = LEX.ZIPF;
    function syllables(word) {
      let w = word.toLowerCase();
      if (w.endsWith("'s") && w.length > 2) w = w.slice(0, -2);
      if (Object.prototype.hasOwnProperty.call(SYL_PROJECT, w)) return SYL_PROJECT[w];
      if (Object.prototype.hasOwnProperty.call(SYL_EXC, w)) return SYL_EXC[w];
      return heuristicSyllables(w);
    }
    function zipf(word) {
      const w = word.toLowerCase();
      if (Object.prototype.hasOwnProperty.call(ZIPF, w)) return ZIPF[w];
      if (w.endsWith("'s") && Object.prototype.hasOwnProperty.call(ZIPF, w.slice(0, -2))) return ZIPF[w.slice(0, -2)];
      return 0.0;
    }
    function mattr(tokens, window) {
      const toks = tokens.map(t => t.toLowerCase()); const n = toks.length;
      if (n === 0) return null;
      if (n <= window) return new Set(toks).size / n;
      let s = 0; const k = n - window + 1;
      for (let i = 0; i < k; i++) s += new Set(toks.slice(i, i + window)).size / window;
      return s / k;
    }
    function ruleFeatures(text) {
      const sents = splitSentences(text);
      const perSent = sents.map(tokenize).filter(t => t.length);
      const toks = perSent.flat();
      const W = toks.length, S = perSent.length;
      const f = { word_count: W, sentence_count: S };
      if (W === 0 || S === 0) return f;
      const lower = toks.map(t => t.toLowerCase());
      const letters = toks.map(t => t.replace(/'/g, "").length);
      const syl = toks.map(syllables);
      const z = toks.map(zipf);
      const sum = a => a.reduce((x, y) => x + y, 0);
      const uniq = new Set(lower).size, sylSum = sum(syl);
      Object.assign(f, {
        mean_sentence_length_words: W / S,
        max_sentence_length_words: Math.max(...perSent.map(s => s.length)),
        unique_word_count: uniq,
        type_token_ratio: uniq / W,
        mattr_50: mattr(toks, 50),
        mean_word_length_chars: sum(letters) / W,
        long_word_ratio_7plus: letters.filter(n => n >= LONG_WORD).length / W,
        syllable_count: sylSum,
        syllables_per_word: sylSum / W,
        polysyllable_ratio_3plus: syl.filter(n => n >= 3).length / W,
        flesch_reading_ease: 206.835 - 1.015 * (W / S) - 84.6 * (sylSum / W),
        fk_grade_level: 0.39 * (W / S) + 11.8 * (sylSum / W) - 15.59,
        mean_zipf: sum(z) / W,
        rare_word_ratio_zipf_lt4: z.filter(v => v < RARE_ZIPF).length / W,
        subordinators_per_sentence: lower.filter(t => SUBORDINATORS.has(t)).length / S,
      });
      // per-token detail for the demo's highlighting
      f._tokens = toks.map((t, i) => ({ t, syl: syl[i], zipf: z[i] }));
      f._sentences = perSent.map(s => s.length);
      return f;
    }
    return { ruleFeatures, syllables, zipf, tokenize, splitSentences };
  }

  const api = { normalize, splitSentences, tokenize, heuristicSyllables, makeExtractor };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.CSATFeatures = api;
})(typeof window !== "undefined" ? window : globalThis);
