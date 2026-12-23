/*
  Hero pictures: one drawing under the title of a post or note.
  - [data-hero="name"]: draws scenes[name] on the canvas inside it
  A page picks its picture with `hero: name` in the front matter.
  Loaded on demand by interactive.js.

  A scene draws on a 760 by 300 plate, and it is one of these:
  - still: only `draw`
  - animated: `dur` is the length of the loop in seconds, `t` runs from 0 to 1, and `still` is
    the frame for readers who ask for less motion
  - cursor: `hover: true`, and `p` is the cursor, { x, y, down, sx }, or null when it is away.
    `sx` is the x at which a drag started.
  The dice are animated and also turn with a drag, which `turn` holds.

    D(x, y, r, opacity, accent)       a dot
    L(path, width, opacity, accent)   a line
    P(path, opacity, accent)          a filled shape
*/

const W = 760;
const H = 300;
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const unit = (v) => clamp(v, 0, 1);
const range = (n) => Array.from({ length: n }, (_, i) => i);

/* A repeatable number from 0 to 1 for each n */
function hash(n) {
  const s = Math.sin(n * 12.9898) * 43758.5453;
  return s - Math.floor(s);
}

function person(P, x, y, size, o, accent) {
  const head = size * 0.27;
  const body = size * 0.46;
  const hy = y - size * 0.3;
  P(`M${x - head} ${hy}a${head} ${head} 0 1 0 ${2 * head} 0a${head} ${head} 0 1 0 ${-2 * head} 0Z`, o, accent);
  P(`M${x - body} ${y + size * 0.5}a${body} ${body * 0.92} 0 0 1 ${2 * body} 0Z`, o, accent);
}

const scenes = {
  // Animated. A warp runs when all its data is there.
  gpu: {
    label: 'Nine warps of 32 threads. The warp that has all its data runs while the others wait.',
    dur: 14,
    still: 0.34,
    draw({ t, D }) {
      const order = [0, 5, 2, 7, 4, 1, 8, 3, 6];
      const n = order.length;
      order.forEach((slot, row) => {
        const since = (t * n - slot + n) % n; // turns since the warp last ran
        for (let c = 0; c < 32; c++) {
          const x = 70 + c * 20;
          const y = 46 + row * 26;
          if (since < 1) {
            D(x, y, 3.4 + 3 * unit(Math.sin(Math.PI * since) * 1.6), 1, true);
          } else {
            const got = unit((since - 1.2 - 5.6 * hash(c + row * 57 + 3)) * 2);
            D(x, y, 1.3 + 2.1 * got, 0.3 + 0.5 * got);
          }
        }
      });
    },
  },

  // Animated. One tile of C at a time, from a strip of A and a strip of B.
  matmul: {
    label: 'Matrices A, B and C, with one tile of C computed from a strip of A and a strip of B.',
    dur: 30,
    still: 0.57,
    draw({ t, D }) {
      const [M, K, N, tileM, tileN] = [10, 14, 48, 5, 8];
      const step = 10.4;
      const at = Math.min(11.999, t * 12.8); // 12 tiles, then a short rest
      const tile = Math.floor(at);
      const k = (at - tile) * K;
      const row = Math.floor(tile / 6);
      const col = tile % 6;
      const left = (c) => 52 + c * step;
      const right = (c) => 68 + (K + c) * step;
      const upper = (r) => 22 + r * step;
      const lower = (r) => 38 + (K + r) * step;
      const input = (x, y, inStrip, q) => {
        const hot = inStrip && Math.floor(k) === q;
        if (hot) D(x, y, 4, 1, true);
        else D(x, y, inStrip ? 2.9 : 1.5, inStrip ? 0.75 : 0.32);
      };
      for (let q = 0; q < K; q++) {
        for (let i = 0; i < M; i++) input(left(q), lower(i), Math.floor(i / tileM) === row, q);
        for (let j = 0; j < N; j++) input(right(j), upper(q), Math.floor(j / tileN) === col, q);
      }
      for (let i = 0; i < M; i++) {
        for (let j = 0; j < N; j++) {
          const n = Math.floor(i / tileM) * 6 + Math.floor(j / tileN);
          if (n === tile) D(right(j), lower(i), 1.5 + (2.7 * k) / K, 0.4 + (0.6 * k) / K, true);
          else D(right(j), lower(i), n < tile ? 3.6 : 1.5, n < tile ? 0.85 : 0.32);
        }
      }
    },
  },

  // Still. 32 products of one FFMA beside 16 x 8 x 16 products of one mma, at one scale.
  'tensor-cores': {
    label: 'The 32 products of one FFMA instruction beside the 2,048 products of one mma instruction.',
    draw({ D }) {
      const step = 7.2;
      for (let i = 0; i < 32; i++) D(58 + (i % 4) * step, 125 + Math.floor(i / 4) * step, 2.4, 0.9);
      for (let k = 0; k < 16; k++) {
        const x = 168 + (k % 8) * 69;
        const y = 30 + Math.floor(k / 8) * 128;
        for (let i = 0; i < 16; i++) for (let j = 0; j < 8; j++) D(x + j * step, y + i * step, 2.3, 0.85, true);
      }
    },
  },

  // Animated. Only one tile of scores exists at a time.
  'flash-attention': {
    label: 'The attention scores as a triangle above the tokens, computed one tile at a time.',
    dur: 26,
    still: 0.7,
    draw({ t, D }) {
      const [N, T] = [36, 4];
      const step = 18.4;
      const tiles = range(N / T).flatMap((a) => range(a + 1).map((b) => [a, b]));
      const at = Math.min(tiles.length - 0.001, t * (tiles.length + 2.5));
      const [ta, tb] = tiles[Math.floor(at)];
      for (let i = 0; i < N; i++) {
        const a = Math.floor(i / T);
        for (let j = 0; j <= i; j++) {
          const age = a === ta ? tb - Math.floor(j / T) : -1; // tiles since this one was used
          const x = 58 + ((i + j) / 2) * step;
          const y = 262 - (i - j) * 7.1;
          if (age === 0) D(x, y, 4.1, 1, true);
          else if (age > 0) D(x, y, 1.3 + 1.9 / age, 0.3 + 0.35 / age);
          else D(x, y, 1.3, 0.3);
        }
        const done = a < ta ? 1 : a === ta ? (tb + (at % 1)) / (a + 1) : 0;
        D(58 + i * step, 281, 1.6 + 3.2 * done, 0.35 + 0.6 * done);
      }
    },
  },

  // Animated. The last token collects from the tokens before it, one layer at a time.
  transformer: {
    label:
      'Tokens in columns going up through three layers. The last token collects from the tokens before it and then predicts the next one.',
    dur: 10,
    still: 0.9,
    draw({ t, D, L }) {
      const [n, layers, dx, dy] = [9, 3, 58, 84];
      const last = n - 1;
      const at = Math.min(1, t * 1.25) * (layers + 0.9); // layers passed, then the prediction
      const X = (i) => 66 + i * dx;
      const Y = (l) => 276 - l * dy;
      const weight = (i, j, l) => (i === j ? 0.5 : Math.abs(Math.sin(i * 3.1 + j * 7.7 + l * 5.3)) ** 3);
      for (let l = 0; l < layers; l++) {
        for (let i = 0; i < n; i++) {
          for (let j = 0; j <= i; j++) L(`M${X(j)} ${Y(l)}L${X(i)} ${Y(l + 1)}`, 0.7, 0.1 + 0.22 * weight(i, j, l));
        }
        const done = unit(at - l);
        if (!done) continue;
        for (let j = 0; j < n; j++) {
          const w = weight(last, j, l);
          const end = `${X(j) + (X(last) - X(j)) * done} ${Y(l) - dy * done}`;
          L(`M${X(j)} ${Y(l)}L${end}`, 0.8 + 1.9 * w, 0.35 + 0.65 * w, true);
        }
      }
      for (let l = 0; l <= layers; l++) {
        for (let i = 0; i < last; i++) D(X(i), Y(l), 3.4, 0.8);
        const lit = unit((at - l) * 4 + 1); // grows as the lines arrive
        D(X(last), Y(l), 3.4 + 3.6 * lit, 0.8 + 0.2 * lit, lit > 0);
      }
      const out = unit((at - layers) * 1.6);
      [0.07, 0.16, 0.56, 0.1, 0.05, 0.04].forEach((prob, i) => {
        const x = X(last) + 62 + i * 21;
        L(`M${x} 150v${-prob * 210 * out}`, 10, i === 2 ? 1 : 0.5, i === 2);
      });
    },
  },

  // Cursor. Hover moves two positions together, and a drag changes the distance between them.
  rope: {
    label: 'Small hands that turn with position, quickly in the top row and slowly in the bottom row.',
    hover: true,
    draw({ p, D, L }) {
      const [n, pairs, dx] = [30, 7, 23];
      const position = (x) => (x - 47) / dx;
      let gap = 6;
      let first = 14;
      if (p?.down) {
        gap = clamp(Math.abs(p.x - p.sx) / dx, 1, n - 1);
        first = position(Math.min(p.x, p.sx));
      } else if (p) first = position(p.x) - gap / 2;
      first = clamp(first, 0, n - 1 - gap);
      for (let k = 0; k < pairs; k++) {
        const theta = 10000 ** (-k / 8);
        for (let c = 0; c < n; c++) {
          const near = Math.max(0, 1 - Math.abs(c - first), 1 - Math.abs(c - first - gap));
          const angle = c * theta - Math.PI / 2;
          const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
          const [x, y] = [47 + c * dx, 44 + k * 36];
          const len = 11 + 3.5 * near;
          L(`M${x - cos * 2} ${y - sin * 2}L${x + cos * len} ${y + sin * len}`, 1.2 + 1.4 * near, 0.45 + 0.55 * near, near > 0.3);
          D(x + cos * len, y + sin * len, 2.2 + 1.4 * near, 0.75 + 0.25 * near, near > 0.3);
        }
      }
    },
  },

  // Still. Each row is one more merge, from running BPE on the text.
  bpe: {
    label: 'Characters at the top that merge into longer tokens row by row.',
    init() {
      let words = ' the cat saw the hat then the cat sat'.split(/(?= )/).map((w) => w.split(''));
      const rows = [words.map((w) => w.map((s) => ({ s })))];
      while (rows.length < 9) {
        const counts = new Map();
        for (const w of words) {
          for (let i = 0; i + 1 < w.length; i++) {
            const pair = `${w[i]}|${w[i + 1]}`;
            counts.set(pair, (counts.get(pair) || 0) + 1);
          }
        }
        // the most common pair, and the later one in the alphabet on a tie
        const [best] = [...counts].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? 1 : -1))[0];
        const [a, b] = best.split('|');
        const row = words.map((w) => {
          const out = [];
          for (let i = 0; i < w.length; i++) {
            if (w[i] === a && w[i + 1] === b) {
              out.push({ s: a + b, fresh: true });
              i++;
            } else out.push({ s: w[i] });
          }
          return out;
        });
        rows.push(row);
        words = row.map((w) => w.map((token) => token.s));
      }
      return rows.map((row) => row.flat());
    },
    draw({ D, L, data: rows }) {
      const dx = 18.5;
      rows.forEach((row, r) => {
        const y = 34 + r * 29;
        let x = 47;
        for (const { s, fresh } of row) {
          const len = (s.length - 1) * dx;
          if (len) L(`M${x} ${y}h${len}`, 9, fresh ? 1 : 0.72, fresh);
          else D(x, y, 3, 0.5);
          x += len + dx;
        }
      });
    },
  },

  // Cursor. Training starts at the cursor.
  training: {
    label: 'A path of gradient descent with momentum across a field where smaller dots mean lower loss.',
    hover: true,
    draw({ p, D, L }) {
      const [cx, cy, zoom] = [452, 158, 34];
      const [cos, sin] = [Math.cos(-0.2), Math.sin(-0.2)];
      const weights = (x, y) => {
        const [a, b] = [(x - cx) / zoom, (y - cy) / zoom];
        return [a * cos + b * sin, b * cos - a * sin];
      };
      for (let r = 0; r < 20; r++) {
        for (let c = 0; c < 50; c++) {
          const [x, y] = [25 + c * 14.5, 13 + r * 14.5];
          const [u, v] = weights(x, y);
          D(x, y, Math.min(5.4, 0.6 + 1.35 * Math.sqrt(0.055 * u * u + 0.62 * v * v)), 0.34);
        }
      }
      let [u, v] = p ? weights(p.x, p.y) : [-10.4, -4.6];
      let [mu, mv] = [0, 0];
      const path = range(46).map(() => {
        const point = [cx + zoom * (u * cos - v * sin), cy + zoom * (u * sin + v * cos)];
        mu = 0.8 * mu + 0.1 * u;
        mv = 0.8 * mv + v;
        u -= 0.3 * mu;
        v -= 0.3 * mv;
        return point;
      });
      L(`M${path.map((q) => q.join(' ')).join('L')}`, 1.6, 0.9, true);
      path.forEach(([x, y], i) => D(x, y, i === path.length - 1 ? 7 : 2.6, 1, true));
    },
  },

  // Animated. All the tokens go through in one pass.
  'system-1': {
    label: 'Many input tokens that go through one point at the same time and give three answers.',
    dur: 7,
    still: 0.8,
    draw({ t, D, L }) {
      const [cx, cy, n] = [430, 150, 40];
      const pass = t * 2.4;
      const u = unit(pass) ** 2 * (3 - 2 * unit(pass));
      const hit = unit((pass - 0.95) * 5);
      const out = unit((pass - 1.05) * 3);
      const bezier = (a, b, c, d) =>
        (1 - u) ** 3 * a + 3 * (1 - u) ** 2 * u * b + 3 * (1 - u) * u * u * c + u ** 3 * d;
      for (let i = 0; i < n; i++) {
        const y = 20 + (i * 260) / (n - 1);
        L(`M70 ${y}C250 ${y} 270 ${cy} ${cx} ${cy}`, 0.8, 0.3);
        D(70, y, 2.5, 0.85);
        if (pass < 1) D(bezier(70, 250, 270, cx), bezier(y, y, cy, cy), 2.4, 1, true);
      }
      // a choice of 3, a score from 1 to 5, and a yes or no
      for (const [y, options, answer] of [[74, 3, 0], [150, 5, 3], [226, 2, 0]]) {
        L(`M${cx} ${cy}C510 ${cy} 510 ${y} 578 ${y}`, 1.2, 0.35 + 0.5 * out, out > 0.5);
        for (let i = 0; i < options; i++) {
          if (i === answer) D(600 + i * 26, y, 4 + 5 * out, 0.5 + 0.5 * out, out > 0.2);
          else D(600 + i * 26, y, 4, 0.4);
        }
      }
      D(cx, cy, 8 + 5 * hit * (1 - 0.5 * out), 1, hit > 0.3);
    },
  },

  // Still. The ring is the session, and the keys are its tokens. The old ones have expired.
  auth: {
    label: 'A ring with nine keys. The older keys are faded, and only the newest one is highlighted.',
    draw({ L }) {
      const [cx, cy, ring, bow, half, length] = [380, 82, 66, 13, 3.4, 128];
      const keys = 9;
      const circle = (x, y, r) => `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`;
      L(circle(cx, cy, ring), 2.6, 0.85);
      for (let i = 0; i < keys; i++) {
        const newest = i === keys - 1;
        const o = newest ? 1 : 0.16 + 0.085 * i;
        const angle = ((i - (keys - 1) / 2) * 21.5 * Math.PI) / 180;
        const [sin, cos] = [Math.sin(angle), Math.cos(angle)];
        const start = ring + 4;
        // a point at `along` from the center of the ring, and `side` across the key
        const at = (along, side) => `${cx + along * sin - side * cos} ${cy + along * cos + side * sin}`;
        const neck = start + Math.sqrt(bow * bow - half * half);
        const tip = start + length;
        const teeth = range(4).flatMap((k) => {
          const end = tip - 9 - k * 9;
          const depth = half + 4 + 8 * hash(i * 7 + k + 2);
          return [at(end, half), at(end, depth), at(end - 5, depth), at(end - 5, half)];
        });
        const outline = [at(neck, -half), at(tip - 4, -half), at(tip, 0), at(tip - 4, half), ...teeth, at(neck, half)];
        L(`M${outline.join('L')}A${bow} ${bow} 0 1 1 ${at(neck, -half)}Z`, 1.5, o, newest);
        L(circle(cx + start * sin, cy + start * cos, 5.5), 1.3, o, newest);
      }
    },
  },

  // Still. Alice is in a group, the group can view an album, and the photo is in the album.
  rebac: {
    label: 'A path from a person to a group, from the group to an album, and from the album to a photo.',
    draw({ D, L, P }) {
      const y = 150;
      const frame = (cx, cy, w, h) => `M${cx - w / 2} ${cy - h / 2}h${w}v${h}h${-w}Z`;
      const link = (from, to) => {
        L(`M${from} ${y}H${to}`, 1.8, 1, true);
        D(from, y, 3.6, 1, true);
        D(to, y, 3.6, 1, true);
      };

      person(P, 74, y, 66, 1, true);
      link(118, 192);

      L(`M206 ${y}a58 58 0 1 0 116 0a58 58 0 1 0 -116 0Z`, 1.4, 0.75);
      person(P, 236, y - 6, 34, 0.45);
      person(P, 292, y - 6, 34, 0.45);
      person(P, 264, y + 8, 40, 1, true);
      link(336, 404);

      const [ax, w, h] = [474, 108, 84];
      L(frame(ax, y, w, h), 1.4, 0.85);
      for (const [d, o] of [[9, 0.55], [18, 0.3]]) {
        L(`M${ax - w / 2 + d} ${y - h / 2 - d + 9}v-9h${w}v${h}h-9`, 1.4, o);
      }
      for (let i = 0; i < 6; i++) {
        const here = i === 4;
        const cell = frame(ax - 31 + (i % 3) * 31, y - 17 + Math.floor(i / 3) * 34, 22, 25);
        P(cell, here ? 1 : 0.28, here);
      }
      link(560, 612);

      const [px, pw, ph] = [676, 100, 78];
      L(frame(px, y, pw, ph), 1.8, 1, true);
      L(`M${px - 40} ${y + 27}L${px - 14} ${y - 6}L${px + 4} ${y + 15}L${px + 17} ${y + 1}L${px + 40} ${y + 27}Z`, 1.6, 1, true);
      D(px + 24, y - 19, 6, 1, true);
    },
  },

  // Animated. Short steps between close ideas, then long steps between distant ones.
  learning: {
    label: 'A path with short steps between close dots and then long steps between distant dots.',
    dur: 14,
    still: 0.85,
    draw({ t, D, L }) {
      const near = (c, r) => [44 + c * 13, 26 + r * 13];
      const far = (c, r) => [446 + c * 62, 26 + r * 62];
      for (let c = 0; c < 23; c++) for (let r = 0; r < 20; r++) D(...near(c, r), 1.8, 0.42);
      for (let c = 0; c < 5; c++) for (let r = 0; r < 5; r++) D(...far(c, r), 4.6, 0.42);
      const focused = [
        [3, 9], [5, 8], [4, 10], [6, 11], [7, 9], [6, 7], [8, 8], [9, 10], [8, 12], [10, 11],
        [11, 9], [10, 7], [12, 8], [13, 10], [12, 12], [14, 11], [15, 9], [17, 10], [19, 9], [21, 10],
      ].map((q) => near(...q));
      const diffuse = [[0, 3], [1, 0], [2, 4], [3, 1], [4, 3]].map((q) => far(...q));
      const points = [...focused, ...diffuse];
      const at = unit(t * 1.25) * (points.length - 1); // the path is complete for the last fifth of the loop
      const done = points.slice(0, Math.floor(at) + 1);
      const [from, to] = [done.at(-1), points[done.length] ?? done.at(-1)];
      const tip = from.map((v, i) => v + (to[i] - v) * (at % 1));
      L(`M${[...done, tip].map((q) => q.join(' ')).join('L')}`, 1.7, 0.95, true);
      done.forEach((q, i) => {
        const size = i === points.length - 1 ? 11 : i < focused.length ? 3 : 5.4;
        D(...q, size, 1, true);
      });
    },
  },

  // Animated, and a drag spins them. The last one comes to rest on a six.
  dice: {
    label: 'Six dice, where the last one shows a six.',
    dur: 18,
    still: 0,
    hover: true,
    spins: true,
    draw({ t, turn, L, P }) {
      // number, direction of the face, and the two directions along it
      const faces = [
        [1, [0, 0, 1], [1, 0, 0], [0, 1, 0]],
        [6, [0, 0, -1], [1, 0, 0], [0, 1, 0]],
        [2, [0, 1, 0], [1, 0, 0], [0, 0, 1]],
        [5, [0, -1, 0], [1, 0, 0], [0, 0, 1]],
        [3, [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [4, [-1, 0, 0], [0, 1, 0], [0, 0, 1]],
      ];
      const pips = (n) => [
        ...(n % 2 ? [[0, 0]] : []),
        ...(n > 1 ? [[-1, -1], [1, 1]] : []),
        ...(n > 3 ? [[-1, 1], [1, -1]] : []),
        ...(n > 5 ? [[-1, 0], [1, 0]] : []),
      ];
      const spin = (a, b, angle) => [
        a * Math.cos(angle) - b * Math.sin(angle),
        a * Math.sin(angle) + b * Math.cos(angle),
      ];
      for (let i = 0; i < 6; i++) {
        const landed = i === 5;
        const tilt = landed ? 0 : (5 - i) * 0.62;
        const yaw = Math.PI + 0.5 + tilt * 1.1 + (landed ? 0 : 2 * Math.PI * t);
        const cx = 66 + i * 125;
        const cy = 176 - Math.abs(Math.sin((i + 0.5) * 1.25)) * 76 * (1 - i / 5);
        const size = 33 + i * 0.8;
        const o = 0.2 + 0.16 * i;
        const rotate = ([x, y, z]) => {
          [x, y] = spin(x, y, tilt * 0.9);
          [z, x] = spin(z, x, yaw);
          [y, z] = spin(y, z, 0.52 + tilt * 0.8);
          [z, x] = spin(z, x, turn.x);
          [y, z] = spin(y, z, turn.y);
          return [x, y, z];
        };
        for (const [n, out, across, down] of faces) {
          if (rotate(out)[2] <= 0) continue;
          const at = (u, v) => {
            const [x, y] = rotate(out.map((w, k) => w + across[k] * u + down[k] * v));
            return `${cx + x * size} ${cy + y * size}`;
          };
          L(`M${at(-1, -1)}L${at(1, -1)}L${at(1, 1)}L${at(-1, 1)}Z`, 1.3, o * 0.8, landed);
          for (const [u, v] of pips(n)) {
            const edge = range(16).map((k) => {
              const a = (k * Math.PI) / 8;
              return at(u * 0.52 + 0.19 * Math.cos(a), v * 0.52 + 0.19 * Math.sin(a));
            });
            P(`M${edge.join('L')}Z`, o, landed);
          }
        }
      }
    },
  },

  // Cursor. The goal is at the cursor, and the values and the path follow it.
  rl: {
    label: 'A grid world where larger dots have a higher value, with a path from the start to the goal.',
    hover: true,
    init() {
      const [cols, rows] = [39, 15];
      const wall = (c, r) =>
        (c === 9 && r < 10) || (c === 18 && r > 4) || (c === 27 && r < 9) || (r === 11 && c > 26 && c < 34);
      const key = (c, r) => r * cols + c;
      const around = (c, r) =>
        [[c + 1, r], [c, r + 1], [c, r - 1], [c - 1, r]].filter(
          ([x, y]) => x >= 0 && y >= 0 && x < cols && y < rows && !wall(x, y),
        );
      let world;
      return (c, r) => {
        if (world && (wall(c, r) || key(...world.goal) === key(c, r))) return world;
        const steps = new Map([[key(c, r), 0]]); // steps from each cell to the goal
        const cells = [[c, r]];
        for (const cell of cells) {
          for (const next of around(...cell)) {
            if (steps.has(key(...next))) continue;
            steps.set(key(...next), steps.get(key(...cell)) + 1);
            cells.push(next);
          }
        }
        const path = [[3, 3]];
        while (steps.get(key(...path.at(-1))) > 0) {
          const left = steps.get(key(...path.at(-1))) - 1;
          const best = around(...path.at(-1)).filter((cell) => steps.get(key(...cell)) === left);
          path.push(best[path.length % best.length]);
        }
        world = { goal: [c, r], path, cells: cells.map((cell) => [...cell, 0.955 ** steps.get(key(...cell))]) };
        return world;
      };
    },
    draw({ p, D, L, data: solve }) {
      const at = ([c, r]) => [38 + c * 18, 24 + r * 18];
      const goal = p ? [clamp(Math.round((p.x - 38) / 18), 0, 38), clamp(Math.round((p.y - 24) / 18), 0, 14)] : [34, 4];
      const world = solve(...goal);
      for (const [c, r, value] of world.cells) D(...at([c, r]), 1.1 + 6 * value, 0.28 + 0.5 * value);
      L(`M${world.path.map((cell) => at(cell).join(' ')).join('L')}`, 2.4, 1, true);
      D(...at(world.path[0]), 5, 1, true);
      D(...at(world.goal), 8.5, 1, true);
    },
  },
};

function mount(root) {
  const scene = scenes[root.dataset.hero];
  const canvas = root.querySelector('canvas');
  if (!scene || !canvas) return;

  const ctx = canvas.getContext('2d');
  const data = scene.init?.();
  const before = document.createElement('canvas'); // the last frame before the cursor came or left
  const turn = { x: 0, y: 0, vx: 0, vy: 0 };
  let ink, accent, frame;
  let t = scene.still ?? 0;
  let p = null; // the cursor, smoothed
  let aim = null; // where the cursor really is
  let fade = 0;
  let last = 0;
  let visible = false;

  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', scene.label);

  const loops = () => scene.dur && !reduceMotion.matches;

  function readColors() {
    const style = getComputedStyle(root);
    ink = style.getPropertyValue('--ink').trim();
    accent = style.getPropertyValue('--accent-color').trim();
  }

  function draw() {
    const show = 1 - fade;
    const paint = (o, a) => {
      ctx.globalAlpha = o * show;
      ctx.fillStyle = ctx.strokeStyle = a ? accent : ink;
    };
    const D = (x, y, r, o, a) => {
      paint(o, a);
      ctx.beginPath();
      ctx.arc(x, y, r, 0, 2 * Math.PI);
      ctx.fill();
    };
    const L = (path, width, o, a) => {
      paint(o, a);
      ctx.lineWidth = width;
      ctx.stroke(new Path2D(path));
    };
    const P = (path, o, a) => {
      paint(o, a);
      ctx.fill(new Path2D(path));
    };
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (fade > 0) {
      ctx.globalAlpha = fade;
      ctx.drawImage(before, 0, 0);
    }
    const scale = canvas.width / W;
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.lineCap = ctx.lineJoin = 'round';
    scene.draw({ t, p, turn, data, D, L, P });
  }

  /* After a drag, the dice slow down and stop on a full turn, so the last one shows its six. */
  function settle(dt) {
    if (p?.down) return false;
    let moving = false;
    for (const [axis, speed] of [['x', 'vx'], ['y', 'vy']]) {
      const full = 2 * Math.PI;
      const rest = Math.round((turn[axis] + turn[speed] * 0.35) / full) * full;
      turn[speed] += ((rest - turn[axis]) * 14 - turn[speed] * 5) * dt;
      turn[axis] += turn[speed] * dt;
      if (Math.abs(rest - turn[axis]) + Math.abs(turn[speed]) > 0.004) moving = true;
      else turn[axis] = turn[speed] = 0;
    }
    return moving;
  }

  function tick(now) {
    frame = 0;
    const dt = last ? Math.min(0.05, (now - last) / 1000) : 1 / 60;
    last = now;
    if (loops()) t = (t + dt / scene.dur) % 1;
    fade = Math.max(0, fade - dt * 4);
    let busy = loops() || fade > 0;
    if (p) {
      const k = reduceMotion.matches ? 1 : 1 - Math.exp(-dt * 16);
      p.x += (aim.x - p.x) * k;
      p.y += (aim.y - p.y) * k;
      if (Math.abs(aim.x - p.x) + Math.abs(aim.y - p.y) > 0.1) busy = true;
    }
    if (scene.spins && settle(dt)) busy = true;
    draw();
    if (visible && busy) wake();
    else last = 0;
  }

  function wake() {
    if (!frame) frame = requestAnimationFrame(tick);
  }

  readColors();

  new ResizeObserver(() => {
    if (!canvas.clientWidth) return;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(canvas.clientWidth * ratio);
    canvas.height = Math.round((canvas.width * H) / W);
    fade = 0;
    draw();
  }).observe(canvas);

  new MutationObserver(() => {
    readColors();
    draw();
  }).observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });

  if (scene.dur || scene.hover) {
    new IntersectionObserver((entries) => {
      visible = entries.at(-1).isIntersecting;
      if (visible) wake();
    }).observe(canvas);
  }

  if (scene.dur) {
    reduceMotion.addEventListener('change', () => {
      t = scene.still;
      wake();
    });
  }

  if (!scene.hover) return;
  root.classList.add(scene.spins ? 'hero--spins' : 'hero--hover');

  function crossfade() {
    if (scene.spins || reduceMotion.matches) return;
    before.width = canvas.width;
    before.height = canvas.height;
    before.getContext('2d').drawImage(canvas, 0, 0);
    fade = 1;
  }

  function follow(e) {
    const box = canvas.getBoundingClientRect();
    aim = { x: ((e.clientX - box.left) / box.width) * W, y: ((e.clientY - box.top) / box.height) * H };
    if (!p) {
      crossfade();
      p = { ...aim, down: false };
    }
    wake();
  }

  function leave() {
    if (!p) return;
    crossfade();
    p = null;
    root.classList.remove('is-dragging');
    wake();
  }

  canvas.addEventListener('pointerenter', follow);
  canvas.addEventListener('pointermove', (e) => {
    const from = aim;
    follow(e);
    if (!scene.spins || !p.down) return;
    const [dx, dy] = [(aim.x - from.x) * 0.012, (from.y - aim.y) * 0.012];
    turn.x += dx;
    turn.y += dy;
    turn.vx = dx * 60;
    turn.vy = dy * 60;
  });
  canvas.addEventListener('pointerdown', (e) => {
    if (e.button) return;
    follow(e);
    p.down = true;
    p.sx = aim.x;
    canvas.setPointerCapture(e.pointerId);
    root.classList.add('is-dragging');
  });
  canvas.addEventListener('pointerup', (e) => {
    if (p) p.down = false;
    root.classList.remove('is-dragging');
    if (e.pointerType !== 'mouse') leave();
    wake();
  });
  canvas.addEventListener('pointercancel', leave);
  canvas.addEventListener('pointerleave', leave);
}

document.querySelectorAll('[data-hero]').forEach(mount);
