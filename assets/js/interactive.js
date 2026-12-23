/*
  Interactive article toolkit
  - No build step
  - Works on GitHub Pages
  - Progressive enhancement: if JS fails, content still readable
*/

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') node.className = v;
    else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
    else if (v === true) node.setAttribute(k, '');
    else if (v !== false && v != null) node.setAttribute(k, String(v));
  }
  for (const ch of Array.isArray(children) ? children : [children]) {
    if (ch == null) continue;
    node.appendChild(typeof ch === 'string' ? document.createTextNode(ch) : ch);
  }
  return node;
}

/* -----------------
 * Tabs enhancement
 * ----------------- */
function enhanceTabs(root = document) {
  const tabs = root.querySelectorAll('.ia-tabs');
  for (const container of tabs) {
    const tablist = container.querySelector('.ia-tabs__tablist');
    const buttons = Array.from(container.querySelectorAll('.ia-tabs__tab'));
    const panels = Array.from(container.querySelectorAll('.ia-tabs__panel'));

    if (!tablist || buttons.length === 0 || panels.length === 0) continue;

    function select(idx) {
      buttons.forEach((b, i) => {
        b.setAttribute('aria-selected', i === idx ? 'true' : 'false');
        b.tabIndex = i === idx ? 0 : -1;
      });
      panels.forEach((p, i) => {
        if (i === idx) p.removeAttribute('hidden');
        else p.setAttribute('hidden', '');
      });
    }

    buttons.forEach((b, idx) => {
      b.addEventListener('click', () => select(idx));
      b.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowRight') {
          e.preventDefault();
          const next = (idx + 1) % buttons.length;
          buttons[next].focus();
          select(next);
        } else if (e.key === 'ArrowLeft') {
          e.preventDefault();
          const prev = (idx - 1 + buttons.length) % buttons.length;
          buttons[prev].focus();
          select(prev);
        }
      });
    });

    // initial
    const initial = Math.max(0, buttons.findIndex(b => b.getAttribute('aria-selected') === 'true'));
    select(initial);
  }
}

/* ----------------------
 * Code block copy button
 * ---------------------- */
function enhanceCodeCopy(root = document) {
  const pres = root.querySelectorAll('pre');
  for (const pre of pres) {
    // Skip poems, mermaid sources, and any pre that already has a copy
    if (pre.classList.contains('poem')) continue;
    if (pre.querySelector('code.language-mermaid')) continue;
    if (pre.parentElement.classList.contains('ia-code')) continue;
    // Opt out with `{: .no-copy}` after a code block, or `code_copy: false` in the page front matter
    if (pre.closest('.no-copy')) continue;

    // The button sits on a wrapper, not inside the pre, so it stays in place when the pre scrolls
    const wrap = el('div', { class: 'ia-code' });
    pre.replaceWith(wrap);
    wrap.appendChild(pre);

    const code = pre.querySelector('code') || pre;
    const btn = el('button', { class: 'ia-copy', type: 'button', title: 'Copy code' }, 'Copy');
    btn.addEventListener('click', async () => {
      const text = code.innerText;
      try {
        await navigator.clipboard.writeText(text);
        btn.textContent = 'Copied';
        setTimeout(() => (btn.textContent = 'Copy'), 900);
      } catch {
        btn.textContent = 'Failed';
        setTimeout(() => (btn.textContent = 'Copy'), 900);
      }
    });
    wrap.appendChild(btn);
  }
}

/* ----------------
 * Image lightbox
 * ---------------- */
function enhanceLightbox(root = document) {
  const imgs = root.querySelectorAll('img.ia-zoomable');
  if (imgs.length === 0) return;

  let dialog = document.querySelector('dialog.ia-lightbox');
  if (!dialog) {
    dialog = el('dialog', { class: 'ia-lightbox' }, [
      el('button', { class: 'ia-lightbox__close', type: 'button' }, 'Close'),
      el('img', { class: 'ia-lightbox__img', alt: '' }),
    ]);
    document.body.appendChild(dialog);

    dialog.querySelector('.ia-lightbox__close').addEventListener('click', () => dialog.close());
    dialog.addEventListener('click', (e) => {
      // click outside image closes
      const rect = dialog.querySelector('.ia-lightbox__img').getBoundingClientRect();
      const inside = e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom;
      if (!inside) dialog.close();
    });
  }
  const imgEl = dialog.querySelector('.ia-lightbox__img');
  for (const img of imgs) {
    img.addEventListener('click', () => {
      imgEl.src = img.src;
      imgEl.alt = img.alt || '';
      dialog.showModal();
    });
  }
}

/* -----------------
 * Mermaid diagrams
 * -----------------
   If any .language-mermaid code blocks exist, replace them with rendered SVG.
   Uses free CDN (no cost).
*/
let mermaidModulePromise = null;
let mermaidThemeObserver = null;
let mermaidRenderCount = 0;

function getMermaidTheme() {
  return document.documentElement.classList.contains('dark-mode') ? 'dark' : 'default';
}

async function loadMermaid() {
  if (!mermaidModulePromise) {
    mermaidModulePromise = import('https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs')
      .then((mod) => mod.default);
  }
  return mermaidModulePromise;
}

async function renderMermaidWidgets(root = document) {
  const widgets = root.querySelectorAll('.ia-widget--mermaid[data-mermaid-source]');
  if (widgets.length === 0) return;

  const mermaid = await loadMermaid();
  mermaid.initialize({ startOnLoad: false, theme: getMermaidTheme() });

  for (const widget of widgets) {
    const src = widget.dataset.mermaidSource || '';
    const id = `mermaid-${mermaidRenderCount++}`;
    try {
      const { svg } = await mermaid.render(id, src);
      widget.innerHTML = svg;
    } catch (e) {
      widget.textContent = `Mermaid render failed: ${String(e)}`;
    }
  }
}

function ensureMermaidThemeSync() {
  if (mermaidThemeObserver) return;

  mermaidThemeObserver = new MutationObserver((mutations) => {
    for (const mutation of mutations) {
      if (mutation.type === 'attributes' && mutation.attributeName === 'class') {
        renderMermaidWidgets().catch((e) => {
          console.error('Mermaid re-render failed', e);
        });
        break;
      }
    }
  });

  mermaidThemeObserver.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['class'],
  });
}

async function enhanceMermaid(root = document) {
  const blocks = root.querySelectorAll('pre > code.language-mermaid');
  for (const code of blocks) {
    const pre = code.closest('pre');
    if (!pre) continue;
    const src = code.textContent || '';
    const container = el('div', { class: 'ia-widget ia-widget--mermaid', 'data-mermaid-source': src });
    pre.replaceWith(container);
  }

  if (root.querySelector('.ia-widget--mermaid[data-mermaid-source]')) {
    ensureMermaidThemeSync();
    await renderMermaidWidgets(root);
  }
}

// Run enhancements
enhanceTabs();
enhanceCodeCopy();
enhanceLightbox();
enhanceMermaid().catch((e) => {
  console.error('Mermaid enhancement failed', e);
});

/* -----------------------------
 * TODO checklist enhancement
 * -----------------------------
   Kramdown task lists are rendered as:
     <li class="task-list-item"><input type="checkbox" ...>text</li>
   We wrap the text in a span so completed items can be struck through
   without affecting the checkbox itself.
*/
function enhanceTodoLists(root = document) {
  const items = root.querySelectorAll('.ia-todo__body li.task-list-item');
  for (const li of items) {
    const checkbox = li.querySelector('input[type="checkbox"]');
    if (!checkbox) continue;

    let text = li.querySelector('.ia-task-text');
    if (!text) {
      text = el('span', { class: 'ia-task-text' });
      const nodes = Array.from(li.childNodes);
      for (const node of nodes) {
        if (node === checkbox) continue;
        text.appendChild(node);
      }
      li.appendChild(text);
    }

    const done = checkbox.checked || checkbox.hasAttribute('checked');
    li.classList.toggle('is-done', done);
  }
}

enhanceTodoLists();

/* -----------------------------
 * Stepper enhancement
 * -----------------------------
   Markup:
     <div class="ia-stepper" data-stepper>
       <div class="ia-stepper__controls">...</div>
       <div class="ia-stepper__panel" data-step>...</div>
       ...
     </div>
*/
function enhanceSteppers(root = document) {
  const steppers = root.querySelectorAll('[data-stepper]');
  for (const stepper of steppers) {
    const panels = Array.from(stepper.querySelectorAll('[data-step]'));
    if (panels.length === 0) continue;

    let idx = 0;
    const controls = stepper.querySelector('.ia-stepper__controls') || stepper.insertBefore(el('div', { class: 'ia-stepper__controls' }), stepper.firstChild);
    const prevBtn = el('button', { type: 'button' }, 'Prev');
    const nextBtn = el('button', { type: 'button' }, 'Next');
    const prog = el('span', { class: 'ia-stepper__progress' }, '');
    if (controls.childElementCount == 0) {
      controls.append(prevBtn, nextBtn, prog);
    } else {
      controls.appendChild(prog);
    }

    function render() {
      panels.forEach((p, i) => {
        if (i === idx) p.removeAttribute('hidden');
        else p.setAttribute('hidden', '');
      });
      prevBtn.disabled = idx === 0;
      nextBtn.disabled = idx === panels.length - 1;
      prog.textContent = `Step ${idx + 1} / ${panels.length}`;
    }

    prevBtn.addEventListener('click', () => { idx = Math.max(0, idx - 1); render(); });
    nextBtn.addEventListener('click', () => { idx = Math.min(panels.length - 1, idx + 1); render(); });

    render();
  }
}

enhanceSteppers();

/* ---------------------------------
 * Auto TOC (table of contents)
 * ---------------------------------
   Populates any <div class="ia-toc" data-auto> with a nested list built from
   h2/h3 under #main_content. Requires kramdown heading IDs (on by default).

   Usage:
     <div class="ia-toc" data-auto></div>
*/
function enhanceTOC(root = document) {
  const tocs = root.querySelectorAll('.ia-toc[data-auto]');
  if (tocs.length === 0) return;

  const article = document.getElementById('main_content') || document.body;
  const headings = Array.from(article.querySelectorAll('h2[id], h3[id]'));
  if (headings.length === 0) return;

  for (const toc of tocs) {
    const list = el('ul');
    let currentSub = null;
    for (const h of headings) {
      if (h.closest('.ia-toc')) continue;
      const a = el('a', { href: '#' + h.id }, h.textContent.trim());
      const li = el('li', {}, [a]);
      if (h.tagName === 'H2') {
        list.appendChild(li);
        currentSub = null;
      } else {
        if (!currentSub) {
          currentSub = el('ul');
          (list.lastElementChild || list).appendChild(currentSub);
        }
        currentSub.appendChild(li);
      }
    }
    toc.innerHTML = '';
    toc.appendChild(list);
  }
}

enhanceTOC();

// Keep the full contents list available when JavaScript is disabled.
for (const toc of document.querySelectorAll('.writing > h2#contents + .ia-toc')) {
  const heading = toc.previousElementSibling;
  const details = document.createElement('details');
  details.className = 'writing-contents';
  details.id = heading.id;
  details.open = location.hash === '#contents';
  details.append(el('summary', {}, heading.textContent));
  heading.replaceWith(details);
  details.append(toc);
}

/* -----------------
 * Back to top button
 * ----------------- */
function enhanceBackToTop() {
  const btn = document.getElementById('back-to-top');
  if (!btn) return;

  const showAfter = 300;

  function syncVisibility() {
    const y = window.scrollY || document.documentElement.scrollTop || 0;
    btn.classList.toggle('is-visible', y > showAfter);
  }

  btn.addEventListener('click', () => {
    const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    window.scrollTo({
      top: 0,
      behavior: prefersReducedMotion ? 'auto' : 'smooth',
    });
  });

  window.addEventListener('scroll', syncVisibility, { passive: true });
  window.addEventListener('resize', syncVisibility);
  syncVisibility();
}

enhanceBackToTop();

/* ---------------------------------
 * Section rail
 * ---------------------------------
   A fixed column of dashes on the left, one for each h2 in the article.
   Hovering it shows the section names, and clicking one scrolls there.
   Only built when #main_content has data-section-rail (set by the layout).

   Other headings join the rail when they have an id and a data-rail
   attribute. Pages that draw their content with JavaScript dispatch a
   "section-rail:refresh" event on document after drawing it.
*/
function enhanceSectionRail() {
  const article = document.querySelector('#main_content[data-section-rail]');
  if (!article) return;

  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let nav = null;
  let headings = [];
  let links = [];
  let current = -1;

  function build() {
    headings = Array.from(article.querySelectorAll('h2[id], [data-rail][id]')).filter(
      (h) => h.id !== 'contents' && !h.closest('.ia-toc')
    );
    current = -1;
    if (headings.length < 3) {
      nav?.remove();
      nav = null;
      links = [];
      return;
    }

    links = headings.map((h) =>
      el('a', { class: 'section-rail__link', href: '#' + h.id }, [
        el('span', { class: 'section-rail__dash', 'aria-hidden': 'true' }),
        el('span', { class: 'section-rail__label' }, h.textContent.trim()),
      ])
    );
    const list = el('ul', {}, links.map((a) => el('li', {}, [a])));
    if (nav) {
      nav.replaceChildren(list);
    } else {
      nav = el('nav', { id: 'section-rail', class: 'section-rail', 'aria-label': 'Sections' }, [list]);
      nav.addEventListener('click', onClick);
      document.body.appendChild(nav);
    }
    syncActive();
  }

  // Looks the heading up at click time, so it still works after a page redraws its content.
  function onClick(e) {
    const a = e.target.closest('a.section-rail__link');
    if (!a) return;
    const id = a.getAttribute('href').slice(1);
    const target = document.getElementById(id);
    if (!target) return;
    e.preventDefault();
    target.scrollIntoView({ behavior: reduceMotion.matches ? 'auto' : 'smooth' });
    history.replaceState(null, '', '#' + id);
  }

  // The current section is the last heading above 30% of the viewport height.
  function syncActive() {
    if (!nav) return;
    const line = window.innerHeight * 0.3;
    let idx = -1;
    for (let i = 0; i < headings.length; i++) {
      if (headings[i].getBoundingClientRect().top <= line) idx = i;
      else break;
    }
    if (idx === current) return;
    if (current >= 0) links[current].removeAttribute('aria-current');
    if (idx >= 0) links[idx].setAttribute('aria-current', 'location');
    current = idx;
  }

  let queued = false;
  function onScroll() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      syncActive();
    });
  }

  window.addEventListener('scroll', onScroll, { passive: true });
  window.addEventListener('resize', onScroll);
  document.addEventListener('section-rail:refresh', build);
  build();
}

enhanceSectionRail();

/* -----------------------------
 * Keyboard shortcuts (Option+T, Cmd+K)
 * ----------------------------- */
import('./shortcuts.js').catch((e) => {
  console.error('Keyboard shortcuts failed', e);
});

/* -----------------------------
 * Tokenizer diagrams
 * -----------------------------
   The code is in its own file. It loads only on pages that use a diagram.
*/
if (document.querySelector('[data-bpe-train], [data-tokenize]')) {
  import('./tokenizer-viz.js').catch((e) => {
    console.error('Tokenizer diagrams failed', e);
  });
}

if (document.querySelector('[data-rope-rotate], [data-rope-relative], [data-rope-clocks], [data-rope-score], [data-rope-curve], [data-rope-between]')) {
  import('./rope-viz.js').catch((e) => {
    console.error('RoPE diagrams failed', e);
  });
}

if (document.querySelector('[data-tf-embed], [data-tf-rmsnorm], [data-tf-attention], [data-tf-swiglu], [data-tf-output], [data-tf-shapes]')) {
  import('./transformer-viz.js').catch((e) => {
    console.error('Transformer diagrams failed', e);
  });
}

if (document.querySelector('[data-tr-network], [data-tr-activation], [data-tr-gradient], [data-tr-optim], [data-tr-schedule], [data-tr-batch]')) {
  import('./training-viz.js').catch((e) => {
    console.error('Training diagrams failed', e);
  });
}

if (document.querySelector('[data-tf-explorer]')) {
  import('./transformer-explorer.js').catch((e) => {
    console.error('Transformer explorer failed', e);
  });
}

if (document.querySelector('[data-hero]')) {
  import('./hero.js').catch((e) => {
    console.error('Hero picture failed', e);
  });
}

if (document.querySelector('[data-gpu-machine], [data-gpu-intensity], [data-gpu-threads], [data-gpu-launch]')) {
  import('./gpu-viz.js').catch((e) => {
    console.error('GPU diagrams failed', e);
  });
}
