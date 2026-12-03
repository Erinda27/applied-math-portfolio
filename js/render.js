/**
 * Rendering helpers. All user content is inserted with textContent;
 * LaTeX is rendered afterwards by KaTeX auto-render only.
 */

/** Create an element with optional class, text and attributes. */
export function el(tag, { cls, text, attrs } = {}, children = []) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v != null && v !== '') node.setAttribute(k, v);
    }
  }
  children.filter(Boolean).forEach((c) => node.appendChild(c));
  return node;
}

/** True when a value is a non-empty, non-placeholder string. */
export const has = (v) => typeof v === 'string' && v.trim() !== '';

/** Only allow http(s), mailto and relative links. */
function safeHref(url) {
  if (!has(url)) return null;
  return /^(https?:|mailto:|[./#a-z0-9])/i.test(url) && !/^javascript:/i.test(url) ? url : null;
}

/** A link; returns null when the URL is missing so nothing broken renders. */
export function link(label, url, { external = true, cls } = {}) {
  const href = safeHref(url);
  if (!href) return null;
  const isExternal = external && /^https?:/i.test(href);
  return el('a', {
    cls,
    text: label,
    attrs: {
      href,
      target: isExternal ? '_blank' : null,
      rel: isExternal ? 'noopener noreferrer' : null,
    },
  });
}

/** Hide a section when it has nothing to show. */
export function hideIfEmpty(sectionId, isEmpty) {
  const section = document.getElementById(sectionId);
  if (section) section.hidden = isEmpty;
  const navLink = document.querySelector(`.nav-links a[href="#${sectionId}"]`);
  if (navLink) navLink.parentElement.hidden = isEmpty;
}

/** Fill a list of hero/contact links. */
export function renderLinks(listId, person) {
  const list = document.getElementById(listId);
  const items = [
    link('GitHub', person.links?.github, { cls: 'btn' }),
    link('LinkedIn', person.links?.linkedin, { cls: 'btn' }),
    has(person.email) ? link('Email', `mailto:${person.email}`, { cls: 'btn' }) : null,
    link('CV (PDF)', person.links?.cv, { cls: 'btn btn-primary', external: false }),
  ].filter(Boolean);
  items.forEach((a) => list.appendChild(el('li', {}, [a])));
}

export function renderAbout(about = {}) {
  const bio = document.getElementById('about-bio');
  (about.bio || []).forEach((p) => bio.appendChild(el('p', { text: p })));
  const interests = document.getElementById('about-interests');
  (about.interests || []).forEach((i) => interests.appendChild(el('li', { cls: 'tag', text: i })));
  hideIfEmpty('about', !(about.bio?.length || about.interests?.length));
}

export function renderEducation(entries = []) {
  const list = document.getElementById('education-list');
  entries.forEach((e) => {
    const meta = [e.institution, e.years].filter(has).join(' · ');
    const children = [
      el('h3', { text: e.degree }),
      has(meta) ? el('p', { cls: 'muted', text: meta }) : null,
      has(e.grade) ? el('p', { cls: 'grade', text: `Final grade: ${e.grade}` }) : null,
    ];
    if (e.thesis && has(e.thesis.title)) {
      children.push(el('p', { cls: 'thesis-title' }, [
        el('strong', { text: 'Thesis: ' }),
        document.createTextNode(e.thesis.title),
      ]));
      if (has(e.thesis.abstract)) children.push(el('p', { cls: 'abstract', text: e.thesis.abstract }));
    }
    if (e.courses?.length) {
      const ul = el('ul', { cls: 'tag-list', attrs: { 'aria-label': 'Key courses' } });
      e.courses.forEach((c) => ul.appendChild(el('li', { cls: 'tag', text: c })));
      children.push(ul);
    }
    list.appendChild(el('li', { cls: 'timeline-item' }, children));
  });
  hideIfEmpty('education', entries.length === 0);
}

/**
 * Build a row of toggle buttons. `onChange(value)` is called with the
 * selected value ("All" or a category). Uses aria-pressed for state.
 */
export function renderFilters(containerId, categories, onChange) {
  const box = document.getElementById(containerId);
  const buttons = ['All', ...categories].map((cat) =>
    el('button', {
      cls: 'filter-btn',
      text: cat,
      attrs: { type: 'button', 'aria-pressed': cat === 'All' ? 'true' : 'false', 'data-value': cat },
    }),
  );
  buttons.forEach((b) => {
    b.addEventListener('click', () => {
      buttons.forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
      onChange(b.dataset.value);
    });
    box.appendChild(b);
  });
}

export function renderCoursework(groups = []) {
  const list = document.getElementById('coursework-list');
  const cards = groups.map((g) => {
    const ul = el('ul', { cls: 'tag-list' });
    (g.courses || []).forEach((c) => ul.appendChild(el('li', { cls: 'tag', text: c })));
    return el('article', { cls: 'card', attrs: { 'data-category': g.area } }, [el('h3', { text: g.area }), ul]);
  });
  cards.forEach((c) => list.appendChild(c));
  renderFilters('coursework-filters', groups.map((g) => g.area), (value) => {
    cards.forEach((c) => { c.hidden = value !== 'All' && c.dataset.category !== value; });
  });
  hideIfEmpty('coursework', groups.length === 0);
}

export function renderProjects(projects = []) {
  const list = document.getElementById('project-list');
  const cards = projects.map((p) => {
    const tags = el('ul', { cls: 'tag-list', attrs: { 'aria-label': 'Technologies' } });
    (p.tags || []).forEach((t) => tags.appendChild(el('li', { cls: 'tag', text: t })));
    const links = [link('Code', p.repo), link('Demo', p.demo)].filter(Boolean);
    return el('article', { cls: 'card project', attrs: { 'data-category': p.category } }, [
      has(p.image) ? el('img', { cls: 'card-img', attrs: { src: p.image, alt: `Results figure for ${p.title}`, loading: 'lazy', width: '1200', height: '480' } }) : null,
      has(p.category) ? el('p', { cls: 'eyebrow', text: p.category }) : null,
      el('h3', { text: p.title }),
      has(p.course) ? el('p', { cls: 'course-link', text: p.course }) : null,
      // Description may contain $...$ LaTeX; rendered later by KaTeX.
      el('p', { cls: 'math', text: p.description }),
      tags,
      links.length ? el('p', { cls: 'card-links' }, links) : null,
    ]);
  });
  cards.forEach((c) => list.appendChild(c));
  const categories = [...new Set(projects.map((p) => p.category).filter(has))];
  renderFilters('project-filters', categories, (value) => {
    cards.forEach((c) => { c.hidden = value !== 'All' && c.dataset.category !== value; });
  });
  hideIfEmpty('projects', projects.length === 0);
}

export function renderTheses(theses = []) {
  const list = document.getElementById('thesis-list');
  theses.forEach((t) => {
    const links = [link('PDF', t.pdf, { external: false }), link('Repository', t.repo)].filter(Boolean);
    list.appendChild(el('article', { cls: 'card' }, [
      has(t.level) ? el('p', { cls: 'eyebrow', text: t.level }) : null,
      el('h3', { text: t.title }),
      has(t.abstract) ? el('p', { cls: 'math', text: t.abstract }) : null,
      links.length ? el('p', { cls: 'card-links' }, links) : null,
    ]));
  });
  hideIfEmpty('theses', theses.length === 0);
}

const LEVELS = ['Familiar', 'Intermediate', 'Advanced', 'Expert'];

export function renderSkills(groups = [], spoken = []) {
  const box = document.getElementById('skill-list');
  const all = [...groups];
  if (spoken.length) all.push({ group: 'Spoken languages', items: spoken.map((s) => ({ name: s })) });
  all.forEach((g) => {
    const ul = el('ul', { cls: 'skill-items' });
    (g.items || []).forEach((s) => {
      const li = el('li', {}, [el('span', { text: s.name })]);
      if (has(s.level)) {
        const n = LEVELS.indexOf(s.level) + 1;
        li.appendChild(el('span', {
          cls: `level level-${n}`,
          text: s.level,
          attrs: { title: `${s.level} (${n} of ${LEVELS.length})` },
        }));
      }
      ul.appendChild(li);
    });
    box.appendChild(el('div', { cls: 'card' }, [el('h3', { text: g.group }), ul]));
  });
  hideIfEmpty('skills', all.length === 0);
}

/** JSON-LD Person schema generated from the data file. */
export function renderJsonLd(data) {
  const p = data.person;
  const schema = {
    '@context': 'https://schema.org',
    '@type': 'Person',
    name: p.name,
    jobTitle: p.title,
    description: p.summary,
    url: data.meta?.siteUrl,
    email: has(p.email) ? `mailto:${p.email}` : undefined,
    address: has(p.location) ? { '@type': 'PostalAddress', addressLocality: p.location } : undefined,
    alumniOf: (data.education || [])
      .filter((e) => has(e.institution))
      .map((e) => ({ '@type': 'CollegeOrUniversity', name: e.institution })),
    sameAs: [p.links?.github, p.links?.linkedin].filter(has),
  };
  const script = document.createElement('script');
  script.type = 'application/ld+json';
  script.textContent = JSON.stringify(schema);
  document.head.appendChild(script);
}

/** Key results shown under the hero text. Values are plain text (no LaTeX). */
export function renderHighlights(items = []) {
  const box = document.getElementById('hero-highlights');
  if (!box) return;
  items.filter((i) => has(i.value) && has(i.label)).forEach((i) => {
    box.appendChild(el('div', { cls: 'highlight' }, [
      el('dt', { text: i.value }),
      el('dd', { text: i.label }),
    ]));
  });
  box.hidden = box.children.length === 0;
}
