// Display translations only. Keep API keys, form values and generated text intact.
(() => {
  'use strict';
  const selector = document.getElementById('studio-language');
  const url = new URL(location.href);
  const preferred = url.searchParams.get('lang') || localStorage.getItem('synchro-language') || navigator.language;
  const original = new WeakMap();
  const dictionary = window.synEnglish;
  const skip = 'code,pre,script,style,textarea,[translate="no"],[contenteditable],#co-projet,#co-catalogue strong,#co-mes-lots small,#fab-exemples,#audit-exemples,#hf-extraits,#extraits-validation,.log,#collab-jeton,#collab-url';
  const attributes = ['title', 'placeholder', 'aria-label', 'alt'];
  const lookup = key => Object.hasOwn(dictionary, key) ? dictionary[key] : null;
  // Match a whole message first, then its individual fields. Repeated numbers
  // have separate slots so a translation can change their order.
  function message(key) {
    const exact = lookup(key);
    if (exact) return exact;
    const values = [];
    const pattern = key.replace(/\d+(?: \d{3})*(?:,\d+)?/g, value => {
      values.push(value.replace(',', '.').replaceAll(' ', ','));
      return '{' + (values.length - 1) + '}';
    });
    if (!values.length) return null;
    const template = lookup(pattern);
    return template?.replace(/\{(\d+)\}/g, (_, i) => values[i]) ?? null;
  }
  function translate(text) {
    const key = text.trim().replace(/\s+/g,' ');
    if (!key || /^(?:https?:|file:|\/|[A-Za-z]:[\\/])/.test(key)) return text;
    const exact = message(key);
    if(exact) return text.replace(text.trim(),()=>exact);
    // A status line may combine independent messages, e.g. a stage and its progress.
    const sentences = key.split(/(?<=[.!?]) (?=[A-ZÉÀÇ0-9])/);
    const formatted = sentences.map(sentence => message(sentence) ??
      sentence.split(/( · | → )/).map(translateField).join('')).join(' ');
    return formatted === key ? text : text.replace(text.trim(),()=>formatted);
  }
  function translateField(part) {
    // Format only untranslated fields. A translated template already uses English separators.
    return message(part) ?? part
      .replace(/^Dernière couche MoE /,'Last MoE layer ').replace(/^Sorties /,'Exits ')
      .replace(/^Réservé jusqu’au /,'Reserved until ').replace(/^Expérience /,'Experiment ')
      .replace(/^Étages? (E?\d+)/,'Stage $1').replace(/^pas (\d+)/,'step $1')
      .replace(/^fichiers(?=,|$)/,'files').replace(/^modifications commentées,/,'annotated edits,')
      .replace(/^(\d+) étages$/,'$1 stages')
      .replace(/ de paramètres/g,' parameters').replace(/ couches\b/g,' layers')
      .replace(/ experts par couche/g,' experts per layer')
      .replace(/^limite à cette profondeur : /,'limiting resource at this depth: ')
      .replace(/^disque /,'disk ').replace(/ estimés sur /g,' estimated of ')
      .replace(/ libres$/,' free').replace(/(\d) (Gio|Mio)/g,(_,n,u)=>n+(u==='Gio'?' GiB':' MiB'))
      .replace(/^Étage (\d+)/,'Stage $1').replace(/^Étape (\d+)/,'Step $1')
      .replace(/^(\d+) pas$/,'$1 steps')
      .replace(/: disque$/,' — disk')
      .replace(/(\d) têtes de requête/g,'$1 query heads')
      .replace(/(min|h|s) à (\d)/g,'$1 to $2')
      .replace(/(\d),(?=\d)/g,'$1.');
  }
  function apply(node,attr) {
    const value = attr ? node.getAttribute(attr) : node.data;
    if (!value?.trim() || (attr && node.closest('[translate="no"]'))) return;
    const saved = original.get(node) || {};
    const source = saved[attr]?.shown === value ? saved[attr].source : value;
    const shown = selector.value === 'en' ? translate(source) : source;
    if (shown === value) return;
    saved[attr] = {source,shown};
    original.set(node,saved);
    if (attr) node.setAttribute(attr,shown);
    else {
      const parent = node.parentElement;
      if (parent.tagName === 'OPTION' && !parent.hasAttribute('value')) parent.value = parent.value;
      node.data = shown;
    }
  }
  function visit(node) {
    if (node.nodeType === Node.TEXT_NODE) {
      if (node.parentElement && !node.parentElement.closest(skip)) apply(node,'');
      return;
    }
    if (node.nodeType !== Node.ELEMENT_NODE || node.matches('[translate="no"]')) return;
    for (const attr of attributes) if (node.hasAttribute(attr)) apply(node,attr);
    if (!node.matches(skip)) for (const child of node.childNodes) visit(child);
  }
  const observer = new MutationObserver(changes => {
    observer.disconnect();
    for (const change of changes) {
      if (change.type === 'attributes') apply(change.target,change.attributeName);
      else if (change.type === 'characterData') visit(change.target);
      else for (const node of change.addedNodes) visit(node);
    }
    watch();
  });
  function render() {
    observer.disconnect();
    document.documentElement.lang = selector.value;
    visit(document.body);
    const heading = document.querySelector('.view:not([hidden]) h1');
    if(heading) document.getElementById('page-title').textContent = heading.textContent;
    watch();
  }
  function watch() {
    if(selector.value === 'en') observer.observe(document.body,{
      subtree:true,childList:true,characterData:true,attributes:true,attributeFilter:attributes
    });
  }
  selector.value = /^en\b/i.test(preferred) ? 'en' : 'fr';
  selector.onchange = () => {
    localStorage.setItem('synchro-language',selector.value);
    const current = new URL(location.href);
    current.searchParams.set('lang',selector.value);
    history.replaceState(null,'',current);
    render();
  };
  if(selector.value === 'en') render();
})();
