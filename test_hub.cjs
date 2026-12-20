// Offline smoke test of the actual Studio listing generator and reader.
const assert = require('node:assert/strict');
const test = require('node:test');
test('Public notices omit secrets and reject malformed issues', async () => {
  const elements = {};
  const createElement = tag => ({
    tag, value: '', dataset: {}, children: [], textContent: '',
    append(...items) {this.children.push(...items);},
    replaceChildren() {this.children = [];},
    removeAttribute(key) {delete this[key];},
    setAttribute(key, value) {this[key] = value;}
  });
  const get = id => elements[id] ??= createElement('div');
  global.document = {getElementById:get, createElement};
  global.window = {};
  let calls = 0;
  global.fetch = async (url, opts) => {
    calls++;
    assert.equal(new URL(url).hostname, 'api.github.com');
    assert.equal(opts.credentials, 'omit');
    const issue = {state:'open', html_url:'https://github.com/demo/genesis/issues/1',
      body:new URL(get('hub-publish').href).searchParams.get('body')};
    return {ok:true, json:async()=>({items:[null, {...issue,body:123}, {...issue,pull_request:{}},
      {...issue, html_url:'https://example.com'}, {...issue,body:'invalid'}, issue]})};
  };
  require('./studio_web/hub.js');
  const secret = 'secret-test-token';
  get('collab-jeton').textContent = secret;
  window.synchroHub.prepare({identite:{projet_id:'genesis', nom:'Genesis'}, jeton:secret,
    taches:[{type:'evaluation', statut:'disponible',params:{checkpoint:'/private/model'}}]});
  get('hub-target').value = 'demo/genesis';
  const summary = get('hub-summary');
  summary.value = secret;
  summary.oninput();
  assert.equal(get('hub-publish').href, undefined);
  summary.value = 'Evaluate a small model';
  summary.oninput();
  assert.doesNotMatch(decodeURIComponent(get('hub-publish').href), /secret-test-token|private\/model/);
  assert.equal(calls, 0);
  await get('hub-search').onclick();
  assert.equal(calls, 1);
  assert.equal(get('hub-list').children.length, 1);
  assert.equal(get('hub-list').children[0].children.at(-1).href, 'https://github.com/demo/genesis/issues/1');
  get('hub-filter').value = 'etage_int4';
  get('hub-filter').onchange();
  assert.equal(get('hub-list').children[0].tag, 'p');
});
