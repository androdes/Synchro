const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const src = require('node:fs').readFileSync(__dirname+'/studio_web/studio.js','utf8');
function atelier(options={}) {
  const champs = {};
  const $ = id => champs[id] ??= {
    id, value:'', hidden:false, children:[], closest(){return this;},
    querySelector(){return this;}, parentElement:{closest(){return null;}}
  };
  const ctx = {$,form:{elements:new Proxy({},{get:(_,id)=>$(id)})},dossierChoisi:'',recitsActifs:false,
    estSft:c=>!!c.sft,...options};
  vm.runInNewContext(src.slice(src.indexOf('const parcoursAtelier ='),src.indexOf('function afficherAtelier'))+
    '\nthis.etat=parcoursAtelier;',ctx);
  ctx.ids=(page,c={})=>Array.from(ctx.questionsAtelier(page,c,(fr,en)=>en),q=>q.id);
  return ctx;
}
test('Un dossier réservé écarte les sources concurrentes',()=>{
  const a=atelier({dossierChoisi:'corpus'});
  a.$('source').value='hf';
  a.etat[2].options.add('depot');
  assert.deepEqual(a.ids(2),['confirme']);
});
test('Les choix du pré-entraînement ne réapparaissent pas en SFT',()=>{
  const a=atelier();
  a.$('source').value='hf';
  a.etat[2].options.add('etages');
  assert.deepEqual(a.ids(2,{atelier_corpus:{}}),['source','lecture','fenetres','unite','langue','relecture','doublons','variantes','score','filtre','composition','etages','extraits','verification']);
  a.$('source').value='data';
  a.etat[2].options.add('dialogues');
  assert.deepEqual(a.ids(2,{sft:true}),['source','dialogues','verification']);
});
test('Une source vide bloque la suite sauf si la prochaine étape permet de la préparer',()=>{
  const a=atelier(),q={id:'source',options:[['dialogues','SFT']]};
  assert.ok(a.erreurAtelier(2,q,{},fr=>fr));
  a.etat[2].options.add('dialogues');
  assert.equal(a.erreurAtelier(2,q,{},fr=>fr),'');
  assert.ok(a.erreurAtelier(2,{id:'verification'},{},fr=>fr));
  assert.equal(a.erreurAtelier(2,q,{train_file:'train.txt'},fr=>fr),'');
});
test('Les options du budget ajoutent les écrans demandés avant le bilan',()=>{
  const a=atelier();
  assert.deepEqual(a.ids(3),['lot','pas','lr','validation','correction','cout']);
  a.etat[3].options.add('gpu');
  assert.deepEqual(a.ids(3),['lot','pas','lr','validation','correction','gpu','cout']);
});
test('Lecture locale, une décision par écran et un seuil seulement si le tri est actif',()=>{
  const a=atelier();
  a.$('source').value='data';
  assert.deepEqual(a.ids(2),['source','lecture','verification']);
  const questions=a.questionsAtelier(2,{atelier_corpus:{pedagogie:'domaine'}},fr=>fr);
  assert.deepEqual(Array.from(questions.slice(1,-1),q=>q.zones[0].id),[
    'corpus-on','corpus-pack','corpus-unit','corpus-lang','corpus-recycle',
    'corpus-dedup','corpus-proches','corpus-pedagogie','corpus-seuil','corpus-quality'
  ]);
  assert.equal(questions.find(q=>q.id==='fenetres').zones[1].id,'corpus-schema');
  assert.ok(!a.ids(2,{atelier_corpus:{pedagogie:'non'}}).includes('seuil'));
});

function decisions(lang){
  const ctx={document:{documentElement:{lang}},form:{elements:{mode:{value:'nouveau'}}},
    esc:String,$:()=>({hidden:true,value:'0'})};
  vm.runInNewContext(require('node:fs').readFileSync(__dirname+'/studio_web/decisions.js','utf8'),ctx);
  return ctx.comparerDecision;
}
test('Chaque question du parcours inclut un comparatif et une analogie dans les deux langues',()=>{
  const questions=src.slice(src.indexOf('function questionsModele('),src.indexOf('function erreurAtelier('));
  const ids=new Set([...questions.matchAll(/ajouter\('([a-z]+)'/g)].map(m=>m[1]));
  const options=questions.slice(questions.indexOf('const options=[',questions.indexOf('function questionsAtelier(')));
  for(const m of options.matchAll(/^    \['([a-z]+)',t\(/gm))ids.add(m[1]);
  for(const id of ['objectifs','final','economie','passages','experts','base'])ids.add(id);
  assert.ok(ids.size>40);
  for(const lang of ['fr','en']){
    const rendre=decisions(lang);
    for(const id of ids){
      const html=rendre(2,id,{contexte:1024,pas:500,batch:8,report:50,atelier_corpus:{seuil:40}});
      assert.match(html,/<table>/,id);
      assert.match(html,lang==='fr'?/Pour te le représenter/:/Picture it/,id);
      assert.doesNotMatch(html,/undefined|NaN/,id);
    }
  }
});
test('Lecture distingue le dossier local du flux et suit la case active',()=>{
  const rendre=decisions('fr');
  const local=rendre(2,'lecture',{data:'corpus',atelier_corpus:{}});
  assert.match(local,/Case cochée<small>✓/);
  assert.match(local,/256 Mio/);
  const flux=rendre(2,'lecture',{hf_dataset:'exemple',streaming:true});
  assert.match(flux,/Case décochée<small>✓/);
  assert.doesNotMatch(flux,/256 Mio/);
});
