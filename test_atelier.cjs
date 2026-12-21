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
  assert.deepEqual(a.ids(2,{atelier_corpus:{}}),['source','lecture','filtre','etages','extraits','verification']);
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
