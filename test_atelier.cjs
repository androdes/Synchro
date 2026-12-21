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

const recommander = vm.runInNewContext(require('node:fs').readFileSync(__dirname+'/studio_web/conseils.js','utf8')+';conseilAtelier',{esc:String});
function conseil(id,options={},en=false){
  const c=Object.freeze({stockage:'ram',etages:2,device:'cuda:0',batch:8,pas:500,etage_actif:-1,cout_h:0});
  const contexte={mode:'nouveau',objectifs:new Set(['texte']),memoire:{vram:5e9,paire:6e9,residentCpu:1e9,relaisRam:2e9},
    gpu:{nom:'GPU',libre:10e9},ram:20e9,...options};
  return recommander(2,id,c,contexte,en);
}
test('Conseils selon les objectifs, la mémoire et le checkpoint sans mutation',()=>{
  assert.match(conseil('score',{objectifs:new Set(['python'])}),/domaine/);
  assert.match(conseil('score'),/Récits/);
  assert.match(conseil('lot',{gpu:{libre:5e9}}),/batch de 4/);
  assert.match(conseil('lot',{gpu:null}),/inconnue/);
  assert.match(conseil('lot',{sft:true}),/premier passage/);
  assert.match(conseil('joint',{gpu:{libre:6e9}}),/gel strict/);
  assert.match(conseil('fenetres',{mode:'ajouter_etage',recette:{packing:false}}),/désactivé/);
  assert.match(conseil('bilan',{mode:'ajouter_etage',croissance:{patience:3,gains:[1],marge:0.5}}),/1\/3/);
});
test('Every workflow step has advice in both languages',()=>{
  const keys=src.slice(src.indexOf('function questionsModele('),src.indexOf('function erreurAtelier('));
  const ids=new Set([...keys.matchAll(/(?:ajouter\('|^    \[')([a-z]+)',t\(/gm)].map(m=>m[1]));
  for(const id of ['base','objectifs','final'])ids.add(id);
  assert.ok(ids.size>40);
  for(const id of ids){
    assert.match(conseil(id),/Mon conseil/,id);
    assert.match(conseil(id,{},true),/Recommendation/,id);
    assert.doesNotMatch(conseil(id),/undefined|NaN/,id);
  }
});
test('La Fabrique peut réserver un GPU sans modifier le choix de l’atelier',()=>{
  const cartes=[{index:0,total:12e9,libre:10e9},{index:1,total:4e9,libre:3e9}];
  const ctx={telemetrie:{ressources:{gpu:cartes},run:{actif:true,device:'cuda:0'}},$:id=>({value:id==='fab-device'?ctx.fab:'cpu'})};
  vm.runInNewContext(src.slice(src.indexOf('function descriptionMachine('),src.indexOf('function afficherMateriel('))+
    src.slice(src.indexOf('function choixAux('),src.indexOf('function cartesAux(')),ctx);
  ctx.fab='auto';
  assert.equal(ctx.cibleFabrique(),'cuda:1');
  ctx.fab='cpu';
  assert.equal(ctx.cibleFabrique(),'cpu');
  ctx.telemetrie.run.actif=false;
  ctx.fab='cuda:1';
  assert.equal(ctx.cibleFabrique(),'cuda:1');
  ctx.fab='auto';
  assert.equal(ctx.cibleFabrique(),'auto');
  ctx.telemetrie.run.actif=true;
  cartes.pop();
  assert.equal(ctx.cibleFabrique(),'cpu');
  assert.match(ctx.descriptionMachine('cuda:0',cartes,null,(fr,en)=>en),/One GPU/);
  cartes.pop();
  assert.match(ctx.descriptionMachine('cpu',cartes,null,fr=>fr),/Aucun GPU/);
});
test('La reprise directe dépend du pas durable, du matériel et du parcours',()=>{
  const motif=vm.runInNewContext(src.slice(src.indexOf('function raisonReprise'),src.indexOf('let repriseEnCours'))+';raisonReprise');
  const carte=[{index:1}],fr=(f,e)=>f,en=(f,e)=>e;
  const m={pas:15,recette:{objectif:25,device:'cuda:1'}};
  assert.equal(motif(m,carte,fr),'');
  assert.match(motif(m,[],fr),/absent/);
  assert.match(motif({...m,pas:25},carte,en),/Target reached/);
  assert.match(motif({...m,recette:null},carte,fr),/incomplets/);
  assert.match(motif({...m,progression:true},carte,en),/special run/);
});
const courbes=vm.runInNewContext(require('node:fs').readFileSync(__dirname+'/studio_web/courbes.js','utf8')+
  ';({releverPertes,moyenneMobile,bilanPente,tranchesTokens})');
test('Anciennes pertes INT4 et standard séparées sans inventer de BPB',()=>{
  const ancien=courbes.releverPertes({stockage:'ram',pertes_etages:[3],perte_temoin:[2.9]});
  assert.equal(ancien.train[0],3);
  assert.equal(ancien.validation[0],2.9);
  assert.equal(ancien.bpb.length,0);
  const standard=courbes.releverPertes({pertes_etages:[1],validation_tokens:10,validation_octets:30});
  assert.equal(standard.bpb[0],1);
  assert.equal(standard.validation[0],3*Math.LN2);
  assert.equal(standard.train.length,0);
});
test('Lissage causal, tendance et bornes des tranches de tokens',()=>{
  assert.equal(courbes.moyenneMobile([[1,4],[2,2],[3,1]],2)[2][1],1.5);
  assert.equal(courbes.bilanPente([1]),null);
  assert.equal(courbes.bilanPente([...Array(10).fill(2),...Array(10).fill(1)]).gain,50);
  assert.equal(courbes.tranchesTokens([[1e8,2],[1e8+1,1]]).length,2);
});
