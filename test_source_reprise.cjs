const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const source = require('node:fs').readFileSync(__dirname+'/studio_web/studio.js','utf8');

test('An imported local corpus survives checkpoint selection until explicitly unlocked',()=>{
  const interval = (start,end)=>source.slice(source.indexOf(start),source.indexOf(end,source.indexOf(start)));
  const controls = {};
  const field = id=>controls[id]??={addEventListener(){},value:'',options:[],dataset:{}};
  const noop=()=>{};
  const ctx = { catalog:[],config:()=>({mode:field('mode').value}), $:field, form:{elements:new Proxy({},{get:(_,key)=>field(key)})},
    sessionStorage:{setItem:noop, removeItem:noop}, document:{querySelectorAll:()=>[]},
    atelierCorpus:{restaurer:v=>ctx.atelier=v}, jury:{restaurer:noop}, efficacite:{restaurer:noop},
    dimensionsMoE:[], reglerAttention:noop, reglerKernels:noop, quitterPages:noop,
    appliquerBase:noop, estimer:noop, texteSiChange:noop,n:String,allerEtape:noop };
  vm.runInNewContext(interval('function sourceSftVide()', 'function demandePasSft(')+interval('let dossierChoisi=', 'let cleApercu=')+
    interval('function regler(values)', 'function filtrerBases(')+
    interval('function reprendreRecette(', 'function selectionnerPalier('),ctx);
  const model={config:{},id:'checkpoint',pas:42,recette:{hf_dataset:'demo/books',data:'',
    batch:16,objectif:60,streaming:true,recits:2,atelier_corpus:{etages:{1:'demo/books'}}}};
  ctx.utiliserDossier('/data/export');
  assert.equal(field('donnees-libres').hidden,true);
  assert.equal(field('corpus-confirme').hidden,false);
  assert.equal(field('corpus-nom-actif').textContent,'export');
  ctx.source('hf');
  assert.equal(field('source').value,'data');
  ctx.reprendreRecette(model);
  assert.equal(field('base').value,model.id);
  assert.equal(field('source').value,'data');
  assert.equal(field('data').value,'/data/export');
  assert.equal(field('hf_dataset').value,'');
  assert.equal(ctx.recitsActifs,false);
  assert.equal(Object.keys(ctx.atelier.etages).length,0);
  assert.throws(()=>ctx.verifierDossier({data:'',hf_dataset:'demo/books'}));
  ctx.verifierDossier({data:'/data/export'});
  assert.throws(()=>ctx.verifierDossier({data:'/data/export',atelier_corpus:{etages:{1:'other'}}}));
  assert.equal(field('donnees-libres').hidden,true);
  field('corpus-liberer').onclick();
  assert.equal(field('donnees-libres').hidden,false);
  assert.equal(field('corpus-confirme').hidden,true);
  ctx.reprendreRecette(model);
  assert.equal(field('source').value,'hf');
  assert.equal(field('hf_dataset').value,'demo/books');
});
