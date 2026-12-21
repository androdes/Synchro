const test=require('node:test');
const assert=require('node:assert/strict');
const vm=require('node:vm');
const src=require('node:fs').readFileSync(__dirname+'/studio_web/studio.js','utf8');
const extrait=(a,b)=>src.slice(src.indexOf(a),src.indexOf(b,src.indexOf(a)));
for(const nombre of [1,3])test('Ajout INT4 de E'+nombre+' puis retour à la reprise',()=>{
  const base={etages:nombre,layers:5*nombre,width:1024,contexte:1024,tranche:8,partage:true,
    experts:64,top_k:2,vocab:14622,largeurs_experts:[1472],largeurs_partages:[1024]};
  const label={};
  const choix={value:'-1',closest:()=>label,replaceChildren(...options){this.options=options;this.value=options[0].value;}};
  const champs={'etage-actif':choix};
  for(const [k,value] of Object.entries({mode:'ajouter_etage',base:'id',stockage:'ram',etages:nombre,
    'reprise-pages':'base','joint-int4':0,'long-actif':0,'aj-couches':5,'aj-experts':64,
    'aj-top_k':2,'aj-specialiste':1472,'aj-partage':1024}))champs[k]={value:String(value)};
  const ctx=vm.createContext({$:k=>champs[k],form:{elements:champs},catalog:[],
    Option:function(t,v){this.value=String(v)},espacesPages:{local:{reprises:{base:{config:base}}}},
    presets:{moe_3060_7b:{...base,layers:5,vocab:32768}},dimensionsMoE:['largeurs_experts','largeurs_partages'],
    tailleMoE:(c,k,i)=>c[k][i]??c[k][0]});
  vm.runInContext(extrait('function profilsEtages','function creerPyramide')+
    extrait('function actualiserEtagesActifs','function parametresTexte')+
    extrait('function configurerConstruction',"$('creer-e0').onclick")+
    extrait('function compatible3060','function preparerPhase3060'),ctx);
  const plan=()=>{
    ctx.actualiserEtagesActifs();
    ctx.o={mode:champs.mode.value,stockage:'ram',volume_pages:'local',reprise_pages:'base',etage_actif:Number(choix.value)};
    vm.runInContext(extrait('// Le moteur paginé reprend','  o.kernels='),ctx);
    ctx.configurerConstruction(ctx.o);
    return ctx.o;
  };
  const c=plan();
  assert.equal(champs.mode.value,'ajouter_etage');
  assert.equal(c.mode,'nouveau');
  assert.equal(label.hidden,true);
  assert.equal(c.construction_int4.actif,nombre);
  assert.equal(c.construction_int4.joint,0);
  assert.equal(c.etages,nombre+1);
  assert.equal(c.layers,5*(nombre+1));
  assert.equal(ctx.compatible3060(c),true);
  assert.equal(ctx.compatible3060({...c,width:2048}),false);
  champs.mode.value='resume';
  assert.equal(plan().construction_int4,undefined);
  assert.equal(label.hidden,false);
  assert.equal(choix.value,'-1');
});

test('Le parcours adapte les étapes au stockage et au gel des étages',()=>{
  const questions=vm.runInNewContext(extrait('function questionsModele','function presenterQuestion')+';questionsModele');
  const ids=c=>Array.from(questions(c,'ajouter_etage',fr=>fr),q=>q.id);
  const c={etages:2,stockage:'ram',construction_int4:{actif:1}};
  assert.deepEqual(ids(c),['strategie','base','machine','architecture','memoire','transferts','sauvegarde','joint','film','bilan']);
  assert.ok(!ids({...c,construction_int4:null}).includes('joint'));
  assert.deepEqual(ids({...c,stockage:'standard'}),['strategie','base','machine','architecture','memoire','film','bilan']);
});
