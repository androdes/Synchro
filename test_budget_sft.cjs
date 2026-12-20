const test=require('node:test');
const assert=require('node:assert/strict');
const vm=require('node:vm');
const source=require('node:fs').readFileSync(__dirname+'/studio_web/studio.js','utf8');
test('Local SFT and resumed SFT follow measured windows, with manual override',()=>{
  const controls={}, $=id=>controls[id]??={value:'',dataset:{}};
  $('pas-sft-passage').value='1';
  const fields={pas:{max:'10000000'},report:{}};
  const ctx={$,form:{elements:fields},dossierChoisi:'',catalog:[{id:'m',type:'Fine-tuné'}],
    mesurePasSft:{},clearTimeout,n:String,texteSiChange(){}};
  vm.runInNewContext(source.slice(source.indexOf('function estSft('),source.indexOf('function afficherAidePasSft(')),ctx);
  const c={mode:'finetune',base:'m',data:'dialogs',batch:4,pas:2000,report:50};
  const measure=()=>{ctx.mesurePasSft={cle:JSON.stringify(ctx.demandePasSft(c)),bilan:{fenetres:24,exemples:324}};ctx.ajusterBudgetSft(c,false);};
  measure();
  assert.equal(c.pas,6);assert.equal(c.report,2);
  c.batch=8;measure();assert.equal(c.pas,3);
  $('sft-auto').checked=false;c.pas=12;measure();assert.equal(c.pas,12);
  c.mode='resume';measure();assert.equal(c.pas,3);
  c.mode='nouveau';ctx.ajusterBudgetSft(c,false);assert.equal(c.pas,2000);
  ctx.dossierChoisi='books';assert.equal(ctx.demandePasSft(c),null);
});

test('Data step selects a ready corpus without replacing the base or batch',()=>{
  const controls={}, $=id=>controls[id]??={dataset:{},children:[],replaceChildren(){this.children=[]},append(...nodes){this.children.push(...nodes)}};
  const c={base:'base',batch:2,data:'old'};
  const ctx={$,document:{createElement:()=>({append(...nodes){this.children=nodes}})},
    presets:{local:{profil_local:true,data:'dialogs',base:'base',fiche:['SFT','Multi-turn']}},
    dossierChoisi:'',nomCourt:()=> 'Base',texteSiChange:(e,t)=>e.textContent=t,
    regler:values=>Object.assign(c,values),sourceSftVide:()=>({data:''})};
  vm.runInNewContext(source.slice(source.indexOf('function afficherCorpusPrets('),source.indexOf('function afficherAidePasSft(')),ctx);
  ctx.afficherCorpusPrets(c,{},true);
  const button=()=>$('sft-choix-prets').children[0].children[1];
  button().onclick();
  assert.deepEqual(c,{base:'base',batch:2,data:'dialogs'});
  ctx.afficherCorpusPrets(c,{},true);
  assert.equal(button().disabled,true);
  assert.equal($('sft-actif').textContent,'Base · Multi-turn');
  assert.equal($('sft-auto').checked,true);
});

test('Conversation telemetry shows partial coverage, escapes output and switches language',()=>{
  const zone={dataset:{},querySelector:()=>null};
  const ctx={$:()=>zone,document:{documentElement:{lang:'fr'}},n:String,
    esc:x=>String(x).replaceAll('<','&lt;'),htmlSiChange:(e,s)=>e.html=s};
  vm.runInNewContext(source.slice(source.indexOf('function afficherPertinence('),source.indexOf('function afficherCourbes(')),ctx);
  const rows=[{step:10,validation_bpb:.85,pertinence:{version:'dialogue-fr-1',total:12,evaluees:11,reussites:2,
    domaines:{intention:[0,3],rappel:[1,4],relance:[1,4]},exemples:[{question:'Bonjour',texte:'<test>'}]}}];
  ctx.afficherPertinence(rows);
  assert.match(zone.html,/Mesure partielle/);
  assert.match(zone.html,/&lt;test>/);
  ctx.document.documentElement.lang='en';
  ctx.afficherPertinence(rows);
  assert.match(zone.html,/Conversational relevance/);
  ctx.afficherPertinence([]);
  assert.equal(zone.hidden,true);
});
