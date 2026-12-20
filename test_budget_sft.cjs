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
