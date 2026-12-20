const test=require('node:test'),assert=require('node:assert/strict'),vm=require('node:vm');
const src=require('node:fs').readFileSync(__dirname+'/studio_web/competences.js','utf8');
const env={};vm.runInNewContext(src,env);
test('Only complete reversed pairs count, and the arbiter is a separate column',()=>{
  const rows=Array.from({length:30},(_,i)=>({protocole:'fr-1',nom:[1+Math.floor(i/6),1+Math.floor(i%6/2),1+i%2].join('.'),
    labels:['E0','E1','Statistique'],marges:[i%2?1:-1,i?2:0,1]}));
  const result=env.bilanCompetences(rows);
  assert.equal(result.last,1);
  assert.equal(result.pairs.length,15);
  assert.equal(result.changes[1].gain,14);
  assert.equal(result.changes[2].gain,1);
  assert.equal(result.changes[2].loss,0);
  assert.deepEqual(Array.from(result.scores,s=>s.reduce((a,b)=>a+b)),[0,14,15]);
  assert.equal(env.bilanCompetences(rows.slice(1)).pairs.length,14);
  assert.equal(env.bilanCompetences([]),null);
});

test('Automatic tracking follows saved steps and retains complete scores only',async()=>{
  const els={},stored={},calls=[];
  const el=id=>els[id]??={addEventListener(){},value:'',innerHTML:''};
  const rows=Array.from({length:30},(_,i)=>({protocole:'fr-1',nom:[1+Math.floor(i/6),1+Math.floor(i%6/2),1+i%2].join('.'),
    labels:['E0','E1'],marges:[1,1],pas:500,revision:'500'}));
  const model={id:'fixture',nom:'Demo',pas:499};
  const ctx={$:el,document:{documentElement:{lang:'fr'}},MutationObserver:class{observe(){}},
    esc:String,n:String,unifie:[model],appareilAux:()=> 'cpu',
    localStorage:{getItem:k=>stored[k],setItem:(k,v)=>stored[k]=v},
    api:async(_,q)=>{calls.push(q);return {id:1};},suivreJob:async()=>rows};
  vm.runInNewContext(src,ctx);
  const view=ctx.installerCompetences(),run={actif:true,dossier:model.id};
  view.suivre(model,run);assert.equal(calls.length,0);
  el('skill-freq').onchange({target:{value:'500'}});
  view.suivre(model,run);assert.equal(calls.length,0);
  model.pas=500;view.suivre(model,run);view.suivre(model,run);
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(calls.length,1);
  assert.match(el('skill-summary').innerHTML,/15\/15/);
  assert.match(el('parcours-audit').innerHTML,/polygon/);
  model.pas=999;view.suivre(model,run);assert.equal(calls.length,1);
  rows.pop();model.pas=1000;view.suivre(model,run);
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(calls.length,2);
  assert.equal(JSON.parse(stored['synchro.fr-1.scores']).length,1);
});
