'use strict';
// Each axis has three paired contrasts. Incomplete pairs never earn a point.
function bilanCompetences(rows){
  const first=rows[0];
  if(!first||first.protocole!=='fr-1')return null;
  const byId=new Map(rows.map(x=>[x.nom,x]));
  const scores=first.labels.map(()=>Array(5).fill(0)),pairs=[];
  for(let i=0;i<5;i++)for(let j=1;j<=3;j++){
    const variants=[1,2].map(k=>byId.get([i+1,j,k].join('.')));
    if(!variants.every(Boolean))continue;
    const ok=scores.map((axis,k)=>variants.every(x=>x.marges[k]>0));
    ok.forEach((v,k)=>scores[k][i]+=Number(v));
    pairs.push({axis:i,variants,ok});
  }
  const last=first.labels.filter(l=>/^E\d+$/.test(l)).length-1;
  const changes=scores.map((_,i)=>{
    const ref=i>last?last:i-1;
    return {gain:pairs.filter(p=>ref>=0&&p.ok[i]&&!p.ok[ref]).length,
            loss:pairs.filter(p=>ref>=0&&!p.ok[i]&&p.ok[ref]).length};
  });
  return {scores,pairs,last,changes};
}

function installerCompetences(){
  const bank=$('parcours-banc'),live=$('sonde-live'),audit=$('parcours-audit');
  const key='synchro.fr-1.scores',opt=key+'.auto';
  const t=(fr,en)=>document.documentElement.lang==='en'?en:fr;
  const axes=()=>[t('Rappel','Recall'),t('Attention sélective','Selective attention'),t('Changement d’état','State change'),t('Déduction','Inference'),t('Plusieurs étapes','Multi-step')];
  const label=l=>l==='Statistique'?t('Arbitre statistique','Statistical arbiter'):l==='Contextuel'?t('Arbitre contextuel','Contextual arbiter'):esc(l);
  const title=m=>esc(m.name)+' · '+t('pas ','step ')+n(m.step);
  const total=a=>a.reduce((x,y)=>x+y,0);
  let history=[],freq=0,selected=null,running=false,attempt='',lastRender='',manual=null,status='',comparison=[];
  try{history=JSON.parse(localStorage.getItem(key)||'[]');freq=Number(localStorage.getItem(opt))||0;}catch{}
  if(!Array.isArray(history))history=[];
  const details=(text,content)=>'<details class="pli"><summary>'+text+'</summary>'+content+'</details>';
  function stageTable(m){
    const diff=i=>i&&m.changes?(' <small>(+'+m.changes[i].gain+' / −'+m.changes[i].loss+')</small>'):'';
    return '<div class="skill-stages">'+m.labels.map((l,i)=>{
      const v=total(m.scores[i]);
      return '<div><span>'+label(l)+(i===m.last?' · '+t('sortie finale','final stage'):'')+diff(i)+'</span><meter min="0" max="'+Math.max(m.count,1)+'" value="'+v+'"></meter><b>'+v+'/'+m.count+'</b></div>';
    }).join('')+'</div>'+(m.labels.length>1?'<small>'+t('Les signes + et − comptent les paires corrigées et perdues par rapport à l’étage précédent. Chaque arbitre est comparé au dernier étage.','+ and − count pairs fixed and lost relative to the preceding stage. Each arbiter is compared with the final stage.')+'</small>':'');
  }
  function report(){
    if(!manual)return '';
    const {rows,record:m,pairs}=manual;
    return '<h3>'+title(m)+' · '+esc(rows[0].appareil)+'</h3>'+stageTable(m)+
      '<p>'+m.count+'/15 '+t('paires évaluables. Il faut réussir les deux versions. Une égalité ne rapporte aucun point.','scorable pairs. Both variants must be correct. Ties earn no point.')+'</p>'+
      (m.last===m.labels.length-1?'<p>'+ (rows[0].memoire?t('Arbitre avec réinjection incompatible avec ce test.','Feedback arbiter unavailable for this test.'):t('Aucun arbitre compatible pour cette sauvegarde.','No compatible arbiter for this checkpoint.'))+'</p>':'')+
      axes().map((a,i)=>details((i+1)+' · '+a+' · '+m.scores[m.last][i]+'/'+pairs.filter(p=>p.axis===i).length,
        pairs.filter(p=>p.axis===i).map(p=>'<article><p>'+p.ok.map((ok,k)=>label(m.labels[k])+(ok?' ✓':' ×')).join('　')+'</p>'+
          p.variants.map(x=>'<p lang="fr">'+esc(x.amorce)+' <b>'+esc(x.attendu)+'</b></p><small>'+t('Autre suite','Alternative')+' · '+esc(x.alternative)+'</small>'+expliquerMarges(x.marges,m.labels)).join('')+'</article>').join(''))).join('');
  }
  function renderBank(){
    bank.innerHTML='<h2>'+t('Le modèle garde-t-il le fil ?','Can the model follow the story?')+'</h2><p>'+
      t('15 paires en français, du rappel d’un objet à une déduction en plusieurs étapes. Un détail change et la bonne réponse s’inverse. Le test classe deux suites proposées. Il ne mesure pas la qualité d’une réponse libre.','15 pairs in French, from recalling an object to multi-step inference. One detail changes and the correct answer flips. This tests preference between two endings, not free generation.')+
      '</p><p>'+t('Compare chaque étage et les arbitres disponibles sur les mêmes phrases. Le score de chaque niveau utilise le dernier étage seul.','Compare each stage and available arbiters on identical prompts. Level scores use the last stage alone.')+'</p><div class="actions"><button type="button" class="primary" id="skill-run">'+t('Tester le modèle actif','Test active model')+'</button><a href="#audit">'+t('Comparer les sauvegardes','Compare checkpoints')+'</a></div><p role="status" id="skill-state"></p><div id="skill-result">'+report()+'</div>';
    $('skill-run').disabled=running;
    $('skill-run').onclick=()=>measure(unifie.find(m=>m.id===$('models').value),false);
  }
  function chart(a,b){
    const xy=(i,v)=>[170+Math.sin(i*2*Math.PI/5)*v,139-Math.cos(i*2*Math.PI/5)*v];
    const polygon=(values,color)=>'<polygon points="'+values.map((v,i)=>xy(i,32*v).join(',')).join(' ')+'" fill="'+color+'" fill-opacity=".12" stroke="'+color+'" stroke-width="2"/>';
    return '<svg viewBox="0 0 340 265" aria-hidden="true">'+[1,2,3].map(x=>polygon(Array(5).fill(x),'#435568')).join('')+
      polygon(a,'#70e1ce')+(b?polygon(b,'#febf7a'):'')+axes().map((axis,i)=>{const [x,y]=xy(i,115);return '<text x="'+x+'" y="'+(y+4)+'" text-anchor="middle" fill="currentColor" font-size="12">'+(i+1)+'</text>';}).join('')+'</svg>';
  }
  function compare(){
    const rows=history.filter(h=>h.count===15);
    if(!rows.length){audit.innerHTML='<h2>'+t('Radar des compétences','Skills radar')+'</h2><p>'+t('Termine le parcours français pour obtenir un premier point de comparaison. Seules les séries complètes sont comparables.','Finish the French assessment to get a baseline. Only complete runs can be compared.')+'</p><a href="#chat" data-probe>'+t('Ouvrir le banc d’essai','Open test bench')+'</a>';return;}
    const pick=(k,defaultIndex)=>rows.find(r=>r.key===comparison[k])||rows[defaultIndex];
    const a=pick(0,0),b=pick(1,1);
    const menu=(m,k)=>'<label>'+ (k?t('Référence','Reference'):t('Mesure','Result'))+'<select id="skill-pick-'+k+'">'+rows.map((h,i)=>'<option value="'+i+'" '+(h===m?'selected':'')+'>'+title(h)+'</option>').join('')+'</select></label>';
    const x=a.scores[a.last],y=b?.scores[b.last];
    audit.innerHTML='<h2>'+t('Radar des compétences','Skills radar')+' · FR-1</h2><p>'+t('Dernier étage seul, trois paires par axe. Plus le tracé s’éloigne du centre, plus le modèle a réussi de paires. Ces petits écarts restent indicatifs.','Last stage only, three pairs per axis. Farther from the centre means more correct pairs. Small differences are tentative.')+'</p><div class="fields">'+menu(a,0)+(b?menu(b,1):'')+'</div><div class="skill-radar">'+chart(x,y)+'<table><thead><tr><th>'+t('Compétence','Skill')+'</th><th style="color:#70e1ce">'+t('Mesure','Result')+'</th>'+(b?'<th style="color:#febf7a">'+t('Référence','Reference')+'</th>':'')+'</tr></thead><tbody>'+
      axes().map((axis,i)=>'<tr><td>'+(i+1)+' · '+axis+'</td><td>'+x[i]+'/3</td>'+(b?'<td>'+y[i]+'/3</td>':'')+'</tr>').join('')+'</tbody></table></div><small>'+t('Historique des 100 dernières mesures dans ce navigateur. Les anciens poids ne sont pas conservés ici.','Last 100 results in this browser. Model weights are not stored here.')+'</small>';
    [a,b].forEach((m,k)=>{if(m)$('skill-pick-'+k).onchange=e=>{comparison=[a.key,b?.key];comparison[k]=rows[+e.target.value].key;compare();};});
  }
  function summary(){
    const data=history.filter(h=>selected&&h.id===selected.id&&h.count===15&&h.step<=selected.pas).sort((a,b)=>a.step-b.step);
    const m=data.at(-1),prev=data.at(-2);
    const delta=m&&prev?total(m.scores[m.last])-total(prev.scores[prev.last]):0;
    const trend=data.length>1?'<div class="skill-trend">'+data.slice(-24).map(v=>{
      const score=total(v.scores[v.last]);return '<span title="'+title(v)+' · '+score+'/15" style="height:'+(3+score*6)+'%"></span>';
    }).join('')+'</div>':'';
    $('skill-summary').innerHTML=m?'<p><b>'+title(m)+'</b> · '+total(m.scores[m.last])+'/15 '+t('au dernier étage','at the final stage')+(prev?' · '+(delta<0?t('Recul','Decline'):delta>0?t('Progrès','Gain'):t('Stable','Unchanged'))+' '+(delta>0?'+':'')+delta+' '+t('depuis le pas ','since step ')+n(prev.step):'')+'</p>'+trend+stageTable(m):'<p>'+t('Aucune mesure complète pour cette source de courbes.','No complete result for this chart source.')+'</p>';
    $('skill-live-state').textContent=status;
  }
  function renderLive(){
    live.innerHTML='<div class="panel-title"><h2>'+t('Compréhension et raisonnement','Comprehension and reasoning')+' · FR-1</h2><label>'+t('Suivi automatique','Automatic tracking')+'<select id="skill-freq">'+[0,500,2000].map(v=>'<option value="'+v+'" '+(v===freq?'selected':'')+'>'+(v?v+' '+t('pas','steps'):t('Désactivé','Off'))+'</option>').join('')+'</select></label></div><div id="skill-summary"></div><small>'+t('Studio ouvert, le suivi teste la dernière sauvegarde du run actif dès que l’intervalle est atteint. Calcul auxiliaire ou CPU, avec un coût possible en mémoire et en débit. Les barres chronologiques montrent le dernier étage sur 15 paires.','While Studio is open, tracking tests the latest active run checkpoint when the interval is reached. Auxiliary device or CPU evaluation can use memory and reduce throughput. History bars show final-stage scores out of 15 pairs.')+'</small><p role="status" id="skill-live-state"></p><a href="#audit">'+t('Comparer les mesures','Compare results')+'</a>';
    $('skill-freq').onchange=e=>{freq=+e.target.value;attempt='';status='';localStorage.setItem(opt,String(freq));summary();};
    summary();
  }
  async function measure(m,auto){
    if(running)return;
    if(!m){$('skill-state').textContent=t('Choisis un modèle sauvegardé.','Choose a saved model.');return;}
    running=true;$('skill-run').disabled=true;
    const say=msg=>{if(auto){status=msg;$('skill-live-state').textContent=msg;}else $('skill-state').textContent=msg;};
    say(t('Évaluation en cours…','Evaluating…'));
    try{
      const job=await api('competences',{modele:m.id,serie:'progression',auxiliaire:appareilAux()});
      const rows=await suivreJob(job.id,j=>{if(j.progression)say(t('Évaluation','Evaluation')+' · '+j.progression);});
      const result=bilanCompetences(rows);
      if(!result?.pairs.length)throw Error(t('Aucune paire complète. Vérifie le contexte et le vocabulaire.','No complete pair. Check context and vocabulary.'));
      const {pas:step,revision,labels}=rows[0];
      const record={id:m.id,name:(m.int4?'[INT4] ':'')+(m.alias||m.nom),step,key:JSON.stringify([m.id,revision]),labels,last:result.last,changes:result.changes,scores:result.scores,count:result.pairs.length};
      if(!auto&&$('models').value===m.id){manual={rows,record,pairs:result.pairs};$('skill-result').innerHTML=report();}
      if(record.count===15){
        history=[record,...history.filter(h=>h.key!==record.key)].slice(0,100);
        localStorage.setItem(key,JSON.stringify(history));compare();summary();
      }
      say(record.count===15?'':t('Série incomplète, exclue des comparaisons.','Incomplete run excluded from comparisons.'));
    }catch(e){say(e.message);}finally{running=false;$('skill-run').disabled=false;}
  }
  function render(){renderBank();renderLive();compare();}
  render();
  new MutationObserver(render).observe(document.documentElement,{attributes:true,attributeFilter:['lang']});
  audit.addEventListener('click',e=>{if(e.target.closest('[data-probe]'))$('tests-banc').open=true;});
  $('models').addEventListener('change',()=>{manual=null;renderBank();});
  return {suivre(m,run){
    selected=m;
    const sig=JSON.stringify([m?.id,m?.pas]);
    if(sig!==lastRender){lastRender=sig;summary();}
    if(!freq||running||!run?.actif)return;
    const model=unifie.find(x=>x.id===run.dossier);
    if(!model||model.pas<freq)return;
    const latest=history.find(h=>h.id===model.id&&h.step<=model.pas);
    if(latest&&model.pas-latest.step<freq)return;
    const id=JSON.stringify([model.id,model.pas]);
    if(attempt===id)return;
    attempt=id;measure(model,true);
  }};
}

function expliquerMarges(marges,labels){
  const en=document.documentElement.lang==='en';
  const name=i=>en?({Statistique:'Statistical',Contextuel:'Contextual'}[labels[i]]||esc(labels[i])):esc(labels[i]);
  const desc=marges.map((v,i)=>'<span>'+name(i)+' '+(v>0?'✓':v<0?'×':'=')+'</span>').join('　');
  return '<p>'+desc+'</p><details><summary>'+(en?'Why this choice?':'Pourquoi ce choix ?')+'</summary><p>'+(en?'✓ Expected ending preferred. × Alternative preferred. = Tie. A margin is the difference in log probabilities of both complete endings. A margin of +0.69 means roughly twice as likely, not a confidence score.':'✓ Suite attendue préférée. × Autre suite préférée. = Égalité. La marge est la différence des logarithmes des probabilités des deux suites entières. +0,69 signifie environ deux fois plus probable. Ce chiffre ne mesure pas la confiance absolue.')+'</p>'+marges.map((v,i)=>name(i)+' '+(v>0?'+':'')+n(v)).join(' · ')+'</details>';
}
