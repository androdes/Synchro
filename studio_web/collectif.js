'use strict';
function creerJury(){
  const actif=m=>['vote','arbitre','adaptatif','contextuel'].includes(m);
  const options=()=>{
    const continu=$('jury-methode').value==='continu';
    return {continu,positions:+$('jury-positions').value,contextuel:continu||$('jury-contexte').checked,dimension:+$('jury-dimension').value,k:+$('jury-k').value,memoire:!continu&&$('jury-memoire').checked};
  };
  function reserve(c){
    const o=c.collectif;
    if(!o?.continu)return 0;
    const d=c.width,r=o.dimension,k=o.k,e=c.etages,b=o.positions;
    const micro=Math.min(b,Math.max(1,Math.floor(2**21/(e*k*d))));
    return 20*(3*d*r+109)+c.refresh*b*e*2*d+micro*(16*c.vocab+e*k*(12*d+24*r+8*e))+b*e*(8*k+4);
  }
  const pourcent=v=>n(100*v)+' %';
  const mio=v=>n(v/2**20)+' Mio';
  const barre=p=>'<div style="background:#243643;overflow:hidden;height:8px;border-radius:6px;margin:6px 0"><div style="background:linear-gradient(90deg,#7baeff,#68edd5);height:100%;width:'+Math.min(100,Math.max(0,p*100))+'%"></div></div>';
  function restaurer(c){
    $('jury-auto').checked=!!c;
    $('jury-methode').value=c?.continu?'continu':'periodique';
    $('jury-positions').value=c?.positions||128;
    $('jury-contexte').checked=!!c?.contextuel;
    $('jury-dimension').value=c?.dimension||32;
    $('jury-k').value=c?.k||32;
    $('jury-memoire').checked=!!c?.memoire;
  }
  function illustrer(nb){
    const demo=$('jury-demo');
    if(demo.childElementCount!==nb){
      demo.innerHTML=Array.from({length:nb},(_,i)=>'<label style="display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:center"><span></span><input aria-label="Influence E'+i+'" type="range" min="0" max="10" value="'+(i===nb-1?6:3)+'"></label>').join('');
    }
    const poids=[...demo.querySelectorAll('input')].map(e=>+e.value);
    const total=poids.reduce((s,x)=>s+x,0);
    let paris=0;
    poids.forEach((v,i)=>{
      const p=.92-.62*i/Math.max(1,nb-1);
      const w=v/(total||1);
      paris+=w*p;
      demo.children[i].firstChild.textContent='E'+i+' · Paris '+pourcent(p)+' · poids '+pourcent(w);
    });
    $('jury-verdict').innerHTML=total?barre(paris)+'<b>Paris '+pourcent(paris)+' · Lyon '+pourcent(1-paris)+'</b><p>Le jury '+(Math.abs(paris-.5)<1e-8?'hésite.':paris>.5?'choisit Paris.':'choisit Lyon.')+'</p>':'Donne du poids à au moins un étage.';
  }
  function simuler(c,m,params){
    const o=options(),nb=c.etages,positions=Math.min(8192,64*c.contexte);
    const ok=nb>1&&!c.vision&&!c.workers.trim();
    $('jury-auto').disabled=!ok;
    $('jury-condition').textContent=ok?'Facultatif · le choix de sortie reste libre dans le banc d’essai.':'Il faut au moins deux étages texte sur la même machine.';
    $('jury-demo').hidden=$('jury-verdict').hidden=!ok;
    if(ok)illustrer(nb);
    const compact=positions*nb*(8*o.k+4),plein=positions*nb*c.vocab*4;
    const temporaires=8*positions*nb*(c.width+1)+16*Math.max(nb*c.vocab,Math.min(128*nb*c.vocab,2**22))+128*(c.vocab*12+c.width*24)+compact*3+positions*nb*nb*16;
    const poids=c.stockage==='standard'?4*params:m.poidsCheckpoint+4*c.width*c.vocab;
    const param=3*c.width*o.dimension;
    const lot=Math.max(1,Math.min(32,Math.floor(2**21/(nb*o.k*c.width))));
    const supplement=o.contextuel?4*positions*nb*c.width+param*64+lot*nb*o.k*(12*c.width+24*o.dimension+8*nb):0;
    const ram=poids+temporaires+supplement;
    const continu=!!c.collectif?.continu;
    $('jury-methode').disabled=!c.collectif;
    $('jury-en-ligne').hidden=!continu;
    $('jury-contexte').disabled=!ok||!c.collectif||continu;
    $('jury-memoire').disabled=continu;
    if(continu){
      $('jury-contexte').checked=true;$('jury-memoire').checked=false;
      const limite=Math.min(o.positions,c.batch*c.contexte);
      texteSiChange($('jury-exposition'),n(limite)+' positions × '+n(c.pas)+' pas → jusqu’à '+n(limite*c.pas)+' positions par arbitre, hors masques. Surcoût estimé sur '+c.device+' · '+mio(reserve(c))+'.');
    }
    $('jury-explication').hidden=!o.contextuel||!c.collectif;
    texteSiChange($('jury-schema'),n(nb*o.k)+' propositions → '+n(nb)+' analyses de largeur '+n(c.width)+' → attention de dimension '+o.dimension+' → vote. Trois projections · '+n(param)+' paramètres supplémentaires · ≈ '+mio(supplement)+' de RAM de travail supplémentaire.');
    const chemin=o.memoire?'Analyse + résumé des avis → étage suivant → arbitre':'Analyse → étage suivant · avis séparés → arbitre';
    const texte=chemin+' · '+n(nb)+' étages × '+o.k+' candidats. Pour '+n(positions)+' positions, les listes occupent '+mio(compact)+' contre '+mio(plein)+' en scores FP32 complets.';
    texteSiChange($('jury-cout'),texte);
    $('jury-plan').hidden=!c.collectif;
    if(!c.collectif)return;
    const cible=cibleAux(c.device),g=telemetrie?.ressources?.gpu?.find(g=>'cuda:'+g.index===cible);
    const besoin=ram+512*2**20;
    const disponible=g?.libre||telemetrie?.ressources?.ram?.libre;
    const detail=(g?'Mesure sur '+g.nom+' · environ '+gio(besoin)+' pour '+gio(disponible)+' libres, dont 512 Mio de marge de calcul. '+(besoin>disponible?'Risque de repli sur CPU. ':''):'Mesure CPU · environ '+gio(ram)+' de RAM. ')+
      (continu?'L’apprentissage continu reste sur '+c.device+' · '+mio(reserve(c))+' supplémentaires. ':'')+'Durée de la mesure hors estimation.';
    $('jury-plan').innerHTML='<h3>Arbitre · mesure tous les 500 pas</h3><p>'+esc(texte)+'</p>'+barre((g?besoin:ram)/(disponible||ram))+'<small>'+esc(detail)+'</small>';
  }
  function bilan(b){
    return (b.distribution_complete?'':'<p>Ancienne calibration avec probabilités uniformisées hors liste. Recalibre avant de comparer ces chiffres au vote complet.</p>')+(b.continu?'<p>Apprentissage continu sur '+esc(b.continu.appareil)+' · '+n(b.continu.mises_a_jour)+' mises à jour · '+n(b.validation_controleur)+' cibles pour régler la sortie anticipée.</p>':'')+'<p>'+n(b.apprentissage)+' cibles pour apprendre · '+n(b.validation)+' réservées pour comparer les premiers choix.</p>'+
      [...(b.sans_memoire==null?[]:[['Dernier étage sans mémoire',b.sans_memoire]]),[b.sans_memoire==null?'Dernier étage':'Dernier étage avec mémoire',b.dernier],['Vote égal',b.vote],['Statistique',b.arbitre],...(b.contextuel==null?[]:[['Contextuel',b.contextuel]]),['Au moins un étage juste',b.oracle]].map(([titre,p])=>'<b>'+titre+' · '+pourcent(p)+'</b>'+barre(p)).join('')+
      (b.contextuel==null?'':'<p>Attention D'+n(b.dimension)+' · '+n(b.parametres_attention)+' paramètres. Face au statistique, le contextuel récupère '+n(b.recuperes_contexte)+' premiers choix justes et en perd '+n(b.perdus_contexte)+'. Perte en bits par token · statistique '+n(b.bits_statistique)+' · contextuel '+n(b.bits_contextuel)+' (plus bas est préférable).</p>')+
      '<p>Face au dernier étage, l’arbitre statistique récupère '+n(b.recuperes)+' bonnes réponses et en perd '+n(b.perdus)+'.</p>'+
      (b.adaptatif!=null?'<p>Sortie adaptative à seuil nul · '+pourcent(b.adaptatif)+' justes, '+n(b.anticipations)+' sorties précoces simulées.</p>':'')+
      '<details><summary>Contributions et corrections par étage</summary>'+b.etages.map((e,i)=>'<p>E'+i+' · '+pourcent(e.precision)+' justes · influence moyenne '+pourcent(e.poids)+(i?' · '+n(e.corrige)+' corrections et '+n(e.degrade)+' dégradations face à E'+(i-1):'')+'</p>').join('')+'<small>La dernière barre compte les positions où au moins un étage a trouvé la bonne réponse. Le vote peut aussi faire gagner un candidat arrivé deuxième partout. Une influence élevée ne prouve pas une compétence générale.</small></details>';
  }
  let cle='',courant=null,enCours=false,idLu='';
  async function charger(force=false){
    const id=$('models').value, m=unifie.find(x=>x.id===id);
    const signature=JSON.stringify([id,m?.pas,$("politique-sortie").value,telemetrie?.run?.dossier===id&&telemetrie?.run?.statut]);
    if(!force&&signature===cle)return;
    cle=signature;courant=null;
    const zone=$('jury-disponible');
    zone.textContent='Lecture de la calibration…';
    if(!id||!contexteHote.collectif){cle='';zone.textContent='Choisis un modèle sur un Studio à jour.';return;}
    try{
      const data=await api('collectif?modele='+encodeURIComponent(id));
      if(cle!==signature)return;
      courant=data;idLu=id;
      zone.innerHTML=($('politique-sortie').value==='contextuel'&&!data.attention_disponible&&data.bilan?.contextuel==null?'<p>Attention croisée absente. Ouvre « Hypothèses et calibration » pour ajuster les deux arbitres.</p>':'')+(data.bilan?'<p>'+(data.bilan.continu?'Validation indépendante':data.automatique?'Calibration automatique':'Calibration manuelle')+' · '+esc(data.bilan.appareil_calibration||'cpu')+' · '+n(data.k)+' candidats · mémoire '+(data.memoire?'active':'inactive')+'</p>'+bilan(data.bilan):data.attention_disponible?'<p>Les deux arbitres sont disponibles. La mesure sur validation est en attente ou indisponible.</p>':'<p>Aucune calibration pour ce pas. Le vote fonctionne immédiatement. Pour l’arbitre, ouvre les réglages ci-dessous.</p>');
      planChat();
      afficherCourbes(telemetrie?.run);
    }catch(e){if(cle===signature){zone.textContent=e.message;cle='';}}
  }
  function chat(mode){
    $('jury-chat').hidden=!actif(mode);
    if(mode==='contextuel')$('jury-contexte-chat').checked=true;
    const sel=$('jury-appareil');
    for(const g of telemetrie?.ressources?.gpu||[]){
      const id='cuda:'+g.index;
      if(![...sel.options].some(o=>o.value===id))sel.add(new Option('GPU '+g.index+' · '+g.nom,id));
    }
    $('jury-contexte-chat').disabled=mode==='contextuel';
    $('jury-vote').hidden=mode!=='vote';
    $('jury-limite').hidden=mode!=='adaptatif';
    $('jury-valeur').textContent=n(+$('jury-seuil').value)+' points de précision';
    if(actif(mode)&&!enCours)charger();
  }
  $('jury-seuil').oninput=()=>chat('adaptatif');
  for(const id of ['jury-memoire-chat','jury-k-chat','politique-sortie'])$(id).addEventListener('change',()=>planChat());
  action('jury-calibrer',async()=>{
    const modele=$('models').value,texte=$('jury-texte').value;
    if(!contexteHote.arbitre_continu&&$('jury-appareil').value.startsWith('cuda'))throw Error('Redémarre le Studio pour activer la calibration GPU.');
    const contextuel=$('jury-contexte-chat').checked,dimension=+$('jury-dimension-chat').value;
    if(contextuel&&!contexteHote.arbitre_contextuel)throw Error('Redémarre le Studio après le run pour calibrer l’attention croisée.');
    if(!texte.trim())throw Error('Ajoute un passage de calibration.');
    const zone=$('jury-disponible');
    enCours=true;
    try{
      const job=await api('collectif',{modele,texte,gpu_aux:appareilAux(),contextuel,dimension,appareil_calibration:$('jury-appareil').value,k:+$('jury-k-chat').value,memoire:$('jury-memoire-chat').checked});
      await suivreJob(job.id,j=>{if(modele===$('models').value)zone.textContent=j.progression||j.etat;});
    }finally{enCours=false;await charger(true);}
  });
  function generation(){
    if(!contexteHote.collectif)throw Error('Mets à jour le serveur Studio pour utiliser la décision collective.');
    const mode=$('politique-sortie').value;
    if(mode==='contextuel'&&!contexteHote.arbitre_contextuel)throw Error('Redémarre le Studio après le run pour utiliser l’attention croisée.');
    const o={mode:mode==='arbitre'?'appris':mode,k:+$('jury-k-chat').value,memoire:$('jury-memoire-chat').checked,seuil:+$('jury-seuil').value/100};
    if(mode==='vote'&&$('jury-poids').value.trim()){
      o.poids=$('jury-poids').value.trim().split(/\s+/).map(x=>Number(x.replace(',','.')));
      if(o.poids.some(x=>!Number.isFinite(x)||x<0))throw Error('Sépare les poids positifs ou nuls par des espaces.');
    }
    return o;
  }
  function memoireChat(a){
    const mode=$('politique-sortie').value;
    if(!actif(mode))return 0;
    const mem=mode==='vote'?$('jury-memoire-chat').checked:courant?.memoire??true;
    const pas=mem?128:1;
    const dim=courant?.bilan?.dimension||64,k=courant?.k||64;
    const attention=mode==='contextuel'?12*dim*a.width+a.etages*(2*a.width+k*(12*a.width+24*dim+8*a.etages)):0;
    return attention+16*a.etages*a.vocab+pas*(12*a.vocab+24*a.width)+(pas+(mode==='adaptatif'?+$('max-tokens').value:0))*a.etages*(8*64+4);
  }
  let derniereCle='';
  let source='',signatureCourbes='',lecture=0;
  function evolution(direct,m,run){
    const suivi=direct||!!(run&&run.dossier===m?.id);
    const zone=$('jury-courbes'),id=suivi?run?.id:m?.id;
    if(id!==source){source=id;signatureCourbes='';zone.hidden=true;lecture=0;}
    function tracer(data){
      if(source!==id||!data?.action)return;
      const pts=data.points||[],fin=pts.at(-1),cle=JSON.stringify(data);
      if(signatureCourbes===cle)return;
      signatureCourbes=cle;
      zone.hidden=false;
      zone.innerHTML='<h2>Arbitre et sorties anticipées · Early exit</h2><p>'+esc(data.action)+' · pas '+n(data.pas)+(fin?' · dernière mesure au pas '+n(fin.pas)+' en '+n(fin.secondes)+' s':'')+'</p>';
      if(!fin){if(data.action==='Mesure impossible')zone.innerHTML+='<small>Vérifie le journal. Prévois au moins 512 cibles valides dans quatre blocs de validation. Les poids appris en continu restent dans la sauvegarde.</small>';return;}
      zone.innerHTML+='<small>Dernière mesure · '+esc(fin.appareil_calibration||'cpu')+' · blocs fixes '+(data.origine==='validation'?'du corpus de validation':'des premiers lots d’entraînement')+' · '+n(fin.validation)+' cibles réservées à la comparaison. Les mesures sont prises tous les 500 pas et à la fin. La précision mesure le premier choix du token suivant. Les sorties sont simulées à seuil nul, le gain de vitesse reste à mesurer.</small><div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:20px;margin-top:18px"></div><label>Pas observé <output></output><input type="range" min="0" max="'+(pts.length-1)+'" value="'+(pts.length-1)+'" style="width:100%"></label><details><summary>Détail du pas observé</summary><div></div></details>';
      const grille=zone.querySelector('div'),curseur=zone.querySelector('input');
      curseur.disabled=pts.length===1;
      const couleurs=['#72e4ce','#8bb7ff','#f4c985','#d6a5ff','#ff989b','#a1db77','#81d8ff','#f5a2de'];
      function dessin(j){
        const p=pts[j];
        zone.querySelector('output').textContent=n(p.pas);
        zone.querySelector('details div').innerHTML=bilan(p);
        grille.replaceChildren();
        const etages=fn=>fin.etages.map((_,i)=>['E'+i,b=>fn(b,i)]);
        function graphe(titre,series,format=pourcent){
          series=series.filter(([,f])=>pts.every(b=>Number.isFinite(f(b))));
          if(!series.length)return;
          const valeurs=series.flatMap(([,f])=>pts.map(f)),bas=Math.min(...valeurs),haut=Math.max(...valeurs);
          const x=b=>pts.length===1?184:46+278*(b.pas-pts[0].pas)/(fin.pas-pts[0].pas);
          const y=v=>haut===bas?61:104-86*(v-bas)/(haut-bas);
          const bloc=document.createElement('div');
          bloc.innerHTML='<h3>'+titre+'</h3><svg viewBox="0 0 340 132" style="width:100%" role="img" aria-label="'+titre+'"><path stroke="#354658" fill="none" d="M46 18H324M46 104H324M'+x(p)+' 12V110"/><g fill="#adc0d6" font-size="10">'+[...new Set([haut,bas])].map(v=>'<text y="'+(y(v)+3)+'">'+format(v)+'</text>').join('')+'<text x="46" y="126">'+n(pts[0].pas)+' pas</text>'+(pts.length>1?'<text x="324" text-anchor="end" y="126">'+n(fin.pas)+' pas</text>':'')+'</g>'+series.map(([nom,f],i)=>'<g fill="'+couleurs[i%couleurs.length]+'"><polyline fill="none" stroke="'+couleurs[i%couleurs.length]+'" stroke-width="2" points="'+pts.map(b=>x(b)+','+y(f(b))).join(' ')+'"/><circle cx="'+x(p)+'" cy="'+y(f(p))+'" r="3.5"><title>'+nom+' · '+format(f(p))+'</title></circle></g>').join('')+'</svg>'+series.map(([nom,f],i)=>'<span style="display:inline-block;margin-right:14px;color:'+couleurs[i%couleurs.length]+'">'+nom+' '+format(f(p))+'</span>').join('');
          grille.append(bloc);
        }
        const precision=etages((b,i)=>b.etages[i]?.precision);
        precision.at(-1)[0]+=' (dernier)';
        graphe('Précision par étage et par décision',[...precision,['Vote égal',b=>b.vote],['Statistique',b=>b.arbitre],['Contextuel',b=>b.contextuel],['Adaptatif',b=>b.adaptatif]]);
        graphe('Perte en bits par token · plus bas est préférable',[['Statistique',b=>b.bits_statistique],['Contextuel',b=>b.bits_contextuel]],n);
        graphe('Contextuel face au statistique · tokens',[['Récupérés',b=>b.recuperes_contexte],['Perdus',b=>b.perdus_contexte]],n);
        graphe('Positions cumulées · apprentissage continu',[['Positions',b=>b.continu?.positions]],n);
        graphe('Sorties simulées par étage',[['Anticipées',b=>b.taux_sortie],...etages((b,i)=>b.sorties?.[i]/b.validation)]);
        graphe('Influence moyenne dans le vote appris',etages((b,i)=>b.etages[i]?.poids));
        graphe('Arbitre face au dernier étage · tokens',[['Récupérés',b=>b.recuperes],['Perdus',b=>b.perdus]],n);
      }
      curseur.oninput=()=>dessin(+curseur.value);
      curseur.oninput();
      if(suivi&&run.dossier===$('models').value&&!enCours&&data.action==='Mesure terminée')charger(true);
    }
    if(!suivi)return tracer(id===idLu&&courant?.courbes);
    if(!run)return;
    if('courbes_collectif' in run)return tracer(run.courbes_collectif);
    if(Date.now()>lecture&&/^[a-f0-9]{32}$/.test(id)){
      lecture=Date.now()+6000;
      fetch('/assets/jury-'+id+'.json',{cache:'no-store'}).then(r=>r.ok?r.json():null).then(tracer).catch(()=>{});
    }
  }
  function afficherJury(direct,m,run){
    const info=direct?(run?.direct?.jury_continu||run?.courant?.jury_continu):null;
    const live=$('jury-direct');live.hidden=!info;
    if(info)live.innerHTML='<h2>Arbitres en continu · '+esc(info.appareil)+'</h2><p>'+n(info.positions)+' positions cumulées · '+n(info.mises_a_jour)+' mises à jour · '+n(info.echantillon)+' positions maximum par pas · '+(info.repris?'état restauré':'nouvel apprentissage')+'</p>'+
      (info.bits_statistique==null?'<small>En attente de deux avis.</small>':'<p>Perte moyenne depuis le démarrage · statistique '+n(info.bits_statistique)+' · contextuel '+n(info.bits_contextuel)+' bits/token.</p><small>Ces pertes portent sur les exemples en cours d’apprentissage. Utilise les courbes de validation pour comparer la généralisation.</small>');
    evolution(direct,m,run);
    const zone=$('jury-telemetrie');
    if(!$('jury-courbes').hidden&&(direct||courant?.automatique)){zone.hidden=true;return;}
    if(direct&&run?.progression_arbitre&&!run.collectif){
      zone.hidden=false;derniereCle='';
      zone.textContent=run.progression_arbitre;
      return;
    }
    if(!direct&&m?.config.etages>=2&&m.id===$('models').value&&contexteHote.collectif&&!enCours)charger();
    const b=direct?run?.collectif:(m?.id===$('models').value&&m.id===idLu&&courant?.bilan);
    zone.hidden=!b;
    if(!b||derniereCle===JSON.stringify(b))return;
    derniereCle=JSON.stringify(b);
    zone.innerHTML='<h2>Décision collective · échantillon de calibration</h2>'+bilan(b);
  }
  function message(art,s){
    const p=document.createElement('p');p.className='hint';
    p.textContent='Influence moyenne · '+s.poids.map((w,i)=>'E'+i+' '+pourcent(w)).join(' · ')+
      ' — '+n(s.changements)+' choix différents du dernier étage consulté sur '+n(s.decisions)+' décisions, avant échantillonnage.';
    art.append(p);
    if(!s.trace?.length)return;
    const vue=document.createElement('details');
    vue.className='pli';
    vue.innerHTML='<summary>Explorer la décision token par token</summary><label>Position<input type="range" min="1" value="1" max="'+s.trace.length+'"></label><div></div><small>La barre représente le poids de chaque étage. La température, le Top-P et la pénalité de répétition peuvent faire tirer un autre token. Un fragment isolé peut sembler illisible.</small>';
    const curseur=vue.querySelector('input'),zone=vue.querySelector('div');
    const token=v=>'<code>'+esc(JSON.stringify(v))+'</code>';
    curseur.oninput=()=>{
      const t=s.trace[+curseur.value-1];
      zone.innerHTML='<p><b>'+curseur.value+' / '+s.trace.length+'</b> · choix collectif '+token(t.choix)+' ('+pourcent(t.score)+') · tirage '+token(t.tire)+'</p>'+
        (t.statistique!=null?'<p>Avant reclassement · '+token(t.statistique)+' ('+pourcent(t.score_statistique)+'). Les avis ci-dessous sont reclassés, leur poids de vote reste identique.</p>':'')+
        t.avis.map(([mot,proba,poids],i)=>'<small>E'+i+' · '+token(mot)+' à '+pourcent(proba)+' · influence '+pourcent(poids)+'</small>'+barre(poids)).join('')+
        (t.gain==null?'':'<p>Sortie anticipée · gain estimé en continuant '+n(100*t.gain)+' points.</p>');
    };
    curseur.oninput();art.append(vue);
  }
  return {actif,options,reserve,simuler,restaurer,chat,generation,memoireChat,telemetrie:afficherJury,message};
}
