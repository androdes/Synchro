'use strict';
const recetteNarrative=[
        'Thomslionel/french_stories:default:text=37',
        'btecsec/tinystories-fr:default:text=2.9',
        'Thomslionel/burkina_stories:default:Histoire=0.1',
        'rayml/french_gutenberg:default:content=15',
        'HuggingFaceFW/fineweb-2:fra_Latn:text=30',
        'wikimedia/wikipedia:20231101.fr:text=15'
      ].join(', ');
function creerAtelierCorpus(){
  const catalogue=[
    ['Web français','HuggingFaceFW/fineweb-2:fra_Latn:text',25],
    ['Littérature','rayml/french_gutenberg:default:content',10],
    ['Récits variés','Thomslionel/french_stories:default:text',0],
    ['Contes du Burkina','Thomslionel/burkina_stories:default:Histoire',0],
    ['Récits courts','btecsec/tinystories-fr:default:text',5],
    ['Éducation','HuggingFaceFW/fineweb-edu:sample-10BT:text',12],
    ['Sciences','HuggingFaceTB/cosmopedia:openstax:text',10],
    ['Encyclopédie','wikimedia/wikipedia:20231101.fr:text',8],
    ['Dialogue','OpenLLM-France/Claire-Dialogue-French-CC-BY-SA:default:text',8],
    ['Dialogue','OpenAssistant/oasst1::conversations',0],
    ['Mathématiques','openai/gsm8k:main:question+answer',8],
    ['Mathématiques','nvidia/OpenMathInstruct-2:default:problem+generated_solution',0],
    ['Python','codeparrot/github-code-clean:Python-all:code',7],
    ['Sens commun','tau/commonsense_qa:default:question+choices',5],
    ['Philosophie','Hypersniper/philosophy_dialogue:default:output',2]
  ];
  for(const [spec,{nom}] of indexGeneraliste)if(!catalogue.some(x=>x[1]===spec))catalogue.push([nom,spec,0]);
  const stage=$('corpus-stage'),raw=$('corpus-raw'),f=form.elements,filtre=$('corpus-filter');
  let etages={},signature='';
  for(const nom of new Set(catalogue.map(x=>x[0])))filtre.add(new Option(nom,nom));
  $('corpus-list').innerHTML=catalogue.map(([nom,spec,p])=>'<label style="display:grid;grid-template-columns:1fr 5rem;align-items:center;margin-bottom:6px"><span>'+nom+'<br><small style="overflow-wrap:anywhere">'+spec+'</small></span><input aria-label="Poids '+spec+'" type="number" step="any" min="0" value="'+p+'"></label>').join('');
  const poids=[...$('corpus-list').querySelectorAll('input')];
  action('corpus-example',()=>{
    filtre.value='';
    poids.forEach((e,i)=>{e.parentElement.hidden=false;e.value=catalogue[i][2];});
  });
  filtre.onchange=()=>poids.forEach((e,i)=>e.parentElement.hidden=!!filtre.value&&filtre.value!==catalogue[i][0]);
  const recette=()=>etages[stage.value]??f.hf_dataset.value;
  const editeur=$('domaines-liste');
  function remplirDomaines(spec){
    const ouverts=[...editeur.children].map(d=>d.open);
    const cible=new Map(spec.split(',').map(p=>p.trim().split('=')));
    const connu=[...cible.keys()].some(s=>indexGeneraliste.has(s));
    const groupes=domainesSynchro.map(([g,masse,src])=>{
      const poids=src.map(([,s,w])=>connu?Number(cible.get(s)||0):w);
      const total=poids.reduce((a,b)=>a+b,0);
      return '<details class="pli"><summary>'+g+' · '+src.length+' sources</summary><label>Poids du domaine<input type="number" min="0" step="any" value="'+(connu?+total.toFixed(7):masse)+'"></label><div class="fields">'+src.map(([nom,s,w],i)=>'<label title="'+s+'">'+nom+'<input type="number" min="0" step="any" value="'+(total?+(100*poids[i]/total).toFixed(7):w)+'"></label>').join('')+'</div></details>';
    });
    editeur.innerHTML=groupes.join('');
    ouverts.forEach((v,i)=>editeur.children[i].open=v);
    apercuDomaines();
  }
  function brouillon(){
    return composerDomaines(domainesSynchro.map(([g,,src],i)=>{
      const valeurs=[...editeur.children[i].querySelectorAll('input')].map(e=>{
        if(!e.checkValidity()||e.value==='')throw Error('Saisis un poids positif ou nul pour '+g+'.');
        return +e.value;
      });
      return [g,valeurs[0],src.map(([nom,s],j)=>[nom,s,valeurs[j+1]])];
    }));
  }
  function apercuDomaines(){
    try{
      const lignes=brouillon().split(', ').map(s=>s.split('=')),total=lignes.reduce((a,b)=>a+Number(b[1]),0);
      $('domaines-apercu').innerHTML=resumeDomaines(lignes.map(l=>l[0]),lignes.map(l=>l[1]/total));
    }catch(e){$('domaines-apercu').textContent=e.message;}
  }
  editeur.oninput=apercuDomaines;
  action('domaines-defaut',()=>remplirDomaines(recetteGeneraliste));
  action('domaines-appliquer',()=>{
    const spec=brouillon();
    if(!stage.value){
      source('hf');f.hf_config.value='';f.hf_split.value='train';f.hf_rows.value=0;f.text_field.value='text';f.streaming.checked=true;
    }else if(!f.hf_dataset.value.trim()||f.hf_split.value!=='train')throw Error('Sélectionne d’abord une recette commune HF train.');
    $('corpus-unit').value='tokens';$('corpus-lang').value='toutes';$('corpus-quality').checked=false;
    $('corpus-pedagogie').value='domaine';$('corpus-seuil').value=40;
    ecrire(spec);choisir();estimer();
  });
  function choisir(){
    raw.value=recette();
    remplirDomaines(raw.value);
    $('corpus-reset').disabled=!stage.value;
    $('corpus-licenses').replaceChildren();
    $('corpus-apply').textContent='Remplacer '+(stage.value?'la recette E'+stage.value:'le mélange commun')+' par ces poids';
    const parts=Object.fromEntries(raw.value.split(',').map(p=>p.trim().split('=')));
    if(catalogue.some(([,s])=>s in parts))poids.forEach((e,i)=>e.value=parts[catalogue[i][1]]||0);
  }
  stage.onchange=()=>{choisir();estimer();};
  function ecrire(spec){
    if(stage.value){
      if(spec.trim())etages[stage.value]=spec;
      else delete etages[stage.value];
    }else f.hf_dataset.value=spec;
    $('corpus-licenses').replaceChildren();
  }
  raw.oninput=()=>ecrire(raw.value);
  raw.onchange=choisir;
  action('corpus-reset',()=>{delete etages[stage.value];choisir();estimer();});
  action('corpus-apply',()=>{
    const spec=poids.flatMap((e,i)=>+e.value>0?[catalogue[i][1]+'='+e.value]:[]).join(', ');
    if(!spec)throw Error('Choisis au moins un poids positif.');
    if(stage.value&&(!$('source').value.startsWith('hf')||!f.hf_dataset.value.trim()))throw Error('Configure d’abord la recette commune Hugging Face.');
    if(!stage.value){
      source('hf');f.hf_config.value='';f.hf_split.value='train';f.hf_rows.value=0;f.text_field.value='text';f.streaming.checked=true;
    }
    ecrire(spec);choisir();estimer();
  });
  action('corpus-narratif',()=>{
    if(!stage.value){
      source('hf');f.hf_config.value='';f.hf_split.value='train';f.hf_rows.value=0;f.text_field.value='text';f.streaming.checked=true;
    }else if(!$('source').value.startsWith('hf')||!f.hf_dataset.value.trim()){
      throw Error('Configure d’abord la recette commune Hugging Face.');
    }
    $('corpus-unit').value='tokens';
    $('corpus-recycle').checked=true;
    filtre.value='';
    filtre.onchange();
    ecrire(recetteNarrative);choisir();estimer();
  });
  action('corpus-cards',async()=>{
    const zone=$('corpus-licenses'),spec=recette();
    zone.textContent='Consultation des fiches…';
    const fiches=await api('hf/fiches',{hf_dataset:spec});
    if(recette()!==spec)return;
    zone.innerHTML='<p>Déclarations du dépôt, parfois incomplètes. Vérifie les conditions de chaque sous-ensemble. La révision affichée ne verrouille pas le flux.</p>'+fiches.map(x=>
      '<p><a target="_blank" rel="noopener" href="https://huggingface.co/datasets/'+esc(x.repo)+'">'+esc(x.repo)+'</a> · '+esc(x.erreur||[x.licence||'licence inconnue',String(x.langues||'langue inconnue').slice(0,85),x.revision?.slice(0,8),x.acces?'accès restreint':''].filter(Boolean).join(' · '))+'</p>').join('');
  });
  function restaurer(o){
    $('corpus-on').checked=!!o;
    etages={...o?.etages};
    stage.value='';
    $('corpus-unit').value=o?.unite||'tokens';
    $('corpus-lang').value=o?.langue||'toutes';
    $('corpus-dedup').checked=o?.dedup??true;
    $('corpus-quality').checked=!!o?.qualite;
    $('corpus-pedagogie').value=o?.pedagogie||'non';
    $('corpus-seuil').value=o?.seuil??45;
    $('corpus-proches').checked=!!o?.proches;
    $('corpus-recycle').checked=o?.recycler??true;
    $('corpus-pack').checked=o?.packing??true;
    signature='';
  }
  function lire(c){
    const pedagogie=$('corpus-pedagogie').value;
    $('corpus-seuil').disabled=pedagogie==='non';
    return {...(pedagogie==='non'?{}:{pedagogie,seuil:+$('corpus-seuil').value}),...($('corpus-proches').checked?{proches:true}:{}),recycler:$('corpus-recycle').checked,unite:$('corpus-unit').value,packing:$('corpus-pack').checked,langue:$('corpus-lang').value,
      dedup:$('corpus-dedup').checked,qualite:$('corpus-quality').checked,
      etages:c.hf_dataset?Object.fromEntries(Object.entries(etages).filter(([k])=>+k<c.etages)):{}};
  }
  function barre(parts){
    return '<div style="display:flex;height:12px;gap:1px;overflow:hidden;border-radius:4px;background:#0d1622;margin:8px 0">'+parts.map(([nom,p],i)=>'<span title="'+esc(nom)+' · '+n(p*100)+' %" style="width:'+p*100+'%;background:'+palettes[i%palettes.length]+'"></span>').join('')+'</div>';
  }
  function afficher(c,volume){
    const o=c.atelier_corpus,plan=$('corpus-plan');
    if(c.recits!=null){
      const parts=[['French Stories',55],['Gutenberg',15],['FineWeb',20-c.recits],['Wikipédia',10],['Scènes construites',c.recits]].map(([k,v])=>[k,v/100]);
      const contenu=barre(parts)+parts.map(([k,v])=>'<p>'+esc(k)+' · '+n(v*100)+' % · ≈ '+n(Math.round(v*volume))+' tokens</p>').join('');
      $('recits-mix').innerHTML=contenu;
      plan.hidden=false;plan.innerHTML='<h3>Récits · lecture locale</h3>'+contenu;
      return;
    }
    plan.hidden=$('corpus-options').hidden=$('corpus-random-label').hidden=!o;
    $('corpus-legacy-hint').hidden=!!o;
    $('hf-apercu').textContent=o?'Examiner les textes de la recette':'Voir les premiers textes Hugging Face';
    if(!o)return;
    $('corpus-stage').parentElement.title='Changer de recette modifie l’éditeur et l’aperçu. Le mode d’exécution détermine quelle recette sera utilisée.';
    if(stage.options.length!==c.etages+1){
      const avant=stage.value;
      stage.replaceChildren(new Option('Commune',''));
      for(let i=0;i<c.etages;i++)stage.add(new Option('Étage '+i,i));
      stage.value=+avant<c.etages?avant:'';
      choisir();
    }
    if(document.activeElement!==raw&&raw.value!==recette())choisir();
    const t=c.contexte,taille=Math.min(224,t);
    const parts=Array.from({length:Math.min(32,o.packing?Math.ceil(t/taille):1)},(_,i)=>['Texte '+(i+1),Math.min(taille,t-i*taille)/t]);
    if(o.packing&&parts.length*taille<t)parts.push(['Autres textes',1-parts.length*taille/t]);
    $('corpus-schema').innerHTML=barre(parts)+'<small>Exemple avec des textes de 224 tokens, EOS compris · '+n(o.packing?t:taille)+' / '+n(t)+' places utilisées.</small>';
    const actif=c.construction_int4?.actif??c.etage_actif;
    const phases=c.cycle_etages&&!c.cycle_memes_lots?Array.from({length:c.etages},(_,i)=>i):[actif];
    plan.innerHTML='<h3>Répartition visée · '+(o.packing?'fenêtres pleines':'un texte à la fois')+'</h3>'+
      '<p>'+(o.recycler?'Chaque source recommence séparément. Surveille les relectures des petits corpus.':'Les sources épuisées attendent les autres. Leurs parts peuvent diminuer.')+'</p>'+
      (c.mode==='finetune'||c.vision?'<p>Désactive l’atelier avant de lancer ce mode.</p>':'')+
      (c.reprise_pages?'<p>La reprise INT4 crée un nouveau dossier.</p>':'')+
      (c.hf_rows&&c.hf_dataset?'<p>Limite de '+n(c.hf_rows)+' lignes par passage. Le lecteur pourra revoir les mêmes textes.</p>':'')+
      phases.map(i=>{
        const spec=o.etages[i]||c.hf_dataset||'Local', lignes=spec.split(',').map(x=>x.trim().split('='));
        const total=lignes.reduce((s,[,p])=>s+Number(p??1),0);
        const parts=lignes.map(([s,p])=>[catalogue.find(r=>r[1]===s)?.[0]||s.split(':')[0],Number(p??1)/total]);
        if(!total||parts.some(([,p])=>!Number.isFinite(p)||p<=0))return 'Vérifie les poids.';
        return '<b>'+(i>=0?'E'+i:'Tous les étages')+' · '+(o.etages[i]?'personnalisé':'commun')+'</b>'+barre(parts)+resumeDomaines(lignes.map(l=>l[0]),parts.map(p=>p[1]),o.unite==='tokens'?volume:null)+
          '<details class="pli"><summary>'+n(volume)+' tokens par phase · objectifs en '+o.unite+'</summary>'+
          parts.map(([nom,p],j)=>'<p><span style="color:'+palettes[j%palettes.length]+'">●</span> '+esc(nom)+' · '+n(p*100)+' %'+(o.unite==='tokens'?' · '+n(Math.round(volume*p))+' tokens':'')+(nom==='Récits courts'&&o.unite==='tokens'?' · ≈ '+n(volume*p/4000000)+' passage(s) sur TinyStories FR (repère de 4 M de tokens, variable selon le tokenizer et les filtres)':'')+'</p>').join('')+'</details>';
      }).join('');
    if(Object.keys(o.etages).length&&actif<0&&phases.length===1)plan.innerHTML+='<p>Les recettes par étage restent en réserve. Choisis une phase séquentielle ou un cycle sans rejeu pour les utiliser.</p>';
  }
  function suivre(s){
    const zone=$('corpus-live');zone.hidden=!s;
    if(!s||JSON.stringify(s)===signature)return;
    signature=JSON.stringify(s);
    const somme=a=>a.reduce((x,y)=>x+y,0),total=somme(s.tokens),mesures=s[s.unite];
    const base=s.base_melange||mesures.map(()=>0),volume=somme(mesures)-somme(base);
    const parts=s.sources.map((nom,i)=>[nom,(mesures[i]-base[i])/Math.max(1,volume)]);
    const alerte=i=>volume>0&&Math.abs(parts[i][1]-s.cibles[i])>=.05;
    const ancien=!s.relectures;
    const danger=parts.some((_,i)=>alerte(i))||s.indisponibles?.length;
    const ouvert=zone.querySelector('details')?.open;
    zone.innerHTML='<h2>Corpus · '+(s.etage>=0?'phase E'+s.etage:'lot commun')+'</h2><p>'+n(total)+' tokens · '+n(100*total/Math.max(1,s.places))+' % du contexte rempli · '+n(s.separateurs)+' fins de texte</p>'+
      resumeDomaines(s.sources,s.tokens.map(v=>v/Math.max(1,total)),total)+
      (s.notes?'<p>Score moyen retenu · '+n(s.score_total/s.notes)+' / 100 sur '+n(s.notes)+' documents</p>':'')+
      (danger?'<p style="color:#ffcb86"><b>Répartition à surveiller</b> · Une source est indisponible ou s’écarte de sa cible d’au moins 5 points. Un écart initial peut disparaître avec les lots suivants.</p>':'')+
      '<small>'+(s.recits?'Lecture locale sans boucle. Les documents terminés sont comptés par séparateur.':ancien?'Ancien lecteur · les passages par source ne sont pas enregistrés. Une source épuisée attend la fin des autres.':s.recycler?'Relecture indépendante · chaque source reprend à son début dès son épuisement.':'Relecture groupée · toutes les sources attendent la fin du cycle.')+'</small>'+
      '<h3>Réel et cible en '+esc(s.unite)+'</h3>'+(somme(base)?'<small>Parts depuis la reprise pour éviter un rattrapage brutal. Les volumes restent cumulés.</small>':'')+
      barre(parts)+barre(s.sources.map((nom,i)=>[nom,s.cibles[i]]))+
      (parts.length>10?'<details class="pli" '+(ouvert?'open':'')+'><summary>'+parts.length+' sources · détails et relectures</summary>':'')+
      parts.map(([nom,p],i)=>{
        const delta=100*(p-s.cibles[i]),tours=s.relectures?.[i];
        return '<div style="border-top:1px solid #304153;padding:10px 0;overflow-wrap:anywhere"><span style="color:'+palettes[i%palettes.length]+'">●</span> '+esc(indexGeneraliste.get(nom)?.nom||nom)+
          '<div style="display:flex;flex-wrap:wrap;gap:6px 16px"><b>'+n(100*p)+' % lus · '+n(100*s.cibles[i])+' % visés</b><span style="color:'+(alerte(i)?'#ffcb86':'#83daca')+'">'+(delta>0?'+':'')+n(delta)+' pts</span>'+
          '<span>'+n(s.tokens[i])+' tokens · '+n(s.documents[i])+(s.recits?' textes terminés':' textes ouverts')+'</span>'+
          (tours==null?'':'<span>'+n(tours)+' relecture(s) engagée(s)</span>')+
          (s.indisponibles?.includes(i)?'<b style="color:#ffcb86">Source en attente ou filtrée</b>':'')+'</div></div>';
      }).join('')+
      (parts.length>10?'</details>':'')+
      (s.recits?'<small>Lecture locale sans recyclage pendant cette reprise. Certains livres peuvent avoir été vus auparavant.</small>':'<small>Une relecture réutilise des textes déjà vus. Si le compteur grimpe vite, baisse le poids de la source ou ajoute des récits différents. Les deux barres montrent le réel puis la cible.<br>Tokens par langue estimée · '+Object.entries(s.langues).map(([k,v])=>esc(k)+' '+n(v)).join(' · ')+'<br>Rejets · '+(Object.entries(s.rejets).map(([k,v])=>esc(k)+' '+n(v)).join(' · ')||'aucun')+'</small>');
  }
  action('corpus-probe',async()=>{
    const zone=$('corpus-result'),modele=pageActive()?.id||modeleActif();
    zone.textContent='Chargement…';
    const job=await api('competences',{auxiliaire:appareilAux(),modele});
    const result=await suivreJob(job.id,j=>zone.textContent=j.progression||j.etat);
    if(!result.length){zone.textContent='Aucun exemple encodable dans le contexte.';return;}
    if(result[0].version!==2){zone.textContent='Redémarre le Studio pour activer le test narratif v2.';return;}
    const {labels,total}=result[0],index=new Map(result.map(x=>[x.nom,x]));
    const paires=result.filter(x=>x.nom.endsWith(' A')).map(x=>[x,index.get(x.nom.slice(0,-1)+'B')]).filter(p=>p[1]);
    const ligne=(nom,ps,max)=>'<p><b>'+esc(nom)+'</b> · '+(ps.length?labels.map((l,i)=>esc(l)+' '+ps.filter(p=>p.every(x=>x.marges[i]>0)).length+'/'+ps.length).join(' · '):'aucune paire complète')+(ps.length<max?' · '+(max-ps.length)+' exclues':'')+'</p>';
    const nouveau=x=>/^(But|Cause|Identité|Position|Engagement|État) /.test(x.nom);
    function afficherResultats(){
      const choix=$('sondes-choix').value;
      const bloc=(recent,themes)=> {
        const ps=paires.filter(([x])=>nouveau(x)===recent);
        return ligne(recent?'Récits':'Historique',ps,24)+
          ['court','long'].map(d=>ligne(d,ps.filter(([x])=>x.nom.endsWith(d+' A')),12)).join('')+
          '<details><summary>Par thème</summary>'+themes.map(t=>ligne(t,ps.filter(([x])=>x.nom.startsWith(t+' ')),recent?4:6)).join('')+'</details>';
      };
      zone.innerHTML='<p>'+esc(modele.split('/').at(-1))+' · '+esc(result[0].appareil||'cpu')+'</p>'+(choix==='initial'?'':bloc(true,['But','Cause','Identité','Position','Engagement','État']))+(choix==='recits'?'':bloc(false,['Lieu','Personnage','Objet','Intention']))+
        '<small>Deux variantes justes sont nécessaires. Les égalités échouent. Un score de préférence ne garantit pas que le modèle inventera une suite cohérente.</small>'+
        result.filter(x=>choix==='toutes'||nouveau(x)===(choix==='recits')).map(x=>'<details class="pli"><summary>'+esc(x.nom.replace(/ ([AB])$/,(_,v)=>v==='A'?' · 1':' · 2'))+'</summary><span translate="no">'+esc(x.amorce)+'</span><p>Attendu · <span translate="no">'+esc(x.attendu)+'</span><br>Alternative · <span translate="no">'+esc(x.alternative)+'</span></p>'+expliquerMarges(x.marges,labels)+'</details>').join('')+'<small>'+result.length+' / '+total+' exemples encodables au total.</small>';
    }
    $('sondes-choix').onchange=afficherResultats;
    afficherResultats();
  });
  return {lire,afficher,suivre,restaurer};
}
