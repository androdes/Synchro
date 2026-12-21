'use strict';
(()=>{
  const f=$('fab-form'),e=f.elements,etat=$('fab-etat'),stop=$('fab-stop'),utiliser=$('fab-utiliser');
  let id=null,chemin='';
  const sauvegarde='synchro-fabrique-v1';
  const lire=()=>Object.fromEntries([...e].filter(x=>x.name).map(x=>[x.name,x.type==='number'?+x.value:x.type==='checkbox'?x.checked:x.value]));
  const libelles={PROCHE:'Doublon sémantique',ACCEPTER:'Avis favorable',NETTOYER:'À nettoyer',VERIFIER:'À vérifier',RESERVER:'À réserver',REJETER:'Rejeté',FILTRE:'Préfiltré'};
  const cartes=lignes=>'<div class="fab-cartes">'+tiles(lignes)+'</div>';
  function duree(sec){
    if(!Number.isFinite(sec)||sec<0)return '—';
    if(sec>=86400)return n(sec/86400)+' j';
    if(sec>=3600)return n(Math.floor(sec/3600))+' h '+String(Math.floor(sec/60)%60).padStart(2,'0');
    return sec>=60?n(Math.floor(sec/60))+' min '+String(Math.floor(sec)%60).padStart(2,'0')+' s':n(Math.floor(sec))+' s';
  }
  const noms={professeur:'Professeur détaillé',court:'Professeur court',express:'Express',intelligent:'Intelligent',auto:'Auto-apprenant',regles:'Règles spécialisées',eleve:'Élève CPU',classifieur:'Classificateur'};
  function perf(s={}){
    const l=s.lecture_ms,g=s.generation_ms;
    const lignes=[];
    if(s.temps_strata){
      lignes.push(['Lecture',l?n(1000*s.lecture/l)+' tok/s':'—'],['Génération',g?n(1000*s.generation/g)+' tok/s':'—'],
        ['Entrée · sortie',n(s.entree||s.lecture||0)+' · '+n(s.sortie||s.generation||0)+' tok.'],['Temps du serveur juge externe',n(s.temps_strata)+' s']);
      if(l&&g)lignes.push(['Temps de décodage',n(100*g/(l+g))+' %']);
    }
    for(const k of ['professeur','express','regles','eleve','classifieur'])if(s[k])lignes.push([k==='professeur'?'Extraits du serveur juge externe':noms[k],n(s[k])]);
    if(s.gpu_qualite)lignes.push(['Classificateur',s.gpu_qualite]);
    if(s.gpu_similarite)lignes.push(['Similarité',s.gpu_similarite]);
    if(s.appris!=null)lignes.push(['Élève · '+s.domaine,n(s.appris)+' exemples'],['Erreur récente',s.erreur==null?'—':n(s.erreur)+' pts']);
    return lignes.length?cartes(lignes)+(s.temps_strata?'<p class="hint">'+(l&&g?'Horloge du moteur, hors réseau. Les tokens en cache peuvent être exclus de la lecture.':'Le serveur juge externe ne fournit pas toutes les durées. Le temps global inclut le réseau.')+'</p>':''):'';
  }
  function comparaison(r){
    const b=r.banc,archive=b.configuration.hors_ligne;
    const avertissement=archive?'<p>Relecture hors ligne. Seuls les textes conservés sont mesurables. Les délégations reprennent directement la décision enregistrée. Leur durée externe est inconnue.</p>':'';
    const tableau=objet=>Object.entries(objet).map(([k,v])=>{
      const prof=k==='professeur';
      return '<div class="fab-avis"><b>'+esc(noms[k])+'</b><p>'+n(v.n)+' extraits · '+(archive&&v.delegues?'temps externe inconnu':n(v.secondes)+' s · '+n(v.caracteres/Math.max(.000001,v.secondes))+' car./s')+'</p>'+
        (prof?'Référence':k==='auto'&&v.n===v.delegues?'Tout a été délégué':n(100*v.accord/v.n)+' % d’accord · faux rejets '+v.faux_rejets+'/'+v.positifs+' · acceptations à tort '+v.faux_accords+'/'+(v.n-v.positifs))+
        (k==='auto'?'<p>Recours au professeur · '+v.delegues+'/'+v.n+' · '+(v.n===v.delegues?'aucune décision autonome':'accord autonome '+(v.accord_local||0)+'/'+(v.n-v.delegues))+'</p>':'')+'</div>';
    }).join('');
    $('fab-comparaison').innerHTML='<h3>Banc · '+esc(b.modele)+'</h3>'+avertissement+'<div class="stack">'+tableau(b.modes)+'</div><p>Un faux rejet élimine un texte accepté par la référence. Une acceptation à tort fait l’inverse. Le professeur peut lui-même se tromper. Un dénominateur nul signifie que ce cas n’a pas été testé.</p>'+
      '<small>Temps de décision hors collecte et chargement. Pour Auto, le temps des appels délégués est réutilisé. Un élève neuf peut déléguer tous les extraits. Dans ce cas, un accord parfait avec le professeur détaillé ne mesure pas ses capacités propres.</small>'+
      Object.entries(b.mesures).filter(([,v])=>v.temps_strata).map(([k,v])=>'<h3>'+esc(noms[k])+'</h3>'+perf(v)).join('')+
      '<h3>Par domaine</h3>'+Object.entries(b.domaines).map(([k,v])=>'<details class="pli"><summary>'+esc(k)+'</summary>'+tableau(v)+'</details>').join('')+
      '<p style="overflow-wrap:anywhere">'+esc(r.fichier)+'</p>';
  }
  function montrer(j){
    $('fab-perf').innerHTML=perf(j.moteurs);
    const t=j.total||0,m=j.analyse;
    $('fab-progres').max=j.objectif||1;$('fab-progres').value=t;
    $('fab-percent').textContent=j.objectif?n(100*t/j.objectif)+' %':'—';
    $('fab-mesures').innerHTML=cartes([['Documents terminés',n(t)+' / '+n(j.objectif||0)],['Appels au serveur juge externe',n(j.appels||0)],['Temps de session',duree(j.secondes)],['Temps restant estimé',duree(j.estimation)],['Base d’annotations',n((j.stockage||0)/2**20)+' Mio'],...Object.entries(j.compteurs||{}).map(([k,v])=>[libelles[k]||k,n(v)])]);
    if(!m)return;
    const util=m.debit_utile||0;
    const assez=m.candidats_session>=10&&m.gardes_session>=3&&util>0;
    $('fab-volumes').innerHTML=cartes([['Tokens examinés',n(m.examines||0)],['Retenus pour apprendre',n(m.retenus||0)],['Réservés à la validation',n(m.validation||0)],['Taux de sélection',m.candidats?n(100*(m.gardes||0)/m.candidats)+' %':'—'],['Analyse en session',m.debit?n(m.debit)+' tok/s':'—'],['Débit utile',util?n(util)+' tok/s':'—']])+
      '<p class="hint">'+esc(m.reference)+(m.inconnus?' · '+n(m.inconnus)+' anciens documents sans volume mesurable':'')+'</p>'+
      '<div class="fab-avis"><b>Objectif · 3 milliards de tokens retenus</b><p>'+ (assez?'Temps restant à ce débit · '+duree(Math.max(0,3e9-(m.retenus||0))/util):'Projection après 10 candidats évalués et 3 textes retenus dans cette session.')+'</p><small>Extrapolation à débit constant. La longueur, la langue et le taux de rejet peuvent fortement la modifier. Le pilote ne collecte pas automatiquement ce volume.</small></div>';
    const groupes=new Map();
    m.sources.forEach((s,i)=>{
      const cle=indexGeneraliste.get(s.nom)?.g||'Autres sources';
      if(!groupes.has(cle))groupes.set(cle,[]);
      groupes.get(cle).push({...s,i});
    });
    const afficherNote=(x,partiel=false)=>{
      const a=x.note,nom=m.sources[x.src].nom;
      const valeurs=[['Structure',a.structure],['Cohérence',a.coherence],['Pédagogie',a.pedagogie],['Fiabilité',a.fiabilite],['Répétition',a.repetition]].filter(([,v])=>v!=null);
      return '<div class="fab-avis"><b>'+esc(indexGeneraliste.get(nom)?.nom||nom)+' · '+esc(a.moteur==='professeur'?'serveur juge externe':noms[a.moteur]||'serveur juge externe')+' · '+(partiel?'Extrait '+x.numero:x.groupe==='validation'?'Validation':x.retenu?'Retenu':'Écarté')+'</b><p>'+esc(libelles[a.decision]||a.decision)+' · '+n(x.score??a.score)+'/100'+(a.langue?' · '+esc(a.langue):'')+(a.domaine?' · '+esc(a.domaine):'')+'</p><p>'+esc(a.justification||'')+'</p><small>'+valeurs.map(([l,v])=>l+' '+n(v)).join(' · ')+(a.difficulte?' · difficulté '+n(a.difficulte)+'/5':'')+'</small></div>';
    };
    $('fab-note').innerHTML=m.encours?afficherNote(m.encours,true):m.derniers.length?afficherNote(m.derniers[0]):'En attente d’une première évaluation.';
    $('fab-recent').innerHTML=m.derniers.map(x=>afficherNote(x)).join('');
    for(const [nom,sources] of groupes){
      const cle='fab-groupe-'+sources[0].i;
      let el=$(cle);
      if(!el){
        el=document.createElement('details');el.id=cle;el.className='pli';
        el.innerHTML='<summary></summary><div></div>';$('fab-sources').append(el);
      }
      const bilan=sources.reduce((a,s)=>[a[0]+s.lus,a[1]+s.retenus,a[2]+s.tokens],[0,0,0]);
      const cible=sources.length*Number(e.nombre.value);
      el.firstChild.textContent=nom+' · '+n(bilan[0])+' / '+n(cible)+' · '+n(bilan[1])+' retenus';
      el.lastChild.innerHTML=sources.map(s=>'<div class="fab-ligne"><b>'+esc(indexGeneraliste.get(s.nom)?.nom||s.nom)+'</b><small>'+n(s.lus)+' / '+n(+e.nombre.value)+' · '+n(s.tokens)+' tokens retenus</small></div><progress value="'+s.lus+'" max="'+Number(e.nombre.value)+'"></progress>').join('');
    }
    $('fab-details').hidden=false;
  }
  function plan(){
    const a=lire(),nb=a.recette.split(',').filter(x=>x.trim()).length;
    const strata=['professeur','auto'].includes(a.mode);
    $('fab-proba').hidden=$('fab-aide-proba').hidden=!a.court||a.mode==='express';
    $('fab-court').hidden=$('fab-conseil-court').hidden=a.mode==='express';
    $('fab-apprendre').hidden=!['intelligent','auto'].includes(a.mode);
    $('fab-lan').hidden=a.hote.trim()==='127.0.0.1';
    $('fab-explication').textContent={
      express:'Tri sur CPU selon la structure et la diversité. Aucun appel au serveur juge externe. Utile pour mesurer le débit maximal du lecteur et retirer le bruit.',
      intelligent:'Le CPU utilise le classificateur local si activé, sinon un élève suffisamment entraîné, puis les règles de domaine et de répétition si nécessaire. Aucun appel pendant la fabrication.',
      professeur:'Le serveur juge externe évalue chaque extrait après préfiltrage. Garde la réponse détaillée pour comprendre les décisions ou teste la réponse courte pour limiter le décodage.',
      auto:'Le professeur annote les premiers exemples. L’élève prend le relais par domaine et renvoie les cas proches du seuil ou tirés au contrôle. Réutilise le même nom d’élève entre projets.'
    }[a.mode];
    $('fab-plan').innerHTML=cartes([['Sources',n(nb)],['Documents maximum',n(nb*a.nombre)],['Limite par texte',n(a.segment*a.plafond)+' car.'],['Appels hors reprises',strata?'≤ '+n(nb*a.nombre*a.plafond):'0']]);
  }
  function retenir(){
    const a=lire();delete a.cle;delete a.autoriser_lan;
    localStorage.setItem(sauvegarde,JSON.stringify({a,id,chemin}));
  }
  function occupe(val){
    for(const x of e)x.disabled=val;
    stop.hidden=!val;stop.disabled=false;
  }
  const seules=document.createElement('optgroup');
  seules.label='Essayer une seule source';
  for(const [spec,{g,nom}] of indexGeneraliste)seules.append(new Option(g+' · '+nom,spec));
  e.origine.append(seules);
  e.recette.value=recetteGeneraliste;
  e.origine.onchange=()=>{
    if(indexGeneraliste.has(e.origine.value)){
      e.recette.value=e.origine.value+'=1';
      if(+e.nombre.value===10)e.nombre.value=30;
    }else if(e.origine.value!=='libre')e.recette.value=e.origine.value==='profil'?recetteGeneraliste:config().hf_dataset;
    if(!e.recette.value||e.origine.value==='libre')e.recette.closest('details').open=true;
    plan();
  };
  e.recette.oninput=()=>e.origine.value='libre';
  f.oninput=plan;
  e.mode.onchange=()=>{$('fab-connexion').open=['professeur','auto'].includes(e.mode.value);plan();};
  for(const x of [e.port,e.hote])x.oninput=()=>{e.cle.value='';e.autoriser_lan.checked=false;e.modele.value='';$('fab-modeles').replaceChildren();};
  async function verifier(){
    try{if((await api('fabrique/capacites')).modes)return;}catch{}
    throw Error('Redémarre le Studio pour activer les quatre modes et la connexion réseau.');
  }
  $('fab-detect').onclick=async()=>{
    etat.textContent='Interrogation du serveur juge externe…';
    try{
      await verifier();
      const liste=await api('fabrique/modeles',{hote:e.hote.value,autoriser_lan:e.autoriser_lan.checked,port:+e.port.value,cle:e.cle.value});
      $('fab-modeles').replaceChildren(...liste.map(x=>new Option(x,x)));
      e.modele.value=liste.find(x=>/qwen.*35/i.test(x))||liste.find(x=>/qwen/i.test(x))||'';
      etat.textContent=liste.length?'Modèles annoncés · '+liste.join(', '):'Aucun modèle chargé.';
    }catch(err){etat.textContent=err.message;}
  };
  function livraison(){
    utiliser.hidden=!chemin;
    $('lib-open').hidden=!chemin;
    $('fab-sortie').textContent=chemin;
  }
  async function suivre(){
    try{
      const j=await api('jobs/'+id);
      montrer(j);
      etat.textContent=j.incident?j.incident:j.annulation_demandee?'Pause demandée…':j.progression||j.etat;
      if(['En attente','En cours'].includes(j.etat)){setTimeout(suivre,1200);return;}
      if(j.resultat?.banc){
        comparaison(j.resultat);
        etat.textContent='Banc terminé · '+n(j.resultat.banc.compteurs.faits)+' extraits comparés · '+n(j.resultat.banc.compteurs.invalides||0)+' réponses invalides.';
      }else if(j.resultat){
        chemin=j.resultat.dossier;livraison();archives();
        $('fab-exemples').innerHTML=Object.entries(j.resultat.exemples||{}).map(([k,x])=>'<details class="pli"><summary>'+esc(k)+' · '+n(x.score)+'/100 · '+(x.retenu?'retenu':'écarté')+'</summary><p>'+esc(x.source)+' · '+esc(x.raison)+'</p><p>'+esc(x.extrait)+'</p></details>').join('');
        etat.textContent='Export terminé · '+n(j.resultat.documents.train)+' textes d’entraînement et '+n(j.resultat.documents.validation)+' de validation.';
      }else etat.textContent=j.erreur||'En pause. Reprends avec le même projet.';
    }catch(err){etat.textContent='Suivi indisponible. Reprends le projet après vérification du serveur. '+err.message;}
    id=null;occupe(false);retenir();
  }
  async function lancer(export_seul,banc=false){
    if(!f.reportValidity())return;
    const a=lire();delete a.origine;
    const besoin=!export_seul&&(banc?!a.hors_ligne:['professeur','auto'].includes(a.mode));
    if(banc&&a.hors_ligne&&!a.archive){etat.textContent='Sélectionne un projet d’annotations.';return;}
    if(!a.court&&!banc)a.probabilites=false;
    if(besoin&&!a.modele.trim()){$('fab-connexion').open=true;etat.textContent='Choisis le modèle de référence du serveur juge externe.';e.modele.focus();return;}
    if(!export_seul&&!contexteHote?.fabrique_placement&&(a.semantique||a.classifieur&&(a.mode==='intelligent'||banc))){
      etat.textContent=trMateriel('Redémarre le Studio pour activer le choix du processeur de filtrage.','Restart Studio to enable the filtering device selector.');
      return;
    }
    a.gpu_aux=contexteHote?.fabrique_placement?cibleFabrique():'cpu';
    if(!besoin)a.cle='';
    occupe(true);
    try{
      await verifier();
      id=(await api('fabrique',{...a,export_seul,banc})).id;
      $('fab-comparaison').replaceChildren();$('fab-perf').replaceChildren();
      $('fab-details').hidden=true;$('fab-sources').replaceChildren();
      if(!banc)chemin='';$('fab-exemples').replaceChildren();livraison();retenir();suivre();
    }catch(err){occupe(false);etat.textContent=err.message;}
  }
  $('fab-restaurer').onclick=async()=>{
    const nom=e.nom.value, info=$('fab-differences');
    if(!e.nom.reportValidity())return;
    try{
      const valeurs=await api('fabrique/reprise/'+encodeURIComponent(nom));
      if(nom!==e.nom.value||e.nom.disabled)return;
      const avant=lire(), changements=[];
      const normaliser=s=>s.split(',').map(x=>x.trim().replace(/\.0$/,'')).join(',');
      for(const [k,v] of Object.entries(valeurs)){
        const champ=e.namedItem(k);
        if(!champ)continue;
        if(k==='recette'?normaliser(avant[k])!==normaliser(v):avant[k]!==v)
          changements.push(champ.closest('label')?.firstChild?.textContent?.trim()||k);
        if(champ.type==='checkbox')champ.checked=v;else champ.value=v;
      }
      e.origine.value='libre';
      e.mode.onchange();retenir();
      f.dispatchEvent(new Event('restaure'));
      info.textContent=changements.length?'Réglages restaurés · '+changements.join(', '):'Réglages déjà conformes.';
      etat.textContent='Projet prêt à reprendre.';
    }catch(err){info.textContent=err.message;}
  };
  f.onsubmit=evt=>{evt.preventDefault();lancer(false);};
  $('fab-banc').onclick=()=>lancer(false,true);
  $('fab-export').onclick=()=>lancer(true);
  stop.onclick=async()=>{
    try{await api('jobs/'+id+'/annuler-envoi',{});stop.disabled=true;}catch(err){etat.textContent=err.message;}
  };
  utiliser.onclick=()=>{
    if(!chemin)return;
    if(recitsActifs||experienceGradient||config().mode==='finetune'){
      etat.textContent='Quitte le protocole de reprise spécialisé ou le SFT avant d’importer ce corpus de pré-entraînement.';return;
    }
    utiliserDossier(chemin);
    location.hash='train';allerEtape(2);
  };
  e.archive.onchange=()=>{
    if(e.archive.value)e.modele.value=e.archive.selectedOptions[0].dataset.modele;
  };
  const memo=JSON.parse(localStorage.getItem(sauvegarde)||'null');
  if(memo){
    for(const [k,v] of Object.entries(memo.a))if(e[k]&&k!=='cle'&&k!=='autoriser_lan'){
      if(e[k].type==='checkbox')e[k].checked=v;else e[k].value=v;
    }
    id=memo.id;chemin=memo.chemin;livraison();
    if(id){occupe(true);suivre();}
  }
  async function archives(){
    try{
      const avant=e.archive.value||memo?.a?.archive;
      const liste=await api('fabrique/archives');
      e.archive.length=1;
      for(const x of liste){
        const o=new Option(x.nom+' · '+x.nombre+' textes · '+x.modele,x.nom);
        o.dataset.modele=x.modele;e.archive.add(o);
        if(avant===x.nom)e.archive.value=avant;
      }
    }catch{}
  }
  archives();
  plan();
})();
